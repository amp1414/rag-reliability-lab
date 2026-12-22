"""Milestone C invariants, all offline (no HF models or internet)."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from finetune_core import (collate_label_only, encode_label_example, small_training_sample,
                           training_rows, validate_encoded)
from compare_qlora import paired_delta, paired_source_bootstrap, assert_paired


class FakeTokenizer:
    """Simple prefix-stable imitation of a chat template with all roles."""
    def apply_chat_template(self, messages, *, tokenize=True, return_dict=True,
                            add_generation_prompt=False, enable_thinking=False):
        assert tokenize and return_dict and enable_thinking is False
        text = ""
        for message in messages:
            text += "<"+message["role"]+">"+message["content"]+"\n"
        if add_generation_prompt:
            text += "<assistant>"
        # A full chat must have an EOS token; the imitation uses \n as end.
        return {"input_ids": [ord(c) for c in text]}


class MismatchedTokenizer(FakeTokenizer):
    def apply_chat_template(self, messages, **kwargs):
        d = super().apply_chat_template(messages, **kwargs)
        if not kwargs["add_generation_prompt"]:
            d["input_ids"][0] = 1112
        return d


def row(label="SUPPORTED", **changes):
    r = {"id": "111", "source_id": "21", "model": "gpt", "label": label,
         "question": "When?", "context": "The source states 1984.",
         "answer": "It was 1984."}
    return r | changes


def test_sft_masks_context_and_only_trains_completion():
    x = encode_label_example(row(), FakeTokenizer())
    assert x["labels"][:x["prompt_tokens"]] == [-100]*x["prompt_tokens"]
    assert x["labels"][x["prompt_tokens"]:] == x["input_ids"][x["prompt_tokens"]:]
    assert x["completion_tokens"] > 0
    assert x["prompt_tokens"] >= 16
    assert 111 not in x["input_ids"][:1]


def test_sft_completion_changes_if_gold_label_changes_not_prompt():
    a = encode_label_example(row("SUPPORTED"),FakeTokenizer())
    b = encode_label_example(row("UNSUPPORTED"),FakeTokenizer())
    assert a["input_ids"][:a["prompt_tokens"]] == b["input_ids"][:b["prompt_tokens"]]
    assert a["input_ids"] != b["input_ids"]


def test_sft_rejects_broken_prefix():
    with pytest.raises(ValueError, match="template mismatch"):
        encode_label_example(row(), MismatchedTokenizer())


def test_sft_refuses_truncation():
    with pytest.raises(ValueError, match="will not truncate"):
        encode_label_example(row(context="A" * 1500), FakeTokenizer(), max_length=1152)


def test_sft_rejects_wrong_label():
    with pytest.raises(ValueError, match="Invalid gold"):
        encode_label_example(row("POSSIBLY"), FakeTokenizer())


def test_sft_target_validated():
    e = encode_label_example(row(),FakeTokenizer())
    assert validate_encoded([row()], [e])["prompt_loss_masked"] is True
    with pytest.raises(ValueError, match="align"):
        validate_encoded([row(id="112")], [e])


def test_collator_dynamic_right_pad_and_ignore_index():
    a = encode_label_example(row(), FakeTokenizer())
    b = encode_label_example(row(context="Short."), FakeTokenizer())
    out = collate_label_only([a,b],pad_id=0)
    assert out["input_ids"].shape[0] == 2
    assert out["attention_mask"].shape == out["labels"].shape
    assert out["labels"][1,-1].item() == -100
    assert out["attention_mask"][1,-1].item() == 0


def test_collator_rejects_bad_shapes():
    a=encode_label_example(row(),FakeTokenizer())
    a["labels"].pop()
    with pytest.raises(ValueError,match="length mismatch"):
        collate_label_only([a],pad_id=0)


def synthetic_manifest():
    """4122 original-train examples plus a validation and test row."""
    m,r,s=[],{},{}
    for i in range(4122):
        id=str(i)
        sid=str(i//6)
        label="SUPPORTED" if i<2837 else "UNSUPPORTED"
        m.append({"id":id,"source_id":sid,"split":"train","quality":"good", "label":label,"model":f"gen{i%6}"})
        r[id]={"source_id":sid,"split":"train","quality":"good","labels":[] if label=="SUPPORTED" else [1],
               "response":"answer"}
        s[sid]={"task_type":"QA", "source_info":{"question":"q", "passages":"evidence"}}
    for id,split in (("5000","val"),("6000","test")):
        m.append({"id":id,"source_id":id,"split":split,"quality":"good","label":"SUPPORTED","model":"gen0"})
        r[id]={"source_id":id,"split":split,"quality":"good","labels":[],"response":"answer"}
        s[id]={"task_type":"QA","source_info":{"question":"q", "passages":"evidence"}}
    return m,r,s


def test_training_population_preserves_natural_counts_and_excludes_val_test():
    m,r,s=synthetic_manifest()
    rows=training_rows(m,r,s)
    assert len(rows)==4122
    assert len({x["id"] for x in rows})==4122
    assert Counter(x["label"] for x in rows) == {"SUPPORTED":2837,"UNSUPPORTED":1285}
    assert all(x["id"] not in ("5000","6000") for x in rows)


def test_training_rejects_relabel_and_quality_silent_change():
    m,r,s=synthetic_manifest()
    m[0]["label"]="UNSUPPORTED"
    with pytest.raises(ValueError,match="quality/label"):
        training_rows(m,r,s)


def test_training_population_cannot_be_reduced_silently():
    m,r,s=synthetic_manifest()
    m.pop(0)
    with pytest.raises(ValueError,match="Unexpected good-train"):
        training_rows(m,r,s)


def test_smoke_sampling_is_deterministic_and_source_distinct():
    m,r,s=synthetic_manifest()
    rows=training_rows(m,r,s)
    a=small_training_sample(rows,24)
    b=small_training_sample(rows,24)
    assert [x["id"] for x in a] == [x["id"] for x in b]
    assert len({x["source_id"] for x in a})==24
    assert len({x["model"] for x in a})==6
    assert {x["label"] for x in a}=={"SUPPORTED","UNSUPPORTED"}


def mkpred(sid,label,pred,rid=None):
    return {"response_id":str(rid or sid),"source_id":str(sid),"generator":"a",
            "gold_label":label,"predicted_label":pred}


def test_paired_effect_positive_for_perfect_model():
    a=[mkpred(i,"UNSUPPORTED","SUPPORTED") for i in range(5)]
    b=[mkpred(i,"UNSUPPORTED","UNSUPPORTED") for i in range(5)]
    assert paired_delta(a,b,metric="unsupported_recall") == 1.0
    result=paired_source_bootstrap(a,b,reps=50,seed=7)
    assert result["results"]["unsupported_recall"]["delta"]==1.0
    assert result["source_groups"]==5
    assert result==paired_source_bootstrap(a,b,reps=50,seed=7)


def test_paired_bootstrap_rejects_mismatched_gold():
    a=[mkpred("1","SUPPORTED","SUPPORTED")]
    b=[mkpred("1","UNSUPPORTED","UNSUPPORTED")]
    with pytest.raises(ValueError,match="paired"):
        paired_source_bootstrap(a,b,reps=20)


def test_assert_paired_rejects_different_id():
    a=[mkpred(i,"SUPPORTED","SUPPORTED") for i in range(125)]
    b=[dict(x) for x in a]
    b[0]["response_id"]="different"
    with pytest.raises(ValueError,match="mismatch"):
        assert_paired({"bf16":a,"adapter":b})


def test_assert_paired_125_source_groups():
    a=[mkpred(i,"SUPPORTED","SUPPORTED") for i in range(125)]
    assert_paired({"bf16":a,"base4bit":[dict(x) for x in a],"adapter":[dict(x) for x in a]})
