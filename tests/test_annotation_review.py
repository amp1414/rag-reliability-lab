"""Offline tests for sampled annotation quality checks; no dataset or model downloads."""
import csv
import json
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from create_annotation_review import binary_label, tags_for, prepare_pool, select_sample, build_review
from summarize_annotation_review import summarize

MODELS = ["gpt-3.5-turbo-0613", "gpt-4-0613", "llama-2-7b-chat", "llama-2-13b-chat",
          "llama-2-70b-chat", "mistral-7B-instruct"]


def fixture_records():
    manifest, responses, sources = [], {}, {}
    n = 100
    for mi, model in enumerate(MODELS):
        for label in ["SUPPORTED", "UNSUPPORTED"]:
            for j in range(7):
                n += 1
                rid, sid = f"r{n}", f"s{n}"
                spans = [] if label == "SUPPORTED" else [{"label_type": "Evident Conflict"}]
                responses[rid] = {"id": rid, "source_id": sid, "split": "train", "model": model,
                                  "quality": "good", "response": "some response", "labels": spans}
                sources[sid] = {"source_id": sid, "task_type": "QA", "source_info": {
                    "question": "Some question?", "passages": "Evidence here."}}
                manifest.append({"id": rid, "source_id": sid, "split": "train" if j % 5 else "val",
                                 "label": label, "model": model, "quality": "good"})
    for typ in ("implicit_true", "subtle", "incorrect_refusal", "truncated"):
        for j in range(5):
            n += 1
            rid, sid = f"r{n}", f"s{n}"
            spans = [{"label_type": "Subtle Conflict" if typ == "subtle" else "Evident Baseless Info",
                      "implicit_true": typ == "implicit_true"}] if typ in {"subtle", "implicit_true"} else []
            quality = typ if typ in {"incorrect_refusal", "truncated"} else "good"
            responses[rid] = {"id": rid, "source_id": sid, "split": "train", "model": MODELS[j % 6],
                              "quality": quality, "response": "answer", "labels": spans}
            sources[sid] = {"source_id": sid, "task_type": "QA", "source_info": {
                "question": "Some question?", "passages": "Evidence here."}}
            manifest.append({"id": rid, "source_id": sid, "split": "train",
                             "label": "UNSUPPORTED" if spans else "SUPPORTED", "model": MODELS[j % 6],
                             "quality": quality})
    # Test record must never appear in the sample
    n += 1
    responses["test1"] = {"id": "test1", "source_id": "t1", "split": "test", "model": MODELS[0],
                          "quality": "good", "response": "test response", "labels": []}
    sources["t1"] = {"source_id": "t1", "task_type": "QA",
                     "source_info": {"question": "Test question", "passages": "Test evidence"}}
    manifest.append({"id": "test1", "source_id": "t1", "split": "test", "label": "SUPPORTED",
                     "model": MODELS[0], "quality": "good"})
    return manifest, responses, sources


def test_binary_label_and_special_tags():
    assert binary_label({"labels": []}) == "SUPPORTED"
    assert binary_label({"labels": [{"label_type": "Subtle Conflict"}]}) == "UNSUPPORTED"
    assert "implicit_true" in tags_for({"labels": [{"implicit_true": True}], "quality": "good"})
    assert "subtle" in tags_for({"labels": [{"label_type": "Subtle Baseless Info"}], "quality": "good"})


def test_source_diverse_deterministic_balanced_sample():
    man, responses, sources = fixture_records()
    pool = prepare_pool(man, responses, sources)
    a = select_sample(pool, seed=42)
    b = select_sample(pool, seed=42)
    assert len(a) == 60
    assert [r["id"] for r in a] == [r["id"] for r in b]
    assert len({r["source_id"] for r in a}) == 60
    assert sum(r["stage"] == "pilot" for r in a) == 20
    assert all(r["split"] != "test" for r in a)
    assert all(sum(r["model"] == m and r["label"] == label and r["quality"] == "good" for r in a) >= 4
               for m in MODELS for label in ("SUPPORTED", "UNSUPPORTED"))


def test_detects_falsified_manifest_label():
    man, responses, sources = fixture_records()
    man[0]["label"] = "UNSUPPORTED" if man[0]["label"] == "SUPPORTED" else "SUPPORTED"
    with pytest.raises(ValueError, match="mismatch"):
        prepare_pool(man, responses, sources)


def test_not_allow_test_in_selection():
    pool = [{"id": "t", "source_id": "s", "split": "test", "model": MODELS[0]}]
    with pytest.raises(ValueError, match="Test"):
        select_sample(pool)


def test_insufficient_positive_examples_fail_not_silently_replace():
    man, resp, sources = fixture_records()
    pool = prepare_pool(man, resp, sources)
    pool = [r for r in pool if not (r["model"] == MODELS[0] and r["label"] == "UNSUPPORTED")]
    with pytest.raises(ValueError, match="Not enough"):
        select_sample(pool)


def test_blind_outputs_and_summary(tmp_path):
    man, responses, sources = fixture_records()
    mf, rp, sp = [tmp_path / name for name in ("manifest.csv", "response.jsonl", "source_info.jsonl")]
    with mf.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(man[0])); w.writeheader(); w.writerows(man)
    rp.write_text("\n".join(json.dumps(x) for x in responses.values()), encoding="utf-8")
    sp.write_text("\n".join(json.dumps(x) for x in sources.values()), encoding="utf-8")
    out = tmp_path / "out"
    build_review(mf, rp, sp, out)
    assert (out / "annotation_review_pilot.html").exists()
    with (out / "annotation_review_blind.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 60
    assert "original_label" not in rows[0] and "model" not in rows[0]
    assert all(not r["review_label"] for r in rows)
    key = json.loads((out / "annotation_review_gold_key.json").read_text())
    assert len(key["review_items"]) == 60
    assert "original_label" in key["review_items"][0]
    rows[0]["review_label"] = "UNCERTAIN"
    rows[1]["review_label"] = "SUPPORTED" if key["review_items"][1]["original_label"] == "UNSUPPORTED" else "UNSUPPORTED"
    with (out / "annotation_review_blind.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    result = summarize(out / "annotation_review_blind.csv", out / "annotation_review_gold_key.json", out)
    assert result["reviewed"] == 2 and result["disagreement_count"] == 1 and result["uncertain_count"] == 1


def test_summarizer_rejects_missing_reviews(tmp_path):
    k = tmp_path / 'k.json'
    k.write_text(json.dumps({"review_items": [{"review_id": "R001", "stage": "pilot"}]}))
    c = tmp_path / 'c.csv'; c.write_text('review_id,review_label\n')
    with pytest.raises(ValueError, match="missing"):
        summarize(c, k, tmp_path)
