"""Regression tests for Milestone B / C run-config schema compatibility.

No CUDA, data downloads, or trained checkpoints are required.
"""
from __future__ import annotations
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from baseline_core import classification_metrics
from compare_qlora import compare, read_prediction_file

REV = "b49c77130b3407155d9b83b404d9b28b5d1845ae"


def make_run(parent: Path, mode: str, *, quality: str = "good", sample_run: bool = False,
             alter_ids: bool = False) -> Path:
    parent.mkdir(parents=True)
    records = []
    for i in range(729):
        label = "SUPPORTED" if i < 481 else "UNSUPPORTED"
        if mode == "adapter":
            pred = label if i % 6 else ("UNSUPPORTED" if label == "SUPPORTED" else "SUPPORTED")
        elif mode == "base4bit":
            pred = "SUPPORTED" if i % 5 else "UNSUPPORTED"
        else:
            pred = "SUPPORTED" if i % 4 else "UNSUPPORTED"
        records.append({"response_id": f"q-{i+int(alter_ids)}", "source_id": f"source-{i%125}",
                        "generator": "synthetic", "quality": "good", "gold_label": label,
                        "predicted_label": pred})
    config = {"split": "val", "sample_run": sample_run, "model_revision": REV,
              "selected_response_ids": [r["response_id"] for r in records]}
    if mode == "bf16":
        config.update({"quality_policy": quality, "model_dtype": "bfloat16"})
    else:
        config.update({"quality": quality, "mode": mode,
                       "parsing": "first_nonempty_line_case_insensitive_exact_label_v1",
                       "quantization": {"type": "nf4"}})
    (parent / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (parent / "run_config.json").write_text(json.dumps(config))
    (parent / "baseline_report.json").write_text(json.dumps({"metrics": classification_metrics(records)}))
    return parent / "predictions.jsonl"


def test_original_bf16_schema_accepted(tmp_path):
    records, provenance = read_prediction_file(make_run(tmp_path / "bf16", "bf16"), "bf16")
    assert len(records) == 729 and provenance["mode"] == "bf16"


def test_new_nf4_schema_accepted(tmp_path):
    records, provenance = read_prediction_file(make_run(tmp_path / "nf4", "base4bit"), "base4bit")
    assert len(records) == 729 and provenance["mode"] == "base4bit"


@pytest.mark.parametrize("mode", ["bf16", "base4bit", "adapter"])
@pytest.mark.parametrize("quality,sample_run", [("all", False), ("good", True)])
def test_wrong_filter_or_sample_rejected(tmp_path, mode, quality, sample_run):
    path = make_run(tmp_path / mode, mode, quality=quality, sample_run=sample_run)
    with pytest.raises(ValueError, match="complete good-quality"):
        read_prediction_file(path, mode)


def test_paired_comparison_runs_with_both_schemas(tmp_path):
    paths = {mode: make_run(tmp_path / mode, mode)
             for mode in ("bf16", "base4bit", "adapter")}
    result = compare(paths, tmp_path / "comparison", reps=20)
    assert result["n"] == 729
    assert result["contrasts"]["training_effect_adapter_minus_nf4"]["source_groups"] == 125
    assert (tmp_path / "comparison" / "comparison.md").is_file()
    assert (tmp_path / "comparison" / "comparison.json").is_file()


def test_paired_comparison_rejects_changed_ids(tmp_path):
    paths = {mode: make_run(tmp_path / mode, mode, alter_ids=(mode == "adapter"))
             for mode in ("bf16", "base4bit", "adapter")}
    with pytest.raises(ValueError, match="mismatch"):
        compare(paths, tmp_path / "comparison", reps=20)
    assert not (tmp_path / "comparison").exists()
