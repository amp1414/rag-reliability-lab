"""Create a blind, source-diverse QA annotation-review sample (no training).

Uses the overlap-filtered manifest and the pinned original RAGTruth source files.
The original test set is NEVER sampled. No labels or source records are modified.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
import hashlib
import html
import json
from pathlib import Path
import random

LABELS = ("SUPPORTED", "UNSUPPORTED")
EDGE_CATEGORIES = ("implicit_true", "subtle", "incorrect_refusal", "truncated")


def load_jsonl(path: Path) -> dict[str, dict]:
    result = {}
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            key = str(item["id"] if "id" in item else item["source_id"])
            if key in result:
                raise ValueError(f"Duplicate record {key} at {path}:{lineno}")
            result[key] = item
    return result


def read_manifest(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("Empty filtered manifest")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate response IDs in filtered manifest")
    if any(row["split"] not in {"train", "val", "test"} for row in rows):
        raise ValueError("Unknown split")
    return rows


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


def binary_label(response: dict) -> str:
    labels = response.get("labels", [])
    if not isinstance(labels, list):
        raise ValueError("Invalid original labels list")
    return "UNSUPPORTED" if labels else "SUPPORTED"


def tags_for(response: dict) -> set[str]:
    spans = response.get("labels", [])
    tags = set()
    if any(s.get("implicit_true") is True for s in spans):
        tags.add("implicit_true")
    if any(str(s.get("label_type", "")).lower().startswith("subtle") for s in spans):
        tags.add("subtle")
    if response.get("quality") in {"incorrect_refusal", "truncated"}:
        tags.add(response["quality"])
    return tags


def prepare_pool(manifest: list[dict], responses: dict[str, dict], sources: dict[str, dict]) -> list[dict]:
    out = []
    for row in manifest:
        if row["split"] == "test":
            continue
        rid, sid = str(row["id"]), str(row["source_id"])
        if rid not in responses or sid not in sources:
            raise ValueError(f"Missing original response or source: {rid} / {sid}")
        r, s = responses[rid], sources[sid]
        if str(r["source_id"]) != sid or r["split"] != "train" or s["task_type"] != "QA":
            raise ValueError(f"Original split/task/source mismatch for {rid}")
        label = binary_label(r)
        if row["label"] != label or row["model"] != r["model"] or row["quality"] != r["quality"]:
            raise ValueError(f"Label/model/quality mismatch in manifest for {rid}")
        info = s.get("source_info")
        if not isinstance(info, dict) or not isinstance(info.get("question"), str) or not isinstance(info.get("passages"), str):
            raise ValueError(f"Missing QA text for {sid}")
        out.append({"id": rid, "source_id": sid, "split": row["split"], "model": r["model"],
                    "label": label, "quality": r["quality"], "tags": tags_for(r),
                    "question": info["question"], "evidence": info["passages"],
                    "answer": r["response"], "annotations": r["labels"]})
    return out


def shuffled(items: list[dict], seed: int, group: str) -> list[dict]:
    xs = sorted(items, key=lambda r: (r["source_id"], r["id"]))
    key = hashlib.sha256(f"{seed}:{group}".encode()).digest()
    random.Random(key).shuffle(xs)
    return xs


def select_sample(pool: list[dict], seed: int = 42, per_model_label: int = 4,
                  edge_per_category: int = 3) -> list[dict]:
    if not pool:
        raise ValueError("Empty candidate pool")
    if len({r["id"] for r in pool}) != len(pool):
        raise ValueError("Duplicate response IDs")
    if any(r["split"] == "test" for r in pool):
        raise ValueError("Test items cannot enter review pool")
    selected = []
    used_sources = set()
    models = sorted({r["model"] for r in pool})
    if len(models) != 6:
        raise ValueError(f"Expected 6 original generators, got {len(models)}")
    base = {}
    for model in models:
        for label in LABELS:
            candidates = shuffled([r for r in pool if r["model"] == model and
                                  r["label"] == label and r["quality"] == "good"],
                                  seed, f"base:{model}:{label}")
            picked = []
            for row in candidates:
                if row["source_id"] not in used_sources:
                    picked.append(row)
                    used_sources.add(row["source_id"])
                    if len(picked) == per_model_label:
                        break
            if len(picked) != per_model_label:
                raise ValueError(f"Not enough independent sources: {model}/{label}")
            base[(model, label)] = picked
    edges = {}
    for cat in EDGE_CATEGORIES:
        candidates = shuffled([r for r in pool if cat in r["tags"]], seed, f"edge:{cat}")
        picked = []
        for row in candidates:
            if row["source_id"] not in used_sources:
                picked.append(row)
                used_sources.add(row["source_id"])
                if len(picked) == edge_per_category:
                    break
        if len(picked) != edge_per_category:
            raise ValueError(f"Not enough independent sources for edge category: {cat}")
        edges[cat] = picked
    # A 20-item pilot: one supported and unsupported per generator plus two of each edge type.
    pilot = [base[(model, label)][0] for model in models for label in LABELS]
    pilot += [r for cat in EDGE_CATEGORIES for r in edges[cat][:2]]
    rest = [r for model in models for label in LABELS for r in base[(model, label)][1:]]
    rest += [edges[cat][2] for cat in EDGE_CATEGORIES] if edge_per_category == 3 else [r for cat in EDGE_CATEGORIES for r in edges[cat][2:]]
    pilot = shuffled(pilot, seed, "pilot-order")
    rest = shuffled(rest, seed, "extended-order")
    selected = [("pilot", r) for r in pilot] + [("extended", r) for r in rest]
    if len({r["source_id"] for _, r in selected}) != len(selected):
        raise AssertionError("Selected multiple responses from the same source")
    return [{**r, "stage": stage, "review_id": f"R{i:03d}"} for i, (stage, r) in enumerate(selected, 1)]


def write_csv(path: Path, rows: list[dict], cols: list[str]):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)


def write_pilot_html(path: Path, selected: list[dict]):
    parts = ["<!doctype html><html lang='en'><meta charset='utf-8'><title>RAGTruth blind review pilot</title>",
             "<style>body{font:16px/1.55 system-ui;max-width:900px;margin:35px auto;padding:0 20px;color:#242424;}"
             "article{border:1px solid #aaa;border-radius:12px;padding:20px;margin:24px 0;}"
             "pre{font:14px/1.5 system-ui;white-space:pre-wrap;background:#f5f5f5;padding:12px;border-radius:8px;}"
             "h1,h2{line-height:1.2}small{color:#555}</style><body>",
             "<h1>RAGTruth blind review — 20-item pilot</h1>",
             "<p>Decide whether every factual claim in each answer is supported by the supplied evidence. "
             "Do not use outside facts. Record your verdict and a brief rationale in "
             "<code>annotation_review_blind.csv</code>. Labels and generator identity are withheld.</p>"]
    for row in selected:
        if row["stage"] != "pilot":
            continue
        esc = lambda t: html.escape(str(t), quote=True)
        parts += [f"<article><h2>{esc(row['review_id'])}</h2>",
                  f"<h3>Question</h3><pre>{esc(row['question'])}</pre>",
                  f"<h3>Evidence</h3><pre>{esc(row['evidence'])}</pre>",
                  f"<h3>Answer</h3><pre>{esc(row['answer'])}</pre>",
                  "<p><small>In CSV: SUPPORTED / UNSUPPORTED / UNCERTAIN; "
                  "brief rationale and confidence.</small></p></article>"]
    parts += ["</body></html>"]
    path.write_text("\n".join(parts), encoding="utf-8")


def build_review(manifest_path: Path, response_path: Path, source_path: Path,
                 output_dir: Path, seed: int = 42):
    manifest = read_manifest(manifest_path)
    responses = load_jsonl(response_path)
    sources = load_jsonl(source_path)
    pool = prepare_pool(manifest, responses, sources)
    selected = select_sample(pool, seed=seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    blind_path = output_dir / "annotation_review_blind.csv"
    key_path = output_dir / "annotation_review_gold_key.json"
    write_csv(blind_path, [{"review_id": r["review_id"], "stage": r["stage"],
                            "question": r["question"], "evidence": r["evidence"],
                            "generated_answer": r["answer"], "review_label": "",
                            "confidence": "", "review_notes": ""} for r in selected],
              ["review_id", "stage", "question", "evidence", "generated_answer",
               "review_label", "confidence", "review_notes"])
    payload = {
        "schema_version": "1", "purpose": "targeted quality control, NOT representative error-rate estimation",
        "seed": seed, "sampling_policy": "4 supported and 4 unsupported GOOD per generator, "
               "plus 3 each implicit_true, subtle, incorrect_refusal, truncated; distinct source IDs",
        "manifest_sha256": sha256(manifest_path), "response_sha256": sha256(response_path),
        "source_sha256": sha256(source_path), "blind_csv_sha256": sha256(blind_path),
        "review_items": [
            {"review_id": r["review_id"], "stage": r["stage"], "id": r["id"],
             "source_id": r["source_id"], "split": r["split"], "model": r["model"],
             "original_label": r["label"], "quality": r["quality"],
             "tags": sorted(r["tags"]), "annotations": r["annotations"]} for r in selected
        ],
    }
    key_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_pilot_html(output_dir / "annotation_review_pilot.html", selected)
    print(f"Sampled {len(selected)} responses from {len(set(r['source_id'] for r in selected))} independent sources")
    print(f"20-item blind pilot: {output_dir / 'annotation_review_pilot.html'}")
    print(f"Editable review sheet: {blind_path}")
    print(f"Gold key (do not open until review completed): {key_path}")
    return selected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path,
                   default=Path("results/milestone_a/qa_split_manifest_overlap_filtered.csv"))
    p.add_argument("--responses", type=Path, default=Path("data/raw/ragtruth/response.jsonl"))
    p.add_argument("--sources", type=Path, default=Path("data/raw/ragtruth/source_info.jsonl"))
    p.add_argument("--output-dir", type=Path, default=Path("results/milestone_a/annotation_review"))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    build_review(args.manifest, args.responses, args.sources, args.output_dir, args.seed)


if __name__ == "__main__":
    main()
