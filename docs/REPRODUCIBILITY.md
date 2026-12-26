# Reproducibility

This repository publishes the code and offline tests for completed milestones A–D. The [adapter and model card](https://huggingface.co/amp1414/ragtruth-smollm3-3b-qlora) are published separately. The [Milestone E local prototype](MILESTONE_E.md) uses separate application and GPU environments. Its development diagnostics depend on the indexed documentation and are separate from the held-out study.

## What a fresh checkout can reproduce

| Check or stage | Available inputs | Boundary |
| --- | --- | --- |
| 116 offline regression tests | Source and synthetic fixtures in Git | No datasets, model downloads, GPU, or authentication |
| Initial dataset audit and unfiltered split | Pinned public RAGTruth data, processed-data cross-check, and tokenizer | Downloads required; does not recreate human overlap decisions |
| Semantic and full-text overlap screening | Raw data and initial audit outputs | Embedding download and human review required |
| Exact filtered split and training population | Code is public | Original review decisions and generated manifests are not in Git |
| QLoRA training and recorded evaluation | Code and published adapter are available | Compatible GPU stack, exact local inputs, predictions, and experiment lock required |

The published adapter supports inference as described in its model card. It does not supply the missing split decisions or recreate the recorded experiment directory. This is **partial reproducibility**, not a claim of a complete end-to-end rerun from Git alone.

## Offline development and CI

Use the Python 3.11 setup in the [README](../README.md#local-development). `requirements-test.txt` pins direct test dependencies; transitive dependencies are not a complete environment lock. PyTorch is needed for the small tensor-collator tests, NumPy for similarity tests, and pytest for the suite. Transformers, datasets, PEFT, bitsandbytes, and FastEmbed are unnecessary for these tests.

Run from the repository root:

```sh
python -m pip check
python -m pytest -q
```

CI uses the same CPU dependency installation and test commands on Ubuntu with Python 3.11. Hugging Face offline flags are enabled during CI. Actions are pinned to commit hashes, repository permissions are read-only, checkout credentials are not persisted, and the job has a 15-minute timeout. Dependency installation still uses the network. Tests do not validate model quality or GPU/library compatibility.

## Public audit reproduction

Use a **fresh checkout or new output directories**, never the frozen research run. All commands below run from the repository root. These commands were checked against the scripts' CLI definitions; downloading and rerunning the dataset audit is separate from the offline CI checks.

The source pins:

| Input | Revision |
| --- | --- |
| [ParticleMedia/RAGTruth](https://github.com/ParticleMedia/RAGTruth/tree/c103204b9ce28d6bbad859304bf30de72b8ed8fe) | `c103204b9ce28d6bbad859304bf30de72b8ed8fe` |
| [wandb/RAGTruth-processed](https://huggingface.co/datasets/wandb/RAGTruth-processed/tree/eb4f4b9d1b68eb7092d3e1a61c0cd82d9808737b) (cross-check only) | `eb4f4b9d1b68eb7092d3e1a61c0cd82d9808737b` |
| [HuggingFaceTB/SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B/tree/b49c77130b3407155d9b83b404d9b28b5d1845ae) model/tokenizer | `b49c77130b3407155d9b83b404d9b28b5d1845ae` |

For the complete initial audit, install the audit dependencies in a separate environment and run:

```sh
python -m pip install -r requirements-audit.txt
python scripts/audit_ragtruth.py --raw-dir data/reproduction/raw --output-dir results/reproduction/audit --seed 42 --validation-fraction 0.15
```

The script downloads the pinned original JSONL inputs, cross-checks the processed dataset, and downloads tokenizer files to measure inference and SFT lengths. It does not load model weights. It writes `audit_report.json`, `audit_report.md`, and `qa_split_manifest.csv` under the chosen output directory. Dependencies in `requirements-audit.txt` are ranges, so this is not a byte-for-byte environment reconstruction.

For the original-data checks alone, Python's standard library is sufficient:

```sh
python scripts/audit_ragtruth.py --raw-dir data/reproduction/raw --output-dir results/reproduction/initial-only --skip-processed --skip-tokenizer
```

This still downloads the two original data files if absent. Add `--offline` only when both `response.jsonl` and `source_info.jsonl` already exist in that raw directory. `--offline` alone does not disable the processed-data or tokenizer calls. The reduced audit deliberately exits **2** because skipped checks are not passed; it produces a partial report and manifest, not a passing audit suitable for downstream overlap filtering. Do not change the gate fields to bypass this boundary.

### Leakage reduction and the manual boundary

`audit_ragtruth.py` groups responses by source ID and merges sources with identical normalized evidence. It shuffles sorted training groups with seed 42 to select roughly 15% for validation, keeping official test assignments fixed. It rejects exact source/evidence overlap across official train and test splits.

`check_semantic_leakage.py` screens embedding similarities; `audit_fulltext_overlap.py` checks lexical and passage overlap and combines candidate inventories. Similarity is a review signal, not an automatic exclusion rule. The default full-text command requires the semantic review CSV as well as a passing initial audit.

`finalize_overlap_review.py` requires every candidate to be reviewed as `shared_evidence` or `related_only`, verifies the candidate inventory and original manifest, and creates a new filtered manifest. Verified test overlap removes the corresponding train/validation sources; verified overlap with retained validation removes train sources. Whole source/evidence groups are removed, labels remain original, and all 900 test responses remain intact.

The original decision CSV, candidate inventory, and filtered manifests are intentionally unpublished. A new engineer can perform a new review, but cannot claim the exact original split without those artifacts. The checks reduce known leakage; they cannot prove absence of all semantic overlap.

## Training and evaluation prerequisites

Training used 4,122 good-quality responses from 707 sources; validation used 729 from 125 sources. The final test retained all original quality categories: 900 responses from 150 sources. Any annotated span maps to `UNSUPPORTED`, including annotations for statements absent from the evidence; no span maps to `SUPPORTED`. Labels assess evidence support, not general truth or answer usefulness.

The recorded QLoRA run used a frozen NF4 backbone, rank 8/alpha 16 adapters, batch size 1 with accumulation 8, learning rate `2e-4`, one epoch (516 optimizer steps), and a 1,152-token maximum without truncation. Loss covers only the label completion. No class rebalancing was used. These choices limit memory use on the RTX 4070 Laptop GPU.

`requirements-qlora.txt` contains additions for the original Windows CUDA environment, not a standalone training installation. The recorded environment used PyTorch `2.11.0+cu128` and Transformers `5.22.2`; a local `requirements-audit-lock.txt` snapshot is not published. Do not assume the CPU test environment can train or evaluate the model.

The code exposes `--help` for the experiment entry points:

```sh
python scripts/train_qlora.py --help
python scripts/evaluate_qlora.py --help
python scripts/evaluate_heldout.py --help
```

Actual runs require the original raw files, passing audit, both manifests, overlap-filter summary, compatible tokenizer/model stack, and stage-specific artifacts. Training/evaluation preflights can download tokenizers and write reports; they are not offline tests. `check_qlora_env.py` runs a CUDA kernel, so it is also outside CI.

Before the official test, `freeze_qa_protocol.py` locked 28 files: raw inputs, split/audit outputs, selected scripts, training configuration/report, adapter files, validation predictions/configurations/reports, and the paired validation comparison. With those original local artifacts present, this command only checks their fingerprints:

```sh
python scripts/freeze_qa_protocol.py verify
```

It will fail on a fresh public checkout because the lock and artifacts are absent. Do not create a replacement lock to make an unrelated run appear equivalent. `evaluate_heldout.py` also checks the recorded package versions and preflight and refuses to overwrite final results. The documented protocol calls for validation error analysis before test inference; the evaluator does not enforce that review as a separate gate. The official test is not a model-selection loop.

## Reported result provenance and interpretation

The README values were checked against the existing aggregate file `results/milestone_d/heldout_test/final_comparison/final_test_comparison.json` and its Markdown companion, produced by `evaluate_heldout.py`. Those local files and per-response predictions are excluded from Git; the [published model card](https://huggingface.co/amp1414/ragtruth-smollm3-3b-qlora) supplies the public summary. No inference was rerun to prepare these documents.

The adapter's recorded confusion counts are 117 unsupported answers caught, 43 missed, 48 supported answers falsely flagged, and 692 supported answers accepted. Thus unsupported recall is `117/160 = 73.125%` (rounded to 73.13% in the README). Macro-F1 averages the two label F1 scores equally. Invalid outputs are errors rather than dropped examples. Always predicting `SUPPORTED` reaches 82.22% accuracy but only 0.4512 macro-F1, illustrating why accuracy alone is insufficient.

The reported +0.2956 macro-F1 gain compares matched NF4 baseline and adapter predictions on the same examples. The exploratory 95% interval [+0.2437, +0.3429] comes from 2,000 paired resamples of the 150 evidence-source clusters (seed 42), accounting for responses sharing evidence. It does not measure variation across training seeds, datasets, or production traffic. The test distribution, annotation ambiguity, missed unsupported answers, and false alarms limit deployment claims.

## Distribution and licensing

Original source code is [Apache-2.0](../LICENSE). RAGTruth, its underlying source passages, the base model, and dependencies retain their own terms. Consult the [RAGTruth project](https://github.com/ParticleMedia/RAGTruth) and [SmolLM3 model card](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) before obtaining or redistributing inputs. This repository's license does not grant new rights over those materials.

Keep raw data, review records, predictions, model weights, environment files, and generated results in the ignored locations. See the [publishing checklist](PUBLISH_CHECKLIST.md) before staging changes.
