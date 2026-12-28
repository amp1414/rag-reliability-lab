# RAG Reliability Lab

[![CI](https://github.com/amp1414/rag-reliability-lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/amp1414/rag-reliability-lab/actions/workflows/ci.yml)

**Evidence-groundedness verification using SmolLM3-3B, QLoRA, and RAGTruth.**

This repository contains the Python research pipeline used to audit RAGTruth's question-answering examples, establish zero-shot baselines, fine-tune a lightweight evidence-groundedness verifier, and evaluate it on an untouched held-out test split. The [local LangGraph prototype](docs/MILESTONE_E.md) applies this verifier to Gemini answers about the project.

Given a question, retrieved evidence, and a candidate answer, the verifier predicts `SUPPORTED` or `UNSUPPORTED`. The goal is to catch answers that go beyond their evidence, even when they sound plausible.

**Published LoRA adapter and full model card:** [amp1414/ragtruth-smollm3-3b-qlora](https://huggingface.co/amp1414/ragtruth-smollm3-3b-qlora)

[Training guide](docs/TRAINING.md) | [Fine-tuning code](scripts/train_qlora.py) | [Held-out metrics](reports/heldout_summary.json) | [LangGraph application](app/rag_graph.py) | [Development results](reports/milestone_e_summary.json) | [Setup](#local-development) | [Reproducibility](docs/REPRODUCIBILITY.md) | [Limitations](#limitations-and-roadmap)

## Results: final held-out QA test

All results below use the same **900 original RAGTruth QA test responses from 150 evidence-source groups**. The LoRA adapter and evaluation settings were fixed before the official test evaluation.

| Metric | Untrained NF4 backbone | NF4 + trained QLoRA adapter |
| --- | ---: | ---: |
| Macro-F1 | 0.5336 | **0.8292** |
| Accuracy | 76.33% | **89.89%** |
| Unsupported-answer precision | 26.47% | **70.91%** |
| Unsupported-answer recall | 16.88% | **73.13%** |
| Invalid predictions | 5 / 900 | **0 / 900** |

For the trained model: **117** unsupported answers correctly flagged, **43** unsupported answers missed, **48** supported answers incorrectly flagged, and **692** supported answers correctly accepted. The gain in macro-F1 over the matched NF4 control was **+0.2956**; the exploratory 95% paired source-cluster bootstrap interval was **[+0.2437, +0.3429]** (2,000 resamples of 150 source groups).

These results characterize a **binary evidence-support classifier**, not a factuality guarantee. Supported answers can still be incomplete or unhelpful. They do not establish generalization to arbitrary documents, live RAG systems, or other domains.

Macro-F1 weights the two classes equally; accuracy alone can hide missed unsupported answers (740 of 900 test answers are supported). Unsupported recall measures how many unsupported answers were caught; precision measures how many flagged answers were actually unsupported. Invalid outputs count as errors. See [reproducibility and result provenance](docs/REPRODUCIBILITY.md) for the recorded sources, protocol, and reproduction limits.

## What was built

| Phase | Engineering work | Status |
| --- | --- | --- |
| A | Original RAGTruth audit, label projection, source-group partitioning, overlap review and filtering | Complete |
| B | BF16 SmolLM3 zero-shot baseline and classification metrics | Complete |
| C | 4-bit NF4 baseline, one-epoch completion-only QLoRA SFT, and paired validation comparison | Complete |
| D | Frozen experiment lock, validation error analysis, and final 900-example held-out comparison | Complete |
| E | LangChain retrieval, Gemini generation, persistent GPU verification and LangGraph routing | Implemented locally |

### Data and methods

- Original data: [RAGTruth](https://github.com/ParticleMedia/RAGTruth), QA subset.
- Labels: any annotated hallucination span is `UNSUPPORTED`; no annotated spans is `SUPPORTED` (not necessarily a complete or useful answer).
- Training: **4,122 good-quality QA responses**, 2,837 supported and 1,285 unsupported, from **707 evidence-source groups**. No class balancing or oversampling.
- Validation: **729 good-quality QA responses**, from 125 evidence-source groups, used for model selection.
- Held-out test: **900 original QA responses**, including original quality flags, from 150 source groups; test used once with the locked protocol.
- Backbone: [`HuggingFaceTB/SmolLM3-3B`](https://huggingface.co/HuggingFaceTB/SmolLM3-3B), pinned revision prefix `b49c77130b34`.
- Fine-tuning: 4-bit NF4 QLoRA; rank 8, LoRA alpha 16, physical batch size 1, gradient accumulation 8, learning rate `2e-4`, one epoch, 516 optimizer steps, maximum SFT sequence length 1,152 without truncation.
- Task: classify whether a candidate answer is fully supported by supplied question/evidence, not by outside knowledge. The SFT loss is restricted to the label completion.
- Reliability: evidence-source grouping and filtered overlap candidates reduce known leakage risks but do **not** prove no possible semantic overlap.

**Why QLoRA?** A frozen 4-bit backbone plus small trainable adapters makes adaptation practical on the project's RTX 4070 Laptop GPU. Completion-only loss teaches the two-label task while gradient accumulation and checkpointing control memory use. Comparing against the same NF4 backbone separates the adapter's training effect from quantization differences; full-model fine-tuning was not benchmarked.

## Local RAG prototype

Run `python app/run_rag_session.py` after [setting up the application and CUDA environments](docs/MILESTONE_E.md). LangChain retrieves six chunks from this README and the reproduction guide. Gemini drafts an answer. A single SmolLM3 worker checks each candidate against the retrieved evidence. LangGraph releases only approved answers and distinguishes rejections from verification errors.

On a small development stress test, the verifier caught only **2 of 5** deliberately unsupported claims. The held-out RAGTruth scores above describe a different population and task setting.

Retrieval uses `README.md` and `docs/REPRODUCIBILITY.md`. Edits to either can change rankings and verifier input lengths. The published retrieval scores describe the earlier corpus.

## Repository contents

- `app/` contains the graph, session runner, verifier client and worker.
- `eval/scripts/` runs diagnostics against fixtures in `eval/milestone_e/`.
- `examples/` contains early retrieval, generation and routing demos.

- `scripts/`: dataset auditing, baseline inference, QLoRA training/evaluation, experiment locking, error analysis, and held-out comparison.
- `tests/`: offline regression tests for the evaluation pipeline and its safeguards.
- `.github/workflows/ci.yml`: Python 3.11 CPU tests on pushes and pull requests.
- `requirements-test.txt`: minimal, directly pinned offline test dependencies.
- `requirements-*.txt`: dependency records for different stages. `requirements-audit-lock.txt`, if retained locally, represents one original environment snapshot and is not a cross-platform installation guarantee.
- `docs/REPRODUCIBILITY.md`: verified commands, experiment dependencies, and missing artifacts.
- `docs/PUBLISH_CHECKLIST.md`: repository-publishing and secret-handling safeguards.

**Intentionally not in Git:** `.env` files, raw or processed data, saved predictions and reports under `results/`, virtual environments, model weights, and generated archives. Model weights are distributed separately via Hugging Face Hub; private or non-redistributable data must not be committed. Public summary numbers are recorded above.

## Local development

Use Python 3.11 in a fresh checkout. The tests need no model weights, datasets, API keys, Hugging Face login, or GPU. Install CPU-only PyTorch before the test requirements to avoid downloading CUDA dependencies. Package installation needs internet access; the tests run offline.

```powershell
python -m venv venv
& ".\venv\Scripts\Activate.ps1"
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-test.txt
python -m pip check
python -m pytest -q
```

On Linux, activate the environment with `source venv/bin/activate`; the remaining commands are the same. Keep this CPU test environment separate from an existing GPU research environment.

The suite contains **116 offline regression tests**, including split integrity, label parsing, completion-only masking, paired comparisons, and experiment-lock guards. These checks validate pipeline behavior on synthetic fixtures; they do not reproduce model performance or test the installed Transformers training API end-to-end.

**Reproduction boundary:** You can run the tests and regenerate the initial audit from pinned public inputs. The exact trained experiment additionally requires unpublished human-reviewed overlap decisions, filtered manifests, predictions, and the experiment lock. Follow [the reproduction guide](docs/REPRODUCIBILITY.md) for commands and prerequisites. GPU training originally used Windows, PyTorch `2.11.0+cu128`, and Transformers `5.22.2`; the CPU test setup is not a training environment.

## Limitations and roadmap

The verifier misses some unsupported answers and can falsely reject supported answers. It is tested on a RAGTruth QA population with a particular generator/model mixture and label policy; original source labels contain annotation ambiguity and quality flags. It should initially act as a **flagging/abstention component**, not an unquestioned truth oracle.

The local prototype has no production deployment. Numerical attribution errors and missing evidence remain open problems. See the [development results and limitations](docs/MILESTONE_E.md).

## License and attribution

Original project source code is licensed under the [Apache License 2.0](LICENSE). Copyright 2026 amp1414.

- [RAGTruth](https://github.com/ParticleMedia/RAGTruth) — original benchmark and annotations (consult its license and dataset terms).
- [HuggingFaceTB/SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) — pretrained model (Apache-2.0).
- [Published project adapter](https://huggingface.co/amp1414/ragtruth-smollm3-3b-qlora) — the adapter's Hub repository declares Apache-2.0.

This source-code license does not relicense upstream models, datasets, or dependencies. Their own licenses, notices, and conditions apply. RAGTruth records and source passages are not distributed here; consult the upstream project and underlying data sources before use or redistribution.
