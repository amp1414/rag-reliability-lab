# RAG Reliability Lab

**Evidence-groundedness verification using SmolLM3-3B, QLoRA, and RAGTruth.**

This repository contains the Python research pipeline used to audit RAGTruth's question-answering examples, establish zero-shot baselines, fine-tune a lightweight evidence-groundedness verifier, and evaluate it on an untouched held-out test split. A minimal LangChain/LangGraph RAG integration is the next phase; **it is not yet implemented**.

**Published LoRA adapter and full model card:** [amp1414/ragtruth-smollm3-3b-qlora](https://huggingface.co/amp1414/ragtruth-smollm3-3b-qlora)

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

## What was built

| Phase | Engineering work | Status |
| --- | --- | --- |
| A | Original RAGTruth audit, label projection, source-group partitioning, overlap review and filtering | Complete |
| B | BF16 SmolLM3 zero-shot baseline and classification metrics | Complete |
| C | 4-bit NF4 baseline, one-epoch completion-only QLoRA SFT, and paired validation comparison | Complete |
| D | Frozen experiment lock, validation error analysis, and final 900-example held-out comparison | Complete |
| E | Small LangChain retrieval/generation pipeline with a separate verifier stage | Planned |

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

## Repository contents

- `scripts/`: dataset auditing, baseline inference, QLoRA training/evaluation, experiment locking, error analysis, and held-out comparison.
- `tests/`: offline regression tests for the evaluation pipeline and its safeguards.
- `requirements-*.txt`: dependency records for different stages. `requirements-audit-lock.txt`, if retained locally, represents one original environment snapshot and is not a cross-platform installation guarantee.
- `docs/PUBLISH_CHECKLIST.md`: repository-publishing and secret-handling safeguards.

**Intentionally not in Git:** `.env` files, raw or processed data, saved predictions and reports under `results/`, virtual environments, model weights, and generated archives. Model weights are distributed separately via Hugging Face Hub; private or non-redistributable data must not be committed. Public summary numbers are recorded above.

## Local development

Use Python 3.11. GPU training was performed on Windows with an NVIDIA RTX 4070 Laptop GPU, CUDA-enabled PyTorch, `transformers`, `peft`, `bitsandbytes`, and `accelerate`. Reproducing GPU training requires a compatible PyTorch/CUDA installation; the original local environment used PyTorch `2.11.0+cu128` and Transformers `5.22.2`.

```powershell
python -m venv .venv
& ".\.venv\Scripts\Activate.ps1"
python -m pip install -r requirements-audit.txt
python -m pip install -r requirements-qlora.txt
python -m pytest -q
```

**Reproduction caveat:** The full experiments require downloading the original RAGTruth inputs and reconstructing the audited source-safe split and human-reviewed overlap decisions. The repository does not include the local `data/` and `results/` directories. Not every experiment can be rerun end-to-end with only the commands above. The public model card contains additional model and inference details.

The user-verified development environment ran **116 tests successfully** before the GitHub publishing preparation. No training was rerun or test metrics recomputed by this README update.

## Limitations and roadmap

The verifier misses some unsupported answers and can falsely reject supported answers. It is tested on a RAGTruth QA population with a particular generator/model mixture and label policy; original source labels contain annotation ambiguity and quality flags. It should initially act as a **flagging/abstention component**, not an unquestioned truth oracle.

Next: implement a small LangChain RAG application with a separate QLoRA verification stage, compare with a trusted external faithfulness evaluator under matched inputs, and measure practical answer coverage, false alarms, unsupported-answer misses, and latency. No multi-agent architecture or cloud deployment is planned for the initial version.

## Attribution

- [RAGTruth](https://github.com/ParticleMedia/RAGTruth) — original benchmark and annotations (consult its license and dataset terms).
- [HuggingFaceTB/SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) — pretrained model (Apache-2.0).
- [Published project adapter](https://huggingface.co/amp1414/ragtruth-smollm3-3b-qlora) — the adapter's Hub repository declares Apache-2.0.

The code repository's license should be declared separately; the adapter's license does not automatically license this code.
