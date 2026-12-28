# Training the evidence verifier

Given a question, evidence and a candidate answer, SmolLM3 predicts whether the evidence supports the answer. The [training script](../scripts/train_qlora.py) configures QLoRA and the [data and loss code](../scripts/finetune_core.py) builds each supervised example.

## Data and leakage controls

The [audit](../scripts/audit_ragtruth.py) uses the QA subset of [RAGTruth](https://github.com/ParticleMedia/RAGTruth). Any annotated hallucination span makes the answer `UNSUPPORTED`. With no spans it is `SUPPORTED`, which can include incomplete answers.

Responses sharing a source or identical normalized evidence stay together. The official test split stays fixed. A seeded shuffle of training groups selects roughly 15% of responses for validation. Semantic similarity and full-text overlap flag pairs for manual review. For confirmed shared evidence, the [filter](../scripts/finalize_overlap_review.py) excludes groups overlapping test from training or validation, then drops training groups overlapping retained validation. Review can miss semantic overlap.

The filtered run used 4,122 good-quality training responses with their natural class frequencies and 729 good-quality validation responses. See [audit commands and pinned revisions](REPRODUCIBILITY.md#public-audit-reproduction). Original decisions, raw files, both manifests and audit outputs are absent from Git. The public checkout alone cannot recreate the exact run.

## Recorded configuration

QLoRA reduced memory use on an RTX 4070 Laptop GPU by freezing [SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) in 4-bit NF4 with double quantization and BF16 computation. Only the low-rank adapters were trained.

| Setting | Recorded value |
| --- | --- |
| LoRA | All linear layers, rank 8, alpha 16, dropout 0.05 |
| Optimization | AdamW, learning rate `2e-4`, cosine schedule |
| Batch | One example per device, eight gradient accumulation steps |
| Duration | One epoch, 516 optimizer steps |
| Sequences | Up to 1,152 tokens, no truncation or packing |

Completion-only supervised fine-tuning masks the prompt and padding from the loss. The target is the assistant label and its terminator. The training prefix must match the inference prompt, which omits the gold label.

## Commands and prerequisites

Run from the repository root in the [CUDA environment](MILESTONE_E.md#local-operation-on-windows). The environment check exercises a small GPU kernel. The remaining commands document the research workflow. Use a separate workspace with the required inputs because preflight and evaluation write local outputs.

```sh
python scripts/check_qlora_env.py
```

Training preflight needs the audited files above and the pinned tokenizer. It checks examples, masking and sequence lengths before model training.

```sh
python scripts/train_qlora.py --preflight-only
```

For validation, the adapter evaluator also requires the matching parent training configuration and report. The paired comparison needs all three saved prediction sets, including the earlier BF16 baseline.

```sh
python scripts/evaluate_qlora.py --mode base4bit
python scripts/evaluate_qlora.py --mode adapter --adapter-dir results/milestone_c/natural_1epoch/adapter_final
python scripts/compare_qlora.py
```

The adapter improved validation macro-F1 over both baselines and unsupported precision and recall over NF4. The protocol froze the selected adapter, inputs, scripts and validation outputs before [held-out evaluation](../scripts/evaluate_heldout.py). With the original local lock and artifacts, `python scripts/freeze_qa_protocol.py verify` checks the 28 fingerprints without inference.

The [final comparison](../reports/heldout_summary.json) used all 900 original test answers, including quality flags. Both runs used the same NF4 backbone, greedy decoding and first-line label parser. Invalid outputs count as errors. The test did not guide model selection.

## Inference from a fresh checkout

Open the [Hub files](https://huggingface.co/amp1414/ragtruth-smollm3-3b-qlora/tree/main) and download `adapter_config.json` and `adapter_model.safetensors` into `results/milestone_c/natural_1epoch/adapter_final/`. Keep any existing frozen run intact. The [model card and license](https://huggingface.co/amp1414/ragtruth-smollm3-3b-qlora) accompany the adapter on the Hub. Follow the [application setup](MILESTONE_E.md#local-operation-on-windows) to run inference with the base model. The adapter alone cannot satisfy the research provenance checks.
