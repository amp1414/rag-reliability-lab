"""Development-only JSONL verifier worker; keeps the frozen SmolLM3 adapter loaded once.

Run with the project's ORIGINAL CUDA environment:
    .venv/Scripts/python.exe app/verify_batch.py < requests.jsonl

Each input line: {"question": str, "context": str, "answer": str}
Each output line: {"label": ..., "raw_output": ..., "input_tokens": ..., "inference_seconds": ...}

The training pipeline and original app/verify.py remain untouched.
"""

from __future__ import annotations

from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from audit_ragtruth import MODEL_ID, SYSTEM_PROMPT, TOKENIZER_REVISION
from baseline_core import parse_prediction
from freeze_qa_protocol import ADAPTER_DIR

MAX_INPUT = 1152
MAX_NEW = 12


def main() -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with BF16 support is required")

    adapter_dir = ROOT / ADAPTER_DIR
    if not (adapter_dir / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Missing original adapter: {adapter_dir}")

    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    # Library progress messages should not contaminate the JSONL stdout protocol.
    with redirect_stdout(sys.stderr):
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            revision=TOKENIZER_REVISION,
            dtype=torch.bfloat16,
            device_map={"": 0},
            quantization_config=quant,
            attn_implementation="sdpa",
        )
        model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=False)
        model.eval()
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_ID, revision=TOKENIZER_REVISION
        )

    pad_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )

    for index, line in enumerate(sys.stdin, 1):
        if not line.strip():
            continue
        try:
            request = json.loads(line)
            if not isinstance(request, dict):
                raise ValueError("JSON request must be an object")
            question = request["question"]
            context = request["context"]
            answer = request["answer"]
            if not all(isinstance(x, str) for x in (question, context, answer)):
                raise ValueError("question, context and answer must be strings")

            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Question:\n{question}\n\nEvidence:\n{context}"
                        f"\n\nAnswer to verify:\n{answer}"
                    ),
                },
            ]
            with redirect_stdout(sys.stderr):
                encoded = tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            inputs = {
                key: val.to("cuda")
                for key, val in encoded.items()
                if key in ("input_ids", "attention_mask")
            }
            n = int(inputs["input_ids"].shape[-1])
            if not 16 <= n <= MAX_INPUT:
                result = {
                    "label": "INVALID",
                    "raw_output": "",
                    "input_tokens": n,
                    "error": f"Input is outside the 16..{MAX_INPUT} token limit; no truncation",
                }
            else:
                torch.cuda.synchronize()
                start = time.perf_counter()
                with torch.inference_mode(), redirect_stdout(sys.stderr):
                    output = model.generate(
                        **inputs,
                        max_new_tokens=MAX_NEW,
                        do_sample=False,
                        use_cache=True,
                        pad_token_id=pad_id,
                    )
                torch.cuda.synchronize()
                duration = time.perf_counter() - start
                raw = tokenizer.decode(output[0, n:], skip_special_tokens=True)
                result = {
                    "label": parse_prediction(raw),
                    "raw_output": raw,
                    "input_tokens": n,
                    "inference_seconds": round(duration, 6),
                }
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            result = {
                "label": "INVALID",
                "raw_output": "",
                "error": f"Invalid request at input line {index}: {exc}",
            }
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
