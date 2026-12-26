
"""Run the existing fine-tuned SmolLM3 verifier on one QA example."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from audit_ragtruth import MODEL_ID, SYSTEM_PROMPT, TOKENIZER_REVISION
from baseline_core import parse_prediction

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


ADAPTER_DIR = ROOT / "results/milestone_c/natural_1epoch/adapter_final"
MAX_INPUT = 1152

def main():
    example = json.load(sys.stdin)

    question = example["question"]
    evidence = example["context"]
    answer = example["answer"]

    if not ADAPTER_DIR.is_dir():
        raise FileNotFoundError(f"Adapter not found: {ADAPTER_DIR}")

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with BF16 support is required")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        revision=TOKENIZER_REVISION,
    )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Question:\n{question}\n\n"
                f"Evidence:\n{evidence}\n\n"
                f"Answer to verify:\n{answer}"
            ),
        },
    ]

    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=True,
        enable_thinking=False,
    )

    length = encoded["input_ids"].shape[-1]

    if not 16 <= length <= MAX_INPUT:
        raise ValueError(
            f"Input has {length} tokens; allowed range is 16–{MAX_INPUT}"
        )

    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=TOKENIZER_REVISION,
        dtype=torch.bfloat16,
        device_map={"": 0},
        quantization_config=quantization,
        attn_implementation="sdpa",
    )

    model = PeftModel.from_pretrained(
        model, ADAPTER_DIR, is_trainable=False
    )
    model.eval()

    inputs = {
        key: value.to("cuda")
        for key, value in encoded.items()
        if key in ("input_ids", "attention_mask")
    }

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=12,
            do_sample=False,
            use_cache=True,
            pad_token_id=(
                tokenizer.pad_token_id
                if tokenizer.pad_token_id is not None
                else tokenizer.eos_token_id
            ),
        )

    raw = tokenizer.decode(
        output[0, length:],
        skip_special_tokens=True,
    )

    print(json.dumps({
        "label": parse_prediction(raw),
        "raw_output": raw,
        "input_tokens": int(length),
    }))


if __name__ == "__main__":
    main()
