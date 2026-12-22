"""Validate CUDA, BF16, and a tiny 4-bit bitsandbytes forward/backward kernel.

Does not download SmolLM3 or modify any model weights.
"""
from __future__ import annotations

from importlib.metadata import version


def main():
    import torch
    import bitsandbytes as bnb
    import transformers
    import peft
    import accelerate

    if not torch.cuda.is_available():
        raise RuntimeError("This PyTorch installation has no usable CUDA device")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 not supported")
    print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda)
    print("GPU:", torch.cuda.get_device_name(0))
    for name in ("transformers","peft","bitsandbytes","accelerate"):
        print(name,version(name))
    # A real NF4 GPU computation, not just an import, to catch bad Windows wheels.
    layer = bnb.nn.Linear4bit(16,8, bias=False, quant_type="nf4", compute_dtype=torch.bfloat16)
    layer = layer.to("cuda")
    x=torch.randn(2,16,device="cuda",dtype=torch.bfloat16,requires_grad=True)
    y=layer(x).square().mean()
    y.backward()
    torch.cuda.synchronize()
    if not torch.isfinite(y).item() or not torch.isfinite(x.grad).all().item():
        raise RuntimeError("NF4 GPU kernel produced nonfinite values")
    print("PASS: NF4 forward and backward on GPU, BF16 compute")


if __name__ == "__main__":
    main()
