"""Transformers v5 QLoRA TrainingArguments contract: tested without a model load."""
from __future__ import annotations

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from train_qlora import training_arguments_kwargs, make_training_arguments


def test_v5_training_args_have_no_removed_fields():
    kwargs = training_arguments_kwargs(Path("results/unit_test"), smoke=False)
    assert kwargs["warmup_steps"] == 0.03  # Fractional steps in Transformers v5.
    assert not {"warmup_ratio", "save_safetensors", "overwrite_output_dir"} & set(kwargs)
    assert kwargs["max_steps"] == -1
    assert kwargs["gradient_accumulation_steps"] == 8
    assert kwargs["bf16"] is True


def test_smoke_preserves_two_optimizer_step_setting():
    kwargs = training_arguments_kwargs(Path("results/unit_test"), smoke=True)
    assert kwargs["max_steps"] == 2
    assert kwargs["save_steps"] == 2


def test_fail_fast_on_unexpected_training_args_api():
    class IncompatibleArgs:
        def __init__(self, output_dir, warmup_steps):
            self.output_dir = output_dir

    with pytest.raises(RuntimeError, match="TrainingArguments API rejected fields"):
        make_training_arguments(Path("results/unit_test"), smoke=True, training_args_cls=IncompatibleArgs)


def test_make_training_args_passes_all_keys_without_silent_filtering():
    class CompatibleArgs:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    instance = make_training_arguments(Path("results/unit_test"), smoke=True,
                                       training_args_cls=CompatibleArgs)
    assert instance.kwargs == training_arguments_kwargs(Path("results/unit_test"), smoke=True)
