from contextlib import nullcontext

import torch

from termezo.modes import is_zo_mode

DTYPE_MAP = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def zo_autocast_context(config):
    """Autocast context for ZO forwards, shared by MeZO training and trainer.py eval.

    bf16 on CUDA by default. Follows --zo_latent_precision if set (float32 = no
    autocast), so the ablation actually changes matmul precision.
    """
    if not str(getattr(config, "device", "cpu")).startswith("cuda"):
        return nullcontext()
    override = getattr(config, "zo_latent_precision", None)
    dtype = DTYPE_MAP.get(override, torch.bfloat16) if override else torch.bfloat16
    if dtype is torch.float32:
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=dtype)


def resolve_load_dtype(config, default: str):
    """Return the dtype weights are stored in.

    ZO modes keep float32 latents (tiny finite differences; forward autocasts to
    bf16) unless --zo_latent_precision overrides it for ablation. BP uses
    --weight_precision.
    """
    if is_zo_mode(getattr(config, "training_mode", "")):
        override = getattr(config, "zo_latent_precision", None)
        if override:
            if override not in DTYPE_MAP:
                raise ValueError(
                    f"Unsupported zo_latent_precision='{override}'. "
                    "Choose from: float32, float16, bfloat16."
                )
            return DTYPE_MAP[override]
        return torch.float32
    dtype_str = getattr(config, "weight_precision", default)
    return DTYPE_MAP.get(dtype_str, DTYPE_MAP[default])
