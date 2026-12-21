"""
QALoRA + MeZO — quantization-aware LoRA baseline for terMeZO comparison.

Base ternary layers are frozen; each gets LoRA adapters (A, B) that are
themselves ternary-quantized with int8 activations, so the adapter path also
avoids FP multiplication. Only the float32 A/B latents are trained, by plain
MeZO (quantization happens on the fly in QALoRALinear.forward).

    y = base_ternary(x)  +  (alpha / r) * ternary_linear(B, q(ternary_linear(A, q(x))))

where q(·) is per-token int8 activation quantization and ternary_linear applies
per-tensor 1.58-bit weight quantization to A / B.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from termezo.optim.mezo import MeZO
from termezo.quant.layers import TERNARY_LAYER_TYPES


def _act_quant(x: torch.Tensor) -> torch.Tensor:
    """Per-token symmetric int8 activation quant (dequantized)."""
    scale = 127.0 / x.abs().amax(dim=-1, keepdim=True).clamp_(min=1e-5)
    return (x * scale).round().clamp_(-128, 127) / scale


def _weight_quant_ternary(w: torch.Tensor) -> torch.Tensor:
    """Per-tensor 1.58-bit {-1,0,+1} weight quant (dequantized)."""
    scale = 1.0 / w.abs().mean().clamp_(min=1e-5)
    return (w * scale).round().clamp_(-1, 1) / scale


class QALoRALinear(nn.Module):
    """Frozen ternary layer plus ternary-quantized low-rank adapters.

    B is zero-initialized, so the adapter delta is 0 at step 0.
    """

    def __init__(self, base: nn.Module, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.r = r
        self.scaling = float(alpha) / r

        dev = base.weight.device
        # float32 latents, matching MeZO's latent dtype.
        self.lora_A = nn.Parameter(torch.empty(r, self.in_features, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, r, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        # Ternary low-rank path
        xq = _act_quant(x.to(self.lora_A.dtype))
        h = F.linear(xq, _weight_quant_ternary(self.lora_A))
        hq = _act_quant(h)
        delta = F.linear(hq, _weight_quant_ternary(self.lora_B))
        return out + self.scaling * delta.to(out.dtype)


def inject_qalora_adapters(model, r: int = 8, alpha: float = 16.0, verbose: bool = True):
    """Freeze all params and wrap each ternary layer in QALoRALinear; only adapters stay trainable."""
    for p in model.parameters():
        p.requires_grad_(False)

    target_names = [name for name, mod in model.named_modules()
                    if isinstance(mod, TERNARY_LAYER_TYPES)]

    count = 0
    for name in target_names:
        if '.' in name:
            parent = model.get_submodule(name.rsplit('.', 1)[0])
            attr = name.rsplit('.', 1)[-1]
        else:
            parent, attr = model, name
        base = getattr(parent, attr)
        setattr(parent, attr, QALoRALinear(base, r=r, alpha=alpha))
        count += 1

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if verbose:
        print(f"[QALoRA] injected {count} ternary LoRA adapters (r={r}, alpha={alpha})")
        print(f"[QALoRA] trainable adapter params: {n_train / 1e6:.3f}M")
    return model


class QALoRAMeZO(MeZO):
    """Vanilla MeZO over ternary LoRA adapters; adapters are injected before MeZO collects params."""

    def __init__(self, model, tokenizer, config, rademacher=True):
        r = int(getattr(config, 'lora_r', 8))
        alpha = float(getattr(config, 'lora_alpha', 16))
        inject_qalora_adapters(model, r=r, alpha=alpha)
        super().__init__(model, tokenizer, config, rademacher)
