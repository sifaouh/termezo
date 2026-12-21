"""Group-wise integer grids (e.g. GPTQ INT4) with a trainable full-precision latent.

Lets TerMeZO's boundary selection run on any fixed uniform grid, not only BitNet ternary.

Grid: per output row and per group of `group_size` input columns there is a fixed scale s;
the code is q = clamp(round(w / s), qmin, qmax) and the forward weight is s * q (weight-only,
activations stay bf16, i.e. W4A16). Scales are frozen at quantization time, so a latent
weight only changes the model when it crosses a decision boundary (k + 1/2) * s.

Boundary distance (what TerMeZO ranks; ternary absmean is the special case in quant/boundary.py):
    x = w / s,  k = clamp(floor(x), qmin, qmax - 1),  d = s * |x - (k + 1/2)|
i.e. the distance to the nearest boundary between two representable levels, so weights
clamped beyond the outermost level measure to the last boundary, not to a phantom one.

quant/gptq_latent.py produces the artifact this module loads: GPTQ's error-compensated
weights at the moment each column is rounded, which satisfy clamp(round(latent/s)) == code
exactly. The plain FP weights do not (later columns are shifted by error feedback).

Non-uniform grids (format "fp4_e2m1", NVFP4-style): the forward weight is s * L[j], L the 15 signed
E2M1 values {0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6}, j the nearest level to w / s, and the
boundaries are the midpoints between consecutive levels. Such grids carry a `levels` tensor (in
units of s); the integer path (levels=None) is unchanged.
"""
import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

QUANT_CONFIG = "quant_config.json"
LATENT_FILE_PREFIX = "latent"
QUANTIZED_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
E2M1_MAX = 6.0
E4M3_MAX = 448.0


def e2m1_levels(device=None):
    """The 15 distinct signed FP4 (E2M1) values, sorted, in units of the block scale."""
    m = torch.tensor(E2M1_MAGNITUDES, dtype=torch.float32, device=device)
    return torch.cat([-m.flip(0)[:-1], m])


def grid_levels(fmt, device=None):
    """Level tensor for a non-uniform format, None for the integer grid."""
    if fmt in (None, "int"):
        return None
    if fmt == "fp4_e2m1":
        return e2m1_levels(device)
    raise ValueError(f"unknown grid format {fmt!r}")


def _mids(levels):
    return 0.5 * (levels[1:] + levels[:-1])


def nearest_level(x, levels):
    """Round x (in units of s) to the nearest level; beyond the outermost levels it clamps."""
    return levels[torch.bucketize(x, _mids(levels))]


def _nearest_boundary(x, levels):
    """Nearest decision boundary (midpoint) to x, in units of s; outside the grid, the last one."""
    m = _mids(levels)
    j = torch.bucketize(x, m)
    lo, hi = m[(j - 1).clamp_(min=0)], m[j.clamp(max=m.numel() - 1)]
    return torch.where((x - lo).abs() <= (x - hi).abs(), lo, hi)


def nvfp4_global_scale(w):
    """Per-tensor FP32 scale so that every block scale fits E4M3: amax / (448 * 6)."""
    a = w.abs().amax().float()
    return torch.where(a == 0, torch.ones_like(a), a / (E4M3_MAX * E2M1_MAX))


def nvfp4_group_scale(w_group, global_scale):
    """NVFP4 block scale for a [rows, group] slice: amax/6, stored as E4M3 relative to global_scale."""
    xmax = w_group.abs().amax(dim=1).float()
    s = (xmax / E2M1_MAX / global_scale).clamp_(min=2.0 ** -9, max=E4M3_MAX)
    s = s.to(torch.float8_e4m3fn).float() * global_scale
    return torch.where(xmax == 0, torch.ones_like(s), s)


def int_range(bits, sym=True):
    """Signed code range used by GPTQ's symmetric quantizer (zero point 2^(b-1))."""
    if not sym:
        raise NotImplementedError("only symmetric grids are supported")
    return -(2 ** (bits - 1)), 2 ** (bits - 1) - 1


def sym_group_scale(w_group, bits):
    """GPTQ symmetric scale for a [rows, group] slice: s = 2 * max|w| / (2^b - 1)."""
    xmax = w_group.abs().amax(dim=1)
    xmax = torch.where(xmax == 0, torch.ones_like(xmax), xmax)
    return 2.0 * xmax / (2 ** bits - 1)


def fake_quant(w, scale, group_size, qmin, qmax, levels=None):
    """s * clamp(round(w / s)) for w [out, in], scale [out, in // group_size] (fp32).
    With `levels`: s * nearest level of w / s."""
    o, i = w.shape
    s = scale.unsqueeze(-1)
    x = w.view(o, i // group_size, group_size) / s
    q = nearest_level(x, levels.to(x.device)) if levels is not None else torch.clamp(torch.round(x), qmin, qmax)
    return (q * s).view(o, i)


def codes(w, scale, group_size, qmin, qmax, levels=None):
    """Integer codes, or for a level grid the level values (units of s), as w's shape."""
    o, i = w.shape
    x = w.view(o, i // group_size, group_size) / scale.unsqueeze(-1)
    if levels is not None:
        return nearest_level(x, levels.to(x.device)).view(o, i)
    return torch.clamp(torch.round(x), qmin, qmax).view(o, i)


def _boundary_dist_units(x, qmin, qmax, levels):
    if levels is not None:
        return (x - _nearest_boundary(x, levels.to(x.device))).abs_()
    k = torch.clamp(torch.floor(x), qmin, qmax - 1)
    return (x - (k + 0.5)).abs_()


def grid_boundary_distance(w, scale, group_size, qmin, qmax, levels=None):
    """Distance of every latent in w [out, in] to its nearest decision boundary, flattened."""
    o, i = w.shape
    s = scale.unsqueeze(-1)
    x = w.view(o, i // group_size, group_size) / s
    return (_boundary_dist_units(x, qmin, qmax, levels) * s).view(-1)


def _scale_at(param, idx):
    o, i = param.shape
    g = param.grid_group
    return param.grid_scale.view(-1)[(idx // i) * (i // g) + (idx % i) // g]


def grid_boundary_distance_at(param, idx):
    """Same as grid_boundary_distance, only at flat indices idx (int tensor) of param."""
    idx = idx.long()
    s = _scale_at(param, idx)
    x = param.data.view(-1)[idx] / s
    return _boundary_dist_units(x, param.grid_qmin, param.grid_qmax, getattr(param, "grid_levels", None)) * s


def grid_below_boundary_at(param, idx):
    """True where the latent sits below its nearest boundary (an increase crosses it)."""
    idx = idx.long()
    x = param.data.view(-1)[idx] / _scale_at(param, idx)
    levels = getattr(param, "grid_levels", None)
    if levels is not None:
        return x < _nearest_boundary(x, levels.to(x.device))
    k = torch.clamp(torch.floor(x), param.grid_qmin, param.grid_qmax - 1)
    return x < k + 0.5


def is_grid_param(param):
    return getattr(param, "grid_scale", None) is not None


class GridQuantLinear(nn.Module):
    """nn.Linear replacement: trainable latent `weight`, frozen per-group `grid_scale`.

    Forward uses the quantized weight; when gradients are on (BP), the straight-through
    estimator passes them to the latent. The scale and grid metadata are also attached to
    the weight Parameter so optimizers that only see parameters can compute boundary distances.
    """

    def __init__(self, in_features, out_features, bias, group_size, qmin, qmax, levels=None):
        super().__init__()
        assert in_features % group_size == 0, (in_features, group_size)
        self.in_features, self.out_features = in_features, out_features
        self.group_size, self.qmin, self.qmax = group_size, qmin, qmax
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.register_buffer("grid_scale", torch.ones(out_features, in_features // group_size))
        # Non-uniform grid (e.g. FP4 E2M1): level values in units of the scale; None = integer grid.
        if levels is not None:
            self.register_buffer("grid_levels", levels.clone().float())
        else:
            self.grid_levels = None
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        self._eval_cache = None
        self._tag_param()

    def _tag_param(self):
        p = self.weight
        p.grid_scale, p.grid_group, p.grid_qmin, p.grid_qmax = self.grid_scale, self.group_size, self.qmin, self.qmax
        p.grid_levels = self.grid_levels

    def _apply(self, fn, *args, **kwargs):
        # .to()/.cuda() replace buffers and may replace the Parameter: re-attach the metadata.
        out = super()._apply(fn, *args, **kwargs)
        self._tag_param()
        self._eval_cache = None
        return out

    def quantized_weight(self):
        return fake_quant(self.weight, self.grid_scale, self.group_size, self.qmin, self.qmax, self.grid_levels)

    def forward(self, x):
        w = self.weight
        if torch.is_grad_enabled() and w.requires_grad:
            w = w + (self.quantized_weight() - w).detach()           # STE
        elif self._eval_cache is not None:
            w = self._eval_cache
        else:
            w = self.quantized_weight()
        return F.linear(x, w if w.dtype == x.dtype else w.to(x.dtype), self.bias)

    def cache_quantized(self, dtype=torch.bfloat16):
        """Freeze s*q in `dtype` for many forwards without updates (generation-heavy eval)."""
        with torch.no_grad():
            self._eval_cache = self.quantized_weight().to(dtype)

    def drop_cache(self):
        self._eval_cache = None

    def extra_repr(self):
        grid = "fp4-e2m1" if self.grid_levels is not None else f"codes=[{self.qmin},{self.qmax}]"
        return f"in={self.in_features}, out={self.out_features}, group={self.group_size}, {grid}"


def _set_module(model, name, new):
    parent, child = name.rsplit(".", 1)
    setattr(model.get_submodule(parent), child, new)


def is_quantized_artifact(path):
    return os.path.isdir(path) and os.path.isfile(os.path.join(path, QUANT_CONFIG))


def load_quantized_model(path, dtype=torch.float32, device="cuda", attn_implementation="sdpa"):
    """Build the model from a quant/gptq_latent.py artifact.

    Quantized linears become GridQuantLinear with the GPTQ latent as `weight`; every other
    tensor (embeddings, lm_head, norms) comes from the FP model. Returns (model, tokenizer, qcfg).
    """
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    qcfg = json.load(open(os.path.join(path, QUANT_CONFIG)))
    cfg = AutoConfig.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(qcfg["fp_model_path"], config=cfg, torch_dtype=dtype,
                                                 device_map={"": device}, attn_implementation=attn_implementation)
    qmin, qmax, g = qcfg["qmin"], qcfg["qmax"], qcfg["group_size"]
    fmt = qcfg.get("format", "int")
    levels = grid_levels(fmt)
    shards = sorted(f for f in os.listdir(path) if f.startswith(LATENT_FILE_PREFIX) and f.endswith(".safetensors"))
    tensors = {}
    for f in shards:
        tensors.update(load_file(os.path.join(path, f), device="cpu"))
    n = 0
    for name in qcfg["quantized_modules"]:
        old = model.get_submodule(name)
        # group_size -1 = one scale per output channel, 0 = one per tensor (stored per row, all equal):
        # either way a single group spans the row.
        gm = old.in_features if g in (-1, None, 0) else g
        new = GridQuantLinear(old.in_features, old.out_features, old.bias is not None, gm, qmin, qmax, levels)
        new.weight.data = tensors.pop(f"{name}.latent").to(device, dtype)
        new.grid_scale.data = tensors.pop(f"{name}.scale").to(device, torch.float32)
        if levels is not None:
            new.grid_levels.data = new.grid_levels.data.to(device)
        if old.bias is not None:
            new.bias.data = old.bias.data
        new._tag_param()
        _set_module(model, name, new)
        n += 1
        del old
    torch.cuda.empty_cache()
    tok = AutoTokenizer.from_pretrained(path)
    gtag = {-1: "per-channel", None: "per-channel", 0: "per-tensor"}.get(g, f"g{g}")
    ftag = f"FP4-E2M1 {gtag}" if levels is not None else f"INT{qcfg['bits']} {gtag}, codes [{qmin},{qmax}]"
    print(f"Loaded quantized artifact {path}: {n} GridQuantLinear ({ftag}), latent dtype {dtype}")
    return model, tok, qcfg
