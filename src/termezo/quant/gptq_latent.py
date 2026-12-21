"""GPTQ (Frantar et al., 2023) group-wise INT-b quantization that keeps the latent.

    termezo-gptq --model Qwen/Qwen3-8B --bits 4 --group_size -1 --act_order \
        --out checkpoints/gptq/qwen3-8b-int4-pc-actorder

GPTQ rounds columns left to right and folds each column's rounding error into the columns not
yet rounded. The value a column holds when it is rounded (its error-compensated weight) is saved
as the latent: clamp(round(latent / s)) reproduces GPTQ's code exactly, so TerMeZO sees real
within-cell positions. Symmetric grid; --group_size -1 = one scale per output channel from the original
row (optionally with --act_order), else per-group scales from the group's compensated weights; damping 1%.
Layers are quantized sequentially, each from the outputs of the already-quantized layers before it.

Artifact: config/tokenizer of the FP model, quant_config.json, latent-*.safetensors holding
"<module>.latent" (fp32 [out, in]) and "<module>.scale" (fp32 [out, in / group]). The other tensors
(embeddings, lm_head, norms) are read from the FP model at load time (src/termezo/quant/grid_quant.py).
Also prints wikitext-2 perplexity for FP, RTN and GPTQ as a sanity check (GPTQ should beat RTN).

--format fp4_e2m1 (NVFP4-style; use --group_size 16): non-uniform E2M1 levels, block scale amax/6 stored
as E4M3 relative to a per-tensor FP32 scale; the latent satisfies nearest_level(latent / s) * s == code.
--group_size 0 = one FP32 scale per tensor (FP4: amax/6, INT: 2*amax/(2^b-1)), from the original weights;
stored like per-channel scales (one per row, all equal), so act_order applies. With --clip_search the scale
is alpha * that, alpha in {0.01, ..., 1} minimising ||W - Q(W)||^2 (outliers clip to the outermost level):
like BitNet's absmean scale, the bulk of the weights sets the grid instead of the largest one.
Groups smaller than --blocksize get their scale inside the block, from the compensated weights at the
group's first column (as reference GPTQ does without static groups).
"""
import argparse
import gzip
import json
import math
import os
import random
import time

import torch
import torch.nn as nn

from termezo.quant.grid_quant import (QUANT_CONFIG, LATENT_FILE_PREFIX, QUANTIZED_SUFFIXES, E2M1_MAX, codes, fake_quant,
                              grid_boundary_distance, grid_levels, int_range, nearest_level,
                              nvfp4_global_scale, nvfp4_group_scale, sym_group_scale)


class _Grid:
    """Scale rule and rounding for one format: 'int' (symmetric INT-b) or 'fp4_e2m1' (NVFP4-style)."""

    def __init__(self, fmt, bits, W, clip_search=False):
        self.fmt, self.bits, self.clip_search = fmt, bits, clip_search
        self.alpha = 1.0
        self.levels = grid_levels(fmt, W.device)
        self.qmin, self.qmax = int_range(bits) if self.levels is None else (-6, 6)
        self.gs = nvfp4_global_scale(W) if self.levels is not None else None

    def scale(self, w_group):
        return sym_group_scale(w_group, self.bits) if self.levels is None else nvfp4_group_scale(w_group, self.gs)

    def tensor_scale(self, W):
        """One FP32 scale for the whole matrix, returned per row ([rows], all equal).
        clip_search: shrink it by the alpha in {0.01..1} with the lowest weight MSE (sets self.alpha)."""
        W = W.float()
        a = W.abs().amax()
        a = torch.where(a == 0, torch.ones_like(a), a)
        s = a / E2M1_MAX if self.levels is not None else 2.0 * a / (2 ** self.bits - 1)
        if self.clip_search:
            best, best_err = 1.0, None
            for alpha in torch.arange(1, 101, device=W.device).flip(0) / 100.0:
                err = (self.q(W, s * alpha) - W).pow_(2).sum()
                if best_err is None or err < best_err:
                    best, best_err = alpha.item(), err
            self.alpha = best
            s = s * best
        return s.expand(W.shape[0]).clone()

    def q(self, w, s):
        if self.levels is None:
            return torch.clamp(torch.round(w / s), self.qmin, self.qmax) * s
        return nearest_level(w / s, self.levels) * s


def calib_c4(tok, n, seqlen, seed):
    from huggingface_hub import hf_hub_download
    f = hf_hub_download("allenai/c4", "en/c4-validation.00000-of-00008.json.gz", repo_type="dataset")
    docs = [json.loads(l)["text"] for l in gzip.open(f, "rt")]
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        ids = tok(docs[rng.randrange(len(docs))], return_tensors="pt").input_ids
        if ids.shape[1] <= seqlen:
            continue
        s = rng.randrange(ids.shape[1] - seqlen)
        out.append(ids[:, s:s + seqlen])
    return torch.cat(out, 0)


@torch.no_grad()
def wikitext_ppl(model, tok, seqlen=2048, max_windows=None):
    from datasets import load_dataset
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ids = tok(text, return_tensors="pt").input_ids
    nw = ids.shape[1] // seqlen
    if max_windows:
        nw = min(nw, max_windows)
    dev = next(model.parameters()).device
    nll = 0.0
    for w in range(nw):
        x = ids[:, w * seqlen:(w + 1) * seqlen].to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x).logits.float()
        nll += nn.functional.cross_entropy(logits[0, :-1], x[0, 1:], reduction="sum").item()
    return math.exp(nll / (nw * (seqlen - 1)))


def gptq_quantize(W, H, bits, group, percdamp=0.01, blocksize=128, act_order=False, fmt="int", clip_search=False):
    """GPTQ on W [rows, cols] with Hessian H [cols, cols]. Returns (dequant Q, latent, scale).

    group = -1: one scale per output channel (row), from the original row (reference GPTQ).
    group = g: per-group scale from the group's current compensated weights at its first column
    (g must be a multiple of blocksize so groups start on block boundaries).
    act_order: quantize columns by decreasing Hessian diagonal; per-channel only, since a column
    permutation leaves per-row scales unchanged. Outputs are returned in the original column order.
    """
    W = W.clone().float()
    rows, cols = W.shape
    per_tensor = group == 0
    g = cols if group in (-1, None, 0) else group
    small = g < blocksize          # several groups per block: scale each at its first column
    assert cols % blocksize == 0 and (g == cols or (g % blocksize == 0 if not small else blocksize % g == 0)), \
        (cols, g, blocksize)
    assert not (act_order and g != cols), "act_order is implemented for per-channel scales only"
    grid = _Grid(fmt, bits, W, clip_search=clip_search)
    H = H.clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    perm = None
    if act_order:
        perm = torch.argsort(torch.diag(H), descending=True)
        W, H = W[:, perm], H[perm][:, perm]
    H.diagonal().add_(percdamp * torch.mean(torch.diag(H)))
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    Q = torch.zeros_like(W)
    latent = torch.zeros_like(W)
    scale = torch.zeros(rows, cols // g, device=W.device)
    s = None
    for i1 in range(0, cols, blocksize):
        i2 = i1 + blocksize
        if not small and i1 % g == 0:
            # per tensor: i1 = 0 only, W is still the original (act_order permutes columns; amax is invariant)
            s = grid.tensor_scale(W) if per_tensor else grid.scale(W[:, i1:i1 + g])
            scale[:, i1 // g] = s
        W1 = W[:, i1:i2].clone()
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(blocksize):
            if small and i % g == 0:
                s = grid.scale(W1[:, i:i + g])
                scale[:, (i1 + i) // g] = s
            w = W1[:, i]
            q = grid.q(w, s)
            latent[:, i1 + i] = w
            Q[:, i1 + i] = q
            err = (w - q) / Hinv1[i, i]
            W1[:, i:] -= err.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)
            Err1[:, i] = err
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    if perm is not None:
        inv = torch.argsort(perm)
        Q, latent = Q[:, inv], latent[:, inv]
    gptq_quantize.last_alpha = grid.alpha
    return Q, latent, scale


class _Hessian:
    def __init__(self, cols, dev):
        self.H = torch.zeros(cols, cols, device=dev)
        self.n = 0

    def add(self, module, inp, out):
        x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
        m = x.shape[0]
        self.H *= self.n / (self.n + m)
        self.n += m
        x = math.sqrt(2 / self.n) * x
        self.H += x.t() @ x


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--format", default="int", choices=["int", "fp4_e2m1"],
                    help="int: symmetric INT-b; fp4_e2m1: NVFP4-style FP4 (use --group_size 16)")
    ap.add_argument("--group_size", type=int, default=-1, help="-1 = one scale per output channel, 0 = one per tensor")
    ap.add_argument("--clip_search", action="store_true",
                    help="per-tensor only: scale = alpha * amax-scale, alpha in {0.01..1} minimising weight MSE")
    ap.add_argument("--blocksize", type=int, default=128, help="GPTQ lazy-batch block (columns)")
    ap.add_argument("--act_order", action="store_true", help="quantize columns by decreasing Hessian diagonal (per-channel only)")
    ap.add_argument("--nsamples", type=int, default=128)
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--percdamp", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ppl_windows", type=int, default=None, help="cap wikitext windows (None = full test set)")
    args = ap.parse_args()

    from huggingface_hub import snapshot_download
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    fp_path = args.model if os.path.isdir(args.model) else snapshot_download(args.model)
    tok = AutoTokenizer.from_pretrained(fp_path)
    model = AutoModelForCausalLM.from_pretrained(fp_path, torch_dtype=torch.bfloat16, device_map={"": "cuda"},
                                                 attn_implementation="sdpa")
    model.eval()
    model.config.use_cache = False
    levels = grid_levels(args.format, "cuda")
    qmin, qmax = int_range(args.bits) if levels is None else (-6, 6)
    names = [n for n, m in model.named_modules()
             if isinstance(m, nn.Linear) and n.split(".")[-1] in QUANTIZED_SUFFIXES]
    stats = {"fp_ppl": wikitext_ppl(model, tok, max_windows=args.ppl_windows)}
    print(f"FP ppl {stats['fp_ppl']:.3f}", flush=True)

    # RTN reference with the same grid (scales from the raw FP weights)
    fp_copy = {n: model.get_submodule(n).weight.data.cpu().clone() for n in names}
    geff = lambda n: model.get_submodule(n).in_features if args.group_size in (-1, 0) else args.group_size
    for n in names:
        w = model.get_submodule(n).weight.data.float()
        g = geff(n)
        grid = _Grid(args.format, args.bits, w, clip_search=args.clip_search)
        s = (grid.tensor_scale(w).unsqueeze(1) if args.group_size == 0 else
             torch.stack([grid.scale(w[:, j:j + g]) for j in range(0, w.shape[1], g)], 1))
        model.get_submodule(n).weight.data = fake_quant(w, s, g, qmin, qmax, levels).to(torch.bfloat16)
    stats["rtn_ppl"] = wikitext_ppl(model, tok, max_windows=args.ppl_windows)
    print(f"RTN ppl {stats['rtn_ppl']:.3f}", flush=True)
    for n in names:
        model.get_submodule(n).weight.data = fp_copy.pop(n).cuda()

    # capture the inputs of layer 0
    calib = calib_c4(tok, args.nsamples, args.seqlen, args.seed)
    layers = model.model.layers
    cache = {"x": [], "kw": None}

    class Catcher(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
            self.attention_type = getattr(m, "attention_type", None)

        def forward(self, x, *a, **kw):
            cache["x"].append(x)
            cache["kw"] = kw
            raise ValueError

    layers[0] = Catcher(layers[0])
    for i in range(calib.shape[0]):
        try:
            model(calib[i:i + 1].cuda())
        except ValueError:
            pass
    layers[0] = layers[0].m
    xs, kw = cache["x"], cache["kw"]

    latents, scales, alphas = {}, {}, []
    t0 = time.time()
    for li, layer in enumerate(layers):
        subs = {n: model.get_submodule(n) for n in names if n.startswith(f"model.layers.{li}.")}
        hs = {n: _Hessian(m.in_features, "cuda") for n, m in subs.items()}
        handles = [m.register_forward_hook(hs[n].add) for n, m in subs.items()]
        for x in xs:
            layer(x, **kw)
        for h in handles:
            h.remove()
        for n, m in subs.items():
            Q, lat, s = gptq_quantize(m.weight.data, hs[n].H, args.bits, args.group_size, args.percdamp,
                                      blocksize=args.blocksize, act_order=args.act_order, fmt=args.format,
                                      clip_search=args.clip_search)
            alphas.append(gptq_quantize.last_alpha)
            g = geff(n)
            assert torch.equal(codes(lat, s, g, qmin, qmax, levels) * s.repeat_interleave(g, 1), Q), n
            m.weight.data = Q.to(m.weight.dtype)
            latents[f"{n}.latent"], scales[f"{n}.scale"] = lat.cpu(), s.cpu()
            del hs[n].H
        outs = []
        for x in xs:
            o = layer(x, **kw)
            outs.append(o[0] if isinstance(o, tuple) else o)
        xs = outs
        print(f"layer {li:2d}/{len(layers)} done ({time.time() - t0:.0f}s)", flush=True)

    if args.clip_search:
        a = torch.tensor(alphas)
        stats.update(clip_alpha_mean=a.mean().item(), clip_alpha_min=a.min().item(), clip_alpha_max=a.max().item())
        print(f"clip alpha: mean {a.mean():.3f} min {a.min():.3f} max {a.max():.3f}", flush=True)
    stats["gptq_ppl"] = wikitext_ppl(model, tok, max_windows=args.ppl_windows)
    print(f"GPTQ ppl {stats['gptq_ppl']:.3f}", flush=True)

    # boundary geometry of the latent (eps = 1e-3), for TerMeZO's selection
    eps, n_tot, near50, near1 = 1e-3, 0, 0, 0
    for n in names:
        d = grid_boundary_distance(latents[f"{n}.latent"].cuda(), scales[f"{n}.scale"].cuda(), geff(n), qmin, qmax, levels)
        n_tot += d.numel()
        near50 += (d < 0.6745 * eps).sum().item()
        near1 += (d < 2.5758 * eps).sum().item()
    stats.update(frac_flip_p_ge_0p5=near50 / n_tot, frac_flip_p_ge_0p01=near1 / n_tot)
    print(f"latent geometry at eps=1e-3: p>=0.5 {stats['frac_flip_p_ge_0p5']:.3f}, p>=0.01 {stats['frac_flip_p_ge_0p01']:.3f}")

    os.makedirs(args.out, exist_ok=True)
    keys = sorted(latents)
    shard, size, si = {}, 0, 0
    for k in keys:
        sk = k[:-len(".latent")] + ".scale"
        shard[k], shard[sk] = latents[k].contiguous(), scales[sk].contiguous()
        size += latents[k].numel() * 4
        if size > 5e9 or k == keys[-1]:
            save_file(shard, os.path.join(args.out, f"{LATENT_FILE_PREFIX}-{si:05d}.safetensors"))
            shard, size, si = {}, 0, si + 1
    model.config.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    if model.generation_config is not None:
        model.generation_config.save_pretrained(args.out)
    qcfg = dict(method="gptq", format=args.format, bits=args.bits, group_size=args.group_size, sym=True, qmin=qmin, qmax=qmax,
                act_order=args.act_order, clip_search=args.clip_search, blocksize=args.blocksize, percdamp=args.percdamp, nsamples=args.nsamples, seqlen=args.seqlen,
                calib="c4-validation-00000", seed=args.seed, fp_model=args.model, fp_model_path=fp_path,
                quantized_modules=names, **stats)
    json.dump(qcfg, open(os.path.join(args.out, QUANT_CONFIG), "w"), indent=1)
    print(f"saved {len(names)} quantized modules to {args.out}")


if __name__ == "__main__":
    main()
