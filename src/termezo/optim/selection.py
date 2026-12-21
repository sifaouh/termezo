"""Shared helpers for the ternary mask-selection rules.

Sparse-ZO arms use a fixed global top-k of ternary latents, differing only in score:

    TerMeZO         -boundary distance   optim/termezo.py (compute_pq_indices)
    FIMMeZO         Fisher information   optim/fisher_mezo.py
    SMeZO           +/- |w|              optim/sparse_mezo.py
    SMeZO random    none (uniform)       optim/sparse_mezo.py (random_stratified_indices)

Provides a memory-bounded exact global top-k, a uniform random mask, and a mask
reachability report.
"""

import math

import torch

from termezo.quant.grid_quant import is_grid_param, grid_boundary_distance_at


def global_topk_indices(named_params, param_names, k_global, score_fn, largest):
    """Global top-`k_global` coordinates by `score_fn` over `param_names`.

    Streaming merge over layers with a running k-best GPU buffer, pre-filtering
    each layer against the current cutoff. Peak memory is k plus one layer
    (concatenating all scores would be ~11.7GB fp32 on Falcon-E-3B).

    score_fn : (param) -> 1D float tensor on the param's device.
    largest  : True selects the highest scores, False the lowest.
    Returns {name: flat int64 CPU indices}.
    """
    items = [(n, p) for n, p in named_params.items() if n in param_names]
    if not items:
        return {}

    total = sum(p.data.numel() for _, p in items)
    if k_global <= 0:
        return {n: torch.empty(0, dtype=torch.int64) for n, _ in items}
    k_global = min(int(k_global), total)

    first_dev = items[0][1].data.device
    run_scores = torch.empty(0, dtype=torch.float32, device=first_dev)
    run_lids = torch.empty(0, dtype=torch.int32, device=first_dev)
    run_idx = torch.empty(0, dtype=torch.int32, device=first_dev)
    # Worst surviving score once the buffer is full; +-inf until then.
    cutoff = -math.inf if largest else math.inf

    for layer_id, (name, param) in enumerate(items):
        dev = param.data.device
        score = score_fn(param).to(torch.float32).view(-1)
        layer_n = score.numel()

        if run_scores.numel() >= k_global:
            cand_mask = score >= cutoff if largest else score <= cutoff
            n_cand = int(cand_mask.sum())
            if n_cand == 0:
                del score, cand_mask
                continue
            cand_pos = cand_mask.nonzero(as_tuple=True)[0].to(torch.int32)
            layer_scores = score[cand_pos.long()]
            del score, cand_mask
        else:
            layer_k = min(k_global, layer_n)
            res = torch.topk(score, layer_k, largest=largest, sorted=False)
            layer_scores = res.values
            cand_pos = res.indices.to(torch.int32)
            del score, res

        lid = torch.full((layer_scores.numel(),), layer_id, dtype=torch.int32, device=dev)

        if run_scores.device != dev:   # multi-GPU model sharding
            run_scores = run_scores.to(dev)
            run_lids = run_lids.to(dev)
            run_idx = run_idx.to(dev)

        cat_scores = torch.cat([run_scores, layer_scores])
        cat_lids = torch.cat([run_lids, lid])
        cat_idx = torch.cat([run_idx, cand_pos])
        del layer_scores, lid, cand_pos

        if cat_scores.numel() > k_global:
            keep = torch.topk(cat_scores, k_global, largest=largest, sorted=False).indices
            run_scores = cat_scores[keep]
            run_lids = cat_lids[keep]
            run_idx = cat_idx[keep]
            cutoff = float(run_scores.min() if largest else run_scores.max())
            del keep
        else:
            run_scores, run_lids, run_idx = cat_scores, cat_lids, cat_idx

        del cat_scores, cat_lids, cat_idx

    buf_lids = run_lids.cpu()
    buf_idx = run_idx.cpu()
    del run_scores, run_lids, run_idx

    out = {}
    for layer_id, (name, param) in enumerate(items):
        sel = buf_idx[buf_lids == layer_id].to(torch.int64)
        out[name] = sel
    return out


def random_stratified_indices(named_params, param_names, k_global, seed):
    """Uniformly random coordinates of `param_names`, `k_global` in total, ignoring values.

    Each layer gets the same density: k_l = n_l * k / total, largest-remainder
    rounded so sum_l k_l == k exactly; within a layer, randperm(n_l)[:k_l].
    Not one global k-subset: numpy's multivariate hypergeometric caps at 1e9
    coordinates (Falcon-E-3B has ~2.9e9), and a top-k of random fp32 scores ties
    at the cutoff at this scale. The two differ only by the ~sqrt(k_l) spread of
    the per-layer counts.

    Returns {name: sorted flat int64 CPU indices}.
    """
    items = [(n, p) for n, p in named_params.items() if n in param_names]
    if not items:
        return {}

    sizes = [p.data.numel() for _, p in items]
    total = sum(sizes)
    k_global = min(max(int(k_global), 0), total)

    # Exact integer arithmetic.
    counts = [n * k_global // total for n in sizes]
    remainders = [n * k_global % total for n in sizes]
    short = k_global - sum(counts)
    for i in sorted(range(len(items)), key=lambda i: -remainders[i])[:short]:
        counts[i] += 1

    gens = {}
    out = {}
    for (name, param), k in zip(items, counts):
        if k == 0:
            out[name] = torch.empty(0, dtype=torch.int64)
            continue
        dev = param.data.device
        if dev not in gens:   # one generator per device (multi-GPU sharding)
            gens[dev] = torch.Generator(device=dev)
            gens[dev].manual_seed(int(seed))
        perm = torch.randperm(param.data.numel(), generator=gens[dev], device=dev)
        out[name] = perm[:k].sort().values.cpu()
        del perm
    return out


def selected_indices(param):
    """Flat int64 mask indices (`mezo_active_idx` or P∪Q split); None if dense."""
    idx = getattr(param, 'mezo_active_idx', None)
    if idx is not None:
        return idx.to(torch.int64)
    p_idx = getattr(param, 'mezo_P_idx', None)
    q_idx = getattr(param, 'mezo_Q_idx', None)
    if p_idx is not None and q_idx is not None:
        return torch.cat([p_idx.to(torch.int64), q_idx.to(torch.int64)])
    return None


def boundary_distance(param, idx):
    """d = ||w| - thr| at `idx`, thr = 0.5*mean|w| (forward quantizer's threshold).

    GridQuantLinear latents use the fixed group grid instead (quant/grid_quant.py)."""
    if is_grid_param(param):
        return grid_boundary_distance_at(param, idx.to(param.data.device))
    thr = 0.5 * param.data.abs().mean().clamp(min=1e-5)
    return (param.data.view(-1)[idx.to(param.data.device)].abs() - thr).abs()


def report_reachability(named_params, ternary_param_names, epsilon, rademacher, tag):
    """Print and return the mask's expected flip count, sum_i P(flip_i).

    Loss depends only on weight_quant(w), so non-crossing perturbations have zero
    effect. Gaussian: P = erfc(d/(eps*sqrt(2))); Rademacher: hard gate d < eps.
    """
    tot_k = 0
    exp_flips = 0.0
    d_sum = 0.0
    for name, param in named_params.items():
        if name not in ternary_param_names:
            continue
        idx = selected_indices(param)
        if idx is None or idx.numel() == 0:
            continue
        d = boundary_distance(param, idx)
        p = (d < epsilon).float() if rademacher else torch.erfc(d / (epsilon * math.sqrt(2.0)))
        tot_k += idx.numel()
        exp_flips += float(p.sum())
        d_sum += float(d.sum())
        del d, p
    if tot_k:
        print(f"[{tag}] mask k={tot_k:,}  mean boundary dist={d_sum / tot_k:.3e}  "
              f"expected flips={exp_flips / 1e6:.3f}M  "
              f"({100.0 * exp_flips / tot_k:.2f}% of mask, "
              f"{'Rademacher hard gate' if rademacher else 'Gaussian'}, eps={epsilon:.1e})")
    return exp_flips
