from termezo.quant.grid_quant import is_grid_param, grid_boundary_distance, grid_below_boundary_at


def latent_boundary_dist(param):
    """Flat distance of every latent of `param` to its nearest quantization boundary.

    Ternary absmean (BitNet/Falcon-E): boundaries at |w| = thr = 0.5 * mean|w|.
    Fixed grid (GridQuantLinear): boundaries at (k + 1/2) * s per group, see quant/grid_quant.py.
    """
    if is_grid_param(param):
        return grid_boundary_distance(param.data, param.grid_scale, param.grid_group,
                                      param.grid_qmin, param.grid_qmax, getattr(param, "grid_levels", None))
    thr = 0.5 * param.data.abs().mean().clamp_(min=1e-5)
    return (param.data.view(-1).abs() - thr).abs_()


def p_side_mask(param, idx):
    """P/Q split of selected flat indices: True = P.

    Ternary: inside the zero band (|w| < thr). Grid: below the nearest boundary (an increase
    flips it). Only the legacy flip-gated mode and logging distinguish P from Q.
    """
    flat = param.data.view(-1)
    idx = idx.to(flat.device)
    if is_grid_param(param):
        return grid_below_boundary_at(param, idx)
    thr = 0.5 * flat.abs().mean().clamp_(min=1e-5)
    return flat[idx].abs() < thr
