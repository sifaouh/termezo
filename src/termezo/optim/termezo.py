import numpy as np
import torch

from termezo.optim.lm_head_selection import setup_structured_selection
from termezo.optim.mezo import MeZO
from termezo.optim.perturbation import sample_scalar_z, sample_z
from termezo.quant.boundary import latent_boundary_dist, p_side_mask
from termezo.quant.grid_quant import is_grid_param, grid_boundary_distance_at
from termezo.quant.layers import ternary_param_names


def compute_pq_indices(named_params, ternary_param_names, ternary_k,
                       ternary_epsilon=None, weight_fraction=None):
    """Set param.mezo_P_idx / mezo_Q_idx for each ternary param (global top-k closest to boundary).

    Single-pass GPU streaming merge over a size-k buffer; once full, each layer
    is pre-filtered to dist <= current max before topk.

    ternary_k: absolute count to keep; if None, derived from weight_fraction (default 1%).
    Returns the fraction of ternary weights in P∪Q.
    """
    ternary_items = [(name, param)
                     for name, param in named_params.items()
                     if name in ternary_param_names]
    if not ternary_items:
        return 0.0

    if ternary_k is None:
        total_ternary = sum(param.numel() for _, param in ternary_items)
        if weight_fraction is not None:
            try:
                fraction = float(weight_fraction)
            except (TypeError, ValueError):
                fraction = None
            if fraction is not None and fraction > 0:
                k_global = max(1, int(total_ternary * fraction))
            else:
                k_global = 0
        else:
            k_global = max(1, int(total_ternary * 0.01)) if total_ternary else 0
    else:
        k_global = max(1, int(ternary_k))

    all_count = 0
    pq_count  = 0

    if k_global <= 0:
        for _, param in ternary_items:
            param.mezo_P_idx = torch.tensor([], dtype=torch.int32)
            param.mezo_Q_idx = torch.tensor([], dtype=torch.int32)
        return 0.0

    first_dev = ternary_items[0][1].data.device if ternary_items else torch.device('cpu')
    running_dists = torch.empty(0, dtype=torch.float32, device=first_dev)
    running_lids  = torch.empty(0, dtype=torch.int32,   device=first_dev)
    running_idx   = torch.empty(0, dtype=torch.int32,   device=first_dev)
    running_max   = float('inf')   # early-filter cutoff once buffer is full

    for layer_id, (name, param) in enumerate(ternary_items):
        dev  = param.data.device
        dist = latent_boundary_dist(param)
        layer_n = dist.numel()

        if running_dists.numel() >= k_global:
            # Keep only elements that beat the current worst
            cand_mask = dist <= running_max
            n_cand    = int(cand_mask.sum())
            if n_cand == 0:
                all_count += layer_n
                del dist, cand_mask
                continue
            cand_pos   = cand_mask.nonzero(as_tuple=True)[0].to(torch.int32)
            layer_dists = dist[cand_pos].to(torch.float32)
            del dist, cand_mask
        else:
            # Buffer not full: take this layer's k_global smallest
            layer_k    = min(k_global, layer_n)
            res        = torch.topk(dist.float(), layer_k, largest=False, sorted=False)
            layer_dists = res.values
            cand_pos    = res.indices.to(torch.int32)
            del dist, res

        n_new  = layer_dists.numel()
        lid_t  = torch.full((n_new,), layer_id, dtype=torch.int32, device=dev)

        # Multi-GPU: follow the layer's device
        if running_dists.device != dev:
            running_dists = running_dists.to(dev)
            running_lids  = running_lids.to(dev)
            running_idx   = running_idx.to(dev)

        combined_dists = torch.cat([running_dists, layer_dists])
        combined_lids  = torch.cat([running_lids,  lid_t])
        combined_idx   = torch.cat([running_idx,   cand_pos])
        del layer_dists, lid_t, cand_pos

        if combined_dists.numel() > k_global:
            keep          = torch.topk(combined_dists, k_global,
                                       largest=False, sorted=False).indices
            running_dists = combined_dists[keep]
            running_lids  = combined_lids[keep]
            running_idx   = combined_idx[keep]
            running_max   = float(running_dists.max())
            del keep
        else:
            running_dists = combined_dists
            running_lids  = combined_lids
            running_idx   = combined_idx

        del combined_dists, combined_lids, combined_idx
        all_count += layer_n   # denominator: ternary params only

    buf_lids = running_lids.cpu()
    buf_idx  = running_idx.cpu()
    del running_dists, running_lids, running_idx

    for layer_id, (name, param) in enumerate(ternary_items):
        mask    = buf_lids == layer_id
        idx_t   = buf_idx[mask].to(torch.int64)

        if idx_t.numel() == 0:
            param.mezo_P_idx = torch.tensor([], dtype=torch.int32)
            param.mezo_Q_idx = torch.tensor([], dtype=torch.int32)
            continue

        p_mask  = p_side_mask(param, idx_t)

        param.mezo_P_idx = idx_t[p_mask.cpu()].int()
        param.mezo_Q_idx = idx_t[~p_mask.cpu()].int()
        del idx_t, p_mask
        pq_count += param.mezo_P_idx.numel() + param.mezo_Q_idx.numel()

    return pq_count / all_count if all_count > 0 else 0.0


class TerMeZO(MeZO):
    """
    MeZO that updates only the P∪Q ternary latent weights closest to the
    quantization boundary (see compute_pq_indices).

    Boundaries sit at ±thr, thr = 0.5 * mean(|w|) (scale s = 1/mean(|w|) held fixed).
    Only one of {+ε, -ε} can flip a given P∪Q weight, but joint mode still probes
    symmetrically so perturbation matches FIM-MeZO; only the selection differs.

    `sequential_ternary_perturbation` selects the scheme:
      - joint (False, default): P∪Q perturbed with the other params, shared seed
        and self.epsilon — 2 forwards per draw.
      - sequential (True, legacy): P∪Q gets its own seed, ternary_epsilon and
        one-sided flip-gated pass — 3 forwards per draw. See _perturb_tf.
    """

    def __init__(self, model, tokenizer, config, rademacher=True):
        super().__init__(model, tokenizer, config, rademacher)
        self._ternary_param_names = ternary_param_names(model)
        self._ternary_update_freq    = getattr(config, 'ternary_update_freq', 1)
        self._freeze_ternary_weights = getattr(config, 'freeze_ternary_weights', False)  # QZO mode: only optimize γ + FP params
        # γ tuning only in QZO mode: γ = mean(|w|) is redundant when latents are tuned,
        # and multiplicative γ + additive P∪Q perturbation breaks two-sided restoration.
        if not self._freeze_ternary_weights and getattr(self.args, 'tune_gammas', False):
            print("[TerMeZO] tune_gammas disabled: ternary latent weights are being "
                  "tuned (freeze_ternary_weights=False), so γ is not perturbed separately.")
            self.args.tune_gammas = False
        # Joint (default) vs legacy sequential scheme; see class docstring.
        self._joint_perturbation     = not getattr(config, 'sequential_ternary_perturbation', False)
        self._step_count             = 0
        self._do_ternary_this_step   = False
        self._projected_grad_list_tf = [0.0] * self.args.num_perturb
        self._random_seed_list_tf    = [0]   * self.args.num_perturb
        self.frac_of_ternary_params  = 0.0
        # γ (scale): one scalar per ternary layer
        self._gamma_update_freq      = getattr(config, 'gamma_update_freq', 1)
        self._do_gamma_this_step     = False
        self._proj_grad_gamma        = [0.0] * self.args.num_perturb
        self._seed_gamma             = [0]   * self.args.num_perturb
        self._gamma_debug            = {}   # (before, after, grad, step) per layer
        # Larger ternary epsilon: with the standard one too few weights reach the boundary.
        self._ternary_epsilon_cfg    = self._ternary_epsilon = getattr(config, 'ternary_epsilon', self.epsilon)
        # Shrinking active set: S_t = {i in S_{t-1} : d_i(w_t) <= xi_0}, xi_0 fixed at init.
        self._shrink_active_set      = getattr(config, 'shrink_active_set', False)
        self._xi0                    = None
        self._n_ternary_total        = 0

        # weight_fraction always drives the ternary P∪Q mask. The lm_head Fisher
        # mask + embedding freeze + untie is GLUE-only; otherwise all FP params stay dense.
        fraction = getattr(config, 'weight_fraction', None)
        self._lm_head_active_count = 0
        # lm_head_structured: sparsify the head without last_layer_warmup's BP warmup;
        # falls back to last_layer_warmup so old configs are unchanged.
        lm_head_structured = getattr(config, 'lm_head_structured', None)
        if lm_head_structured is None:
            lm_head_structured = getattr(config, 'last_layer_warmup', False)

        if fraction is not None:
            task_batches = getattr(config, 'warmup_batches', None)
            if lm_head_structured and task_batches is not None:
                _, self._lm_head_active_count = setup_structured_selection(
                    model               = model,
                    mezo_named_params   = self.mezo_named_parameters_to_optim,
                    ternary_param_names = self._ternary_param_names,
                    task_batches        = task_batches,
                    lm_head_r           = fraction,
                    n_warmup_steps      = getattr(config, 'lm_head_warmup_steps', 100),
                    freeze_embeddings   = getattr(config, 'freeze_embeddings', True),
                    device              = self.device,
                )
                self._ensure_lm_head_optimized(model)
            elif lm_head_structured:
                print("[TerMeZO] warmup_batches not in config — "
                      "skipping lm_head Fisher calibration and embedding freeze")
            else:
                print("[TerMeZO] last_layer_warmup=False — no lm_head "
                      "warmup/mask/untie; all FP params trainable, masking "
                      "applied to ternary latent weights only (P∪Q).")

            n_ternary = sum(
                p.data.numel()
                for n, p in self.mezo_named_parameters_to_optim.items()
                if n in self._ternary_param_names
            )
            self._ternary_k = max(1, int(n_ternary * fraction))
        else:
            self._ternary_k = None
        # QZO: latents are never updated, so skip the P∪Q selection entirely.
        if self._freeze_ternary_weights:
            self._ternary_k = None

        self._save_thresholds()

    def _ensure_lm_head_optimized(self, model):
        """Ensure the untied lm_head is in the optimized set so its Fisher mask takes effect.

        If untied only in setup_structured_selection (not at load time), the tied head
        was deduplicated out of MeZO.__init__'s snapshot, so insert it. Matched by
        identity since torch.compile renames it (`_orig_mod.lm_head.weight`); a second
        key would perturb it twice.
        """
        lm_head = getattr(model, 'lm_head', None)
        if lm_head is None or not hasattr(lm_head, 'weight'):
            return
        w = lm_head.weight
        if any(p is w for p in self.mezo_named_parameters_to_optim.values()):
            return  # untied at load time; already optimized

        self.mezo_named_parameters_to_optim['lm_head.weight'] = w
        # Resize eps_scales: zip() would otherwise silently drop the new head.
        self.eps_scales = [1.0 for _ in self.mezo_named_parameters_to_optim]
        n_active = getattr(w, 'mezo_active_idx', w.data.view(-1)).numel()
        print(f"[TerMeZO] lm_head added to the optimized set — "
              f"{n_active:,} / {w.numel():,} coordinates trainable "
              f"({100.0 * n_active / w.numel():.2f}%)")

    def _save_thresholds(self):
        n_norm = n_norm_params = 0
        n_lm_sparse = n_lm_total = 0
        n_ter = 0
        n_other = 0
        for name, param in self.mezo_named_parameters_to_optim.items():
            numel = param.data.numel()
            if name in self._ternary_param_names:
                n_ter += numel
            elif name.startswith('lm_head'):
                n_lm_total += numel
                if hasattr(param, 'mezo_active_idx'):
                    n_lm_sparse += param.mezo_active_idx.numel()
                else:
                    n_lm_sparse += numel
            elif any(k in name for k in ('norm', 'ln_', 'layer_norm', 'layernorm')):
                n_norm += 1
                n_norm_params += numel
            else:
                n_other += numel

        print(f"[TerMeZO param breakdown]")
        print(f"  norm layers   : {n_norm} tensors, {n_norm_params:,} params — ALL included (no masking)")
        if n_lm_total:
            print(f"  lm_head       : {n_lm_sparse:,} / {n_lm_total:,} active "
                  f"({100.0*n_lm_sparse/n_lm_total:.2f}%)")
        if self._ternary_k is not None:
            print(f"  ternary latent: {n_ter:,} params — will select top-{self._ternary_k:,} by boundary closeness")
        else:
            print(f"  ternary latent: {n_ter:,} params — FROZEN (QZO mode, no P∪Q update)")
        if n_other:
            print(f"  other FP      : {n_other:,} params — dense")

        if self._ternary_k is None:
            self._move_indices_to_device()
            return
        print(f"[P∪Q] Computing global top-{self._ternary_k:,} boundary-closest ternary weights …")
        self.frac_of_ternary_params = compute_pq_indices(
            self.mezo_named_parameters_to_optim,
            self._ternary_param_names,
            self._ternary_k,
        )
        print(f"[P∪Q] Done — {self.frac_of_ternary_params*100:.3f}% of ternary params selected")
        self._n_ternary_total = n_ter
        if self._shrink_active_set:
            # xi_0 = the rho_0-quantile of boundary distances, i.e. the largest selected distance.
            self._xi0 = max((float(self._boundary_dist(param, param.mezo_P_idx, param.mezo_Q_idx).max())
                             for name, param in self.mezo_named_parameters_to_optim.items()
                             if name in self._ternary_param_names
                             and param.mezo_P_idx.numel() + param.mezo_Q_idx.numel() > 0),
                            default=0.0)
            print(f"[P∪Q] Shrinking active set enabled — xi_0 = {self._xi0:.6e}")
        all_pq_vals = []
        for name, param in self.mezo_named_parameters_to_optim.items():
            if name in self._ternary_param_names:
                dev  = param.data.device
                flat = param.data.view(-1)
                p_idx = param.mezo_P_idx.to(dev).long()
                q_idx = param.mezo_Q_idx.to(dev).long()
                pq_vals = torch.cat([flat[p_idx], flat[q_idx]]).cpu()
                del p_idx, q_idx
                if pq_vals.numel() > 0:
                    all_pq_vals.append(pq_vals)
                del pq_vals
        if all_pq_vals:
            all_pq = torch.cat(all_pq_vals)
            print(f"[P∪Q latent weights] count={all_pq.numel()}, "
                  f"abs min={all_pq.abs().min().item():.6e}, abs max={all_pq.abs().max().item():.6e}, "
                  f"abs mean={all_pq.abs().mean().item():.6e}, range={all_pq.max().item()-all_pq.min().item():.6e}")
            del all_pq
        del all_pq_vals
        self._move_indices_to_device()

    def _move_indices_to_device(self):
        """Cache P/Q/active indices on device as int64 once, avoiding per-step transfers/casts."""
        for name, param in self.mezo_named_parameters_to_optim.items():
            dev = param.data.device
            if name in self._ternary_param_names:
                if not hasattr(param, 'mezo_P_idx'):
                    continue  # no P∪Q selected (QZO)
                # P and Q are views into PQ (not copies): saves k*8 bytes
                # (634MB Falcon-E-1B / 1.2GB Falcon-E-3B at weight_fraction=0.05).
                n_p = param.mezo_P_idx.numel()
                param._mezo_PQ_idx_dev = torch.cat([param.mezo_P_idx.to(dev).long(),
                                                    param.mezo_Q_idx.to(dev).long()])
                param._mezo_P_idx_dev = param._mezo_PQ_idx_dev[:n_p]
                param._mezo_Q_idx_dev = param._mezo_PQ_idx_dev[n_p:]
            elif hasattr(param, 'mezo_active_idx'):
                param._mezo_active_idx_dev = param.mezo_active_idx.to(dev).long()

    @staticmethod
    def _boundary_dist(param, p_idx, q_idx):
        """Boundary distance at the given indices (same geometry as compute_pq_indices)."""
        flat = param.data.view(-1)
        idx  = torch.cat([p_idx.to(flat.device).long(), q_idx.to(flat.device).long()])
        if is_grid_param(param):
            return grid_boundary_distance_at(param, idx).float()
        thr  = 0.5 * flat.abs().mean().clamp_(min=1e-5)
        return (flat[idx].abs() - thr).abs_().float()

    def _shrink_pq(self):
        """Drop active latents that drifted beyond xi_0 of their boundary; the set only shrinks.

        Call only after an update, never between perturbations whose seeds are still to be
        replayed: z is drawn per active index, so a resize would misalign the replay.
        """
        n_active = 0
        for name, param in self.mezo_named_parameters_to_optim.items():
            if name not in self._ternary_param_names:
                continue
            pq = param._mezo_PQ_idx_dev
            if pq.numel() == 0:
                continue
            if is_grid_param(param):
                raise NotImplementedError("--shrink_active_set is ternary-only (absmean threshold); "
                                          "not implemented for GridQuantLinear")
            flat = param.data.view(-1)
            thr  = 0.5 * flat.abs().mean().clamp_(min=1e-5)
            abs_w = flat[pq].abs()
            keep  = pq[(abs_w - thr).abs_().float() <= self._xi0]
            # Re-split by the current threshold (P: inside the zero band, Q: outside).
            p_mask = flat[keep].abs() < thr
            param.mezo_P_idx = keep[p_mask].int().cpu()
            param.mezo_Q_idx = keep[~p_mask].int().cpu()
            n_active += keep.numel()
        self._move_indices_to_device()
        self.frac_of_ternary_params = n_active / self._n_ternary_total if self._n_ternary_total else 0.0
        if self.global_step % self.args.eval_interval == 0:
            print(f"[P∪Q shrink] step {self.global_step}: {n_active:,} active latents "
                  f"({self.frac_of_ternary_params*100:.3f}% of ternary params)")

    def _gen_z(self, param, generator=None):
        return sample_z(param.data.size(), generator, param.data.device, param.data.dtype, self.rademacher)

    def _gen_z_pq(self, param, generator=None):
        """z for P∪Q positions only (size |P|+|Q|)."""
        n = param.mezo_P_idx.numel() + param.mezo_Q_idx.numel()
        return sample_z((n,), generator, param.data.device, param.data.dtype, self.rademacher)

    def _gen_z_sparse(self, param, generator=None):
        """z for mezo_active_idx positions only."""
        n = param.mezo_active_idx.numel()
        return sample_z((n,), generator, param.data.device, param.data.dtype, self.rademacher)

    def _perturb_nontf(self, scaling_factor):
        """Two-sided perturbation of non-ternary params and γ; generator order mirrored in compute_grads."""
        first_param = next(iter(self.mezo_named_parameters_to_optim.values()))
        dev = first_param.data.device
        g_nontf = torch.Generator(device=dev)
        g_nontf.manual_seed(self.zo_random_seed)
        g_gamma = torch.Generator(device=dev)
        g_gamma.manual_seed(self.zo_random_seed + 1_000_000)
        for eps_scale, (name, param) in zip(self.eps_scales, self.mezo_named_parameters_to_optim.items()):
            if name not in self._ternary_param_names:
                if hasattr(param, 'mezo_active_idx'):
                    idx = param._mezo_active_idx_dev
                    z   = self._gen_z_sparse(param, generator=g_nontf)
                    param.data.view(-1).index_add_(
                        0, idx, z.to(param.data.dtype) * (scaling_factor * self.epsilon * eps_scale)
                    )
                else:
                    z = self._gen_z(param, generator=g_nontf)
                    param.data.add_(z, alpha=scaling_factor * self.epsilon * eps_scale)
            elif self.args.tune_gammas:
                z_gamma = sample_scalar_z(g_gamma, dev, self.rademacher)
                old_gamma = param.mezo_gamma_perturbed
                new_gamma = old_gamma + scaling_factor * self.epsilon * z_gamma
                param.data.mul_(new_gamma / old_gamma)
                param.mezo_gamma_perturbed = new_gamma

    def _perturb_tf(self, restore=False):
        """One-sided flip-gated perturbation of ternary P∪Q (legacy mode), one generator for all layers."""
        sign = -1 if restore else 1
        first_param = next(iter(self.mezo_named_parameters_to_optim.values()))
        g = torch.Generator(device=first_param.data.device)
        g.manual_seed(self._zo_random_seed_tf)
        for eps_scale, (name, param) in zip(self.eps_scales, self.mezo_named_parameters_to_optim.items()):
            if name not in self._ternary_param_names:
                continue
            P      = param._mezo_P_idx_dev
            Q      = param._mezo_Q_idx_dev
            z_pq   = self._gen_z_pq(param, generator=g)
            z_P, z_Q = z_pq[:P.numel()], z_pq[P.numel():]
            mask_P = z_P > 0
            mask_Q = z_Q < 0
            P_pos  = P[mask_P]
            Q_neg  = Q[mask_Q]
            factor = sign * self._ternary_epsilon * eps_scale
            flat   = param.data.view(-1)
            flat.index_add_(0, P_pos, z_P[mask_P].to(param.data.dtype) * factor)
            flat.index_add_(0, Q_neg, z_Q[mask_Q].to(param.data.dtype) * factor)

    def _perturb_all(self, scaling_factor):
        """Joint two-sided perturbation of non-ternary params, γ and ternary P∪Q (shared seed/epsilon)."""
        first_param = next(iter(self.mezo_named_parameters_to_optim.values()))
        dev = first_param.data.device
        g_nontf = torch.Generator(device=dev)
        g_nontf.manual_seed(self.zo_random_seed)
        g_gamma = torch.Generator(device=dev)
        g_gamma.manual_seed(self.zo_random_seed + 1_000_000)
        g_pq = torch.Generator(device=dev)
        g_pq.manual_seed(self.zo_random_seed + 2_000_000)
        for eps_scale, (name, param) in zip(self.eps_scales, self.mezo_named_parameters_to_optim.items()):
            if name not in self._ternary_param_names:
                if hasattr(param, 'mezo_active_idx'):
                    idx = param._mezo_active_idx_dev
                    z   = self._gen_z_sparse(param, generator=g_nontf)
                    param.data.view(-1).index_add_(
                        0, idx, z.to(param.data.dtype) * (scaling_factor * self.epsilon * eps_scale)
                    )
                else:
                    z = self._gen_z(param, generator=g_nontf)
                    param.data.add_(z, alpha=scaling_factor * self.epsilon * eps_scale)
                continue
            if self.args.tune_gammas:
                z_gamma = sample_scalar_z(g_gamma, dev, self.rademacher)
                old_gamma = param.mezo_gamma_perturbed
                new_gamma = old_gamma + scaling_factor * self.epsilon * z_gamma
                param.data.mul_(new_gamma / old_gamma)
                param.mezo_gamma_perturbed = new_gamma
            if self._do_ternary_this_step:
                # Ungated symmetric ±ε over P∪Q (matches FIM-MeZO; see class docstring).
                pq     = param._mezo_PQ_idx_dev
                z_pq   = self._gen_z_pq(param, generator=g_pq)
                factor = scaling_factor * self.epsilon * eps_scale
                param.data.view(-1).index_add_(0, pq, z_pq.to(param.data.dtype) * factor)

    def _save_gamma_cache(self):
        """Cache γ = mean(|w|) per ternary param, once per step before perturbing."""
        for name, param in self.mezo_named_parameters_to_optim.items():
            if name in self._ternary_param_names:
                param.mezo_gamma = param.data.abs().mean().clamp_(min=1e-5).item()
                param.mezo_gamma_perturbed = param.mezo_gamma

    def compute_grads(self):
        base_lr = self._get_learning_rate()
        N       = self.args.num_perturb

        lr = base_lr

        if self.global_step % self.args.eval_interval == 0:
            print(f"Step {self.global_step}: applying MeZO update with lr={lr:.3e}, projected_grad mean={torch.tensor(self.projected_grad_list).mean():.6e}")

        # Perturbations outer, params inner, to match the perturb generator order.
        first_param = next(iter(self.mezo_named_parameters_to_optim.values()))
        dev = first_param.data.device

        nontf_accums = {}
        gamma_accums = {}
        for name, param in self.mezo_named_parameters_to_optim.items():
            if name not in self._ternary_param_names:
                if hasattr(param, 'mezo_active_idx'):
                    idx = param._mezo_active_idx_dev
                    nontf_accums[name] = (idx, torch.zeros(idx.numel(), dtype=torch.float32, device=param.data.device))
                else:
                    nontf_accums[name] = (None, torch.zeros(param.data.shape, dtype=torch.float32, device=param.data.device))
            elif self.args.tune_gammas:
                gamma_accums[name] = 0.0

        for n in range(N):
            g_nontf = torch.Generator(device=dev)
            g_nontf.manual_seed(self.random_seed_list[n])
            g_gamma = torch.Generator(device=dev)
            g_gamma.manual_seed(self.random_seed_list[n] + 1_000_000)
            for eps_scale, (name, param) in zip(self.eps_scales, self.mezo_named_parameters_to_optim.items()):
                if name not in self._ternary_param_names:
                    idx, accum = nontf_accums[name]
                    if idx is not None:
                        z = self._gen_z_sparse(param, generator=g_nontf)
                    else:
                        z = self._gen_z(param, generator=g_nontf)
                    accum.add_(z.to(torch.float32), alpha=self.projected_grad_list[n] / N)
                elif self.args.tune_gammas:
                    z_gamma = sample_scalar_z(g_gamma, dev, self.rademacher)
                    gamma_accums[name] += z_gamma * self.projected_grad_list[n] / N

        for eps_scale, (name, param) in zip(self.eps_scales, self.mezo_named_parameters_to_optim.items()):
            if name not in self._ternary_param_names:
                idx, accum = nontf_accums[name]
                if idx is not None:
                    param.data.view(-1).index_add_(0, idx, (accum * (-lr / eps_scale)).to(param.data.dtype))
                else:
                    param.data.add_(accum.to(param.data.dtype), alpha=-lr / eps_scale)
            elif self.args.tune_gammas:
                gamma_grad   = gamma_accums[name]
                gamma_before = param.mezo_gamma
                new_gamma = max(param.mezo_gamma - lr * gamma_grad, 1e-6)
                param.data.mul_(new_gamma / param.mezo_gamma)
                param.mezo_gamma = new_gamma
                self._gamma_debug[name] = (gamma_before, param.mezo_gamma, gamma_grad,
                                           new_gamma - gamma_before)

        # Ternary P∪Q update. Joint mode reuses the shared seed at +2_000_000
        # (g_pq in _perturb_all); legacy mode has its own seed stream.
        if self._do_ternary_this_step:
            lr_tf = base_lr
            seed_list, proj_grads = self._random_seed_list_tf, self._projected_grad_list_tf
            seed_offset = 2_000_000 if self._joint_perturbation else 0
            if self.global_step % self.args.eval_interval == 0:
                print(f"Step {self.global_step}: applying MeZO ternary update with lr_tf={lr_tf:.3e}, projected_grad mean={torch.tensor(proj_grads).mean():.6e}")

            tf_accums = {}
            for eps_scale, (name, param) in zip(self.eps_scales, self.mezo_named_parameters_to_optim.items()):
                if name not in self._ternary_param_names:
                    continue
                n_pq = param._mezo_PQ_idx_dev.numel()
                tf_accums[name] = torch.zeros(n_pq, dtype=torch.float32, device=param.data.device)

            for n in range(N):
                g = torch.Generator(device=dev)
                g.manual_seed(seed_list[n] + seed_offset)
                for eps_scale, (name, param) in zip(self.eps_scales, self.mezo_named_parameters_to_optim.items()):
                    if name not in self._ternary_param_names:
                        continue
                    z_pq  = self._gen_z_pq(param, generator=g)
                    scale = -lr_tf * proj_grads[n] / (N * eps_scale)
                    tf_accums[name].add_(z_pq.to(torch.float32), alpha=scale)

            for name, param in self.mezo_named_parameters_to_optim.items():
                if name not in self._ternary_param_names:
                    continue
                pq = param._mezo_PQ_idx_dev
                param.data.view(-1).index_add_(0, pq, tf_accums[name].to(param.data.dtype))

            if self._shrink_active_set:
                self._shrink_pq()

    def zo_step(self, inputs):
        self._do_ternary_this_step = (
            not self._freeze_ternary_weights
            and self._step_count % self._ternary_update_freq == 0
        )

        if self.args.bp_for_last_layer:
            self._last_layer_bp_step(inputs)

        if self.args.tune_gammas:
            self._save_gamma_cache()

        if self._joint_perturbation:
            # Joint: all params share one seed/epsilon — 2 forwards per draw.
            for n in range(self.args.num_perturb):
                self.zo_random_seed      = np.random.randint(1000000000)
                self.random_seed_list[n] = self.zo_random_seed
                self._perturb_all(scaling_factor=1)
                loss_plus, _ = self.zo_forward(inputs)
                self._perturb_all(scaling_factor=-2)          # w+eps -> w-eps
                loss_minus, _ = self.zo_forward(inputs)
                self.projected_grad_list[n] = (loss_plus - loss_minus).item() / (2 * self.epsilon)
                self.projected_grad = self.projected_grad_list[n]
                self._perturb_all(scaling_factor=1)           # w-eps -> w  (restore)
                # Mirror legacy _tf lists (zero-padded when skipped) for the trainer's grad accumulation.
                if self._do_ternary_this_step:
                    self._random_seed_list_tf[n]    = self.zo_random_seed
                    self._projected_grad_list_tf[n] = self.projected_grad_list[n]
                else:
                    self._random_seed_list_tf[n]    = 0
                    self._projected_grad_list_tf[n] = 0.0

            loss, logits = self.zo_forward(inputs)
        else:
            # Legacy: two-sided non-ternary + γ, then one-sided ternary pass with its own seed/epsilon.
            for n in range(self.args.num_perturb):
                self.zo_random_seed      = np.random.randint(1000000000)
                self.random_seed_list[n] = self.zo_random_seed
                self._perturb_nontf(scaling_factor=1)
                loss_plus, _ = self.zo_forward(inputs)
                self._perturb_nontf(scaling_factor=-2)           # w+eps -> w-eps
                loss_minus, _ = self.zo_forward(inputs)
                self.projected_grad_list[n] = (loss_plus - loss_minus).item() / (2 * self.epsilon)
                self.projected_grad = self.projected_grad_list[n]
                self._perturb_nontf(scaling_factor=1)            # w-eps -> w  (restore)

            # Unperturbed forward: ternary baseline and return value
            loss, logits = self.zo_forward(inputs)

            if self._do_ternary_this_step:
                for n in range(self.args.num_perturb):
                    self._zo_random_seed_tf      = np.random.randint(1000000000)
                    self._random_seed_list_tf[n] = self._zo_random_seed_tf
                    self._perturb_tf(restore=False)
                    loss_plus, _ = self.zo_forward(inputs)
                    self._projected_grad_list_tf[n] = (loss_plus - loss).item() / (2 * self._ternary_epsilon)
                    self._perturb_tf(restore=True)

        self._step_count += 1
        return loss, logits
