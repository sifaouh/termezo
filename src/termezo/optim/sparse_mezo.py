"""S-MeZO — Sparse MeZO with a weight-MAGNITUDE mask.

Selection-rule baseline vs terMeZO (boundary distance) and FIM-MeZO (Fisher).
Keeps a global top-k of ternary latents by |w|; `smezo_selection` picks the end:

    min  (default)  smallest |w|  — the published Sparse-MeZO criterion
    max             largest  |w|  — the opposite end, as an ablation
    random          uniform random, same density per layer, drawn from `seed`;
                    ignores the latents entirely (selection-rule control)

Otherwise identical to the other arms (budget, dense FP params, symmetric MeZO,
FIMMeZO's perturb/update via `param.mezo_active_idx`).

Under ternary quantization only perturbations crossing thr = 0.5*mean|w| change
the loss, and both magnitude ends are far from it:

    min-|w| : |w| ~ 0,      so d = ||w| - thr| ~ thr        (deep in the zero bin)
    max-|w| : |w| >> thr,   so d = |w| - thr is largest     (deep in the +/-1 bins)

so both are expected to be reachability-blind (see the startup reachability
report). |w| is the latent magnitude, not the deployed ternary value. A random
latent is typically O(thr) from the boundary, so `random` sits in between.
"""

import torch

from termezo.optim.fisher_mezo import FIMMeZO
from termezo.optim.mezo import MeZO
from termezo.optim.selection import global_topk_indices, random_stratified_indices, report_reachability
from termezo.quant.layers import ternary_param_names


class SMeZO(FIMMeZO):
    """MeZO on ternary latents with smallest (or largest) |w|. See module docstring.

    Calls MeZO.__init__ directly to skip FIMMeZO's Fisher pass; perturb/update
    methods are inherited from FIMMeZO.
    """

    TAG = "S-MeZO"

    def __init__(self, model, tokenizer, config, rademacher=True):
        MeZO.__init__(self, model, tokenizer, config, rademacher)

        self._ternary_param_names = ternary_param_names(model)

        selection = str(getattr(config, 'smezo_selection', 'min')).lower()
        if selection not in ('min', 'max', 'random'):
            raise ValueError(
                f"smezo_selection must be 'min', 'max' or 'random' (got {selection!r})")
        self._smezo_selection = selection
        largest = (selection == 'max')
        rule = {'min': 'min-|w| (smallest magnitude)', 'max': 'max-|w| (largest magnitude)',
                'random': f"uniform random per layer, seed={config.seed}"}[selection]

        fraction = getattr(config, 'weight_fraction', None)
        if fraction is None:
            fraction = 0.001
        fraction = float(fraction)

        # Opt-in head masking as in FIM-MeZO (off by default).
        self._structured_lm_head(model, config, fraction)

        ternary_params = {n: p for n, p in self.mezo_named_parameters_to_optim.items()
                          if n in self._ternary_param_names}
        n_ternary = sum(p.data.numel() for p in ternary_params.values())
        k_global = max(1, int(n_ternary * fraction))

        print(f"[{self.TAG}] ternary weights={n_ternary:,}  target k={k_global:,} "
              f"({100.0 * k_global / max(1, n_ternary):.3f}%)  "
              f"selection={rule}")

        if selection == 'random':
            idx_by_name = random_stratified_indices(
                named_params = self.mezo_named_parameters_to_optim,
                param_names  = self._ternary_param_names,
                k_global     = k_global,
                seed         = config.seed,
            )
        else:
            idx_by_name = global_topk_indices(
                named_params = self.mezo_named_parameters_to_optim,
                param_names  = self._ternary_param_names,
                k_global     = k_global,
                score_fn     = lambda p: p.data.abs().view(-1),
                largest      = largest,
            )

        sel = 0
        for name, idx in idx_by_name.items():
            param = self.mezo_named_parameters_to_optim[name]
            param.mezo_active_idx = idx.to(torch.int32)
            sel += idx.numel()
        del idx_by_name

        self.frac_of_ternary_params = sel / n_ternary if n_ternary else 0.0
        print(f"[{self.TAG}] selected {self.frac_of_ternary_params * 100:.3f}% of ternary "
              f"weights by {rule}")

        self._log_magnitude_stats()
        report_reachability(self.mezo_named_parameters_to_optim, self._ternary_param_names,
                            self.epsilon, self.rademacher, self.TAG)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self._move_active_idx_to_device()

    def _log_magnitude_stats(self):
        """Log the mask's |w| range against the quantization threshold."""
        lo, hi, n = float('inf'), 0.0, 0
        thr_sum = 0.0
        n_layers = 0
        for name, param in self.mezo_named_parameters_to_optim.items():
            if name not in self._ternary_param_names:
                continue
            idx = getattr(param, 'mezo_active_idx', None)
            if idx is None or idx.numel() == 0:
                continue
            vals = param.data.view(-1)[idx.to(param.data.device).long()].abs()
            lo = min(lo, float(vals.min()))
            hi = max(hi, float(vals.max()))
            n += vals.numel()
            thr_sum += float(0.5 * param.data.abs().mean().clamp(min=1e-5))
            n_layers += 1
            del vals
        if n:
            print(f"[{self.TAG}] mask |w|: min={lo:.6e} max={hi:.6e}  "
                  f"mean per-layer thr={thr_sum / max(1, n_layers):.6e}")
