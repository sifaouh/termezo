"""
QuZO — latent-free zeroth-order fine-tuning of 1.58-bit (ternary) weights.

Reimplementation of QuZO (arXiv:2502.12346) for the ternary regime: probe and
update act directly on the quantized weights, with no full-precision latent;
stochastic rounding (SR) carries the sub-quantum part of each update.

    probe :  a_pm = SR(a +- eps*z/tau)      (same uniform draw for both signs)
    update:  a    = SR(a - lr*z*ghat/tau)

A ZO step s is far below the grid spacing tau = mean|w|, so deterministic
rounding would never move; SR moves by tau w.p. s/tau (unbiased). The cost is
variance: SNR after T steps = sqrt(T*lr*ghat/tau), ~1.4x worse than INT4 on
Falcon-E-3B. Compare against MeZOFull/TerMeZO at matched steps and sweep lr
(the SR optimum scales with lr/tau).

Memory: NOT a memory win. Canonical state is self._a (int8) plus the bf16
buffer AutoBitLinear needs (~3 bytes/weight vs MeZO's 2). Report as an accuracy
result only.

Buffer holds (tau/p)*a (p = nonzero fraction), a fixed point of the layer's own
quantizer (mean|w| = tau, round_clip(w/tau) = a). Writing tau*a instead would
shrink weights by p every forward. tau is frozen at init (tuning tau is QZO,
--training_mode QZO).

Full-precision params (norms, embeddings/lm_head) get ordinary MeZO.

Dense only: under SR the decision boundary is randomized per draw, so
boundary-distance selection carries no information. Use TerMeZO/FIMMeZO for
selection arms.
"""

import numpy as np
import torch

from termezo.optim.mezo import MeZO
from termezo.optim.perturbation import sample_z
from termezo.quant.layers import ternary_param_names


# Seed offsets: separate RNG streams (SR draws, update, FP z) from one step seed.
_SR_SEED_OFFSET = 777_000_000
_UPD_SEED_OFFSET = 555_000_000
_FP_SEED_OFFSET = 333_000_000


def _stoch_round(v, gen):
    """Unbiased stochastic rounding: floor(v) + Bernoulli(frac(v)). Exact on integers."""
    fl = v.floor()
    r = torch.rand(v.shape, generator=gen, device=v.device, dtype=torch.float32)
    return fl + ((v - fl) > r).to(v.dtype)


def _read_state(param):
    """Recover (tau, a) from a weight buffer. Inverse of _write_state; on raw
    latents it gives the deterministic ternary assignment (used to seed state)."""
    w = param.data.float()
    tau = w.abs().mean().clamp(min=1e-5)
    a = (w / tau).round().clamp_(-1.0, 1.0)
    return tau, a


def _write_state(param, tau, a):
    """Write (tau, a) as (tau/p)*a, the fixed point of the layer's quantizer.
    p is recomputed each write; a stale p would rescale the layer."""
    p = (a != 0).to(torch.float32).mean().clamp(min=1e-6)
    param.data.copy_((a * (tau / p)).to(param.data.dtype))


class QuZO(MeZO):
    """Latent-free ternary ZO with stochastic rounding. See module docstring."""

    def __init__(self, model, tokenizer, config, rademacher=True):
        super().__init__(model, tokenizer, config, rademacher)

        self._ternary_param_names = ternary_param_names(model)

        # tau frozen from pretrained latents. self._a holds the canonical
        # assignment separately because probes overwrite weight.data; reading it
        # back would centre later probes on SR'd states (a random walk).
        self._tau = {}
        self._a = {}
        n_ter = 0
        for name, param in self.mezo_named_parameters_to_optim.items():
            if name not in self._ternary_param_names:
                continue
            tau, a = _read_state(param)
            self._tau[name] = tau
            self._a[name] = a.to(torch.int8)
            # Collapse onto the grid now so the run is latent-free from step 0.
            _write_state(param, tau, a)
            n_ter += param.data.numel()

        # Separate ternary probe size: under SR what matters is eps/tau (probe
        # noise/signal = sqrt(tau/(2*eps*|z|))). MeZO's eps=1e-3 gives ~7x noise
        # and inflated grads that make FP params diverge, so eps_ter must scale
        # with the quantum. FP params keep base epsilon (matched baseline).
        self._eps_ter = float(getattr(config, 'quzo_ternary_epsilon', None) or self.epsilon)
        self._s_ter = self._eps_ter / self.epsilon

        n_fp = sum(p.data.numel() for n, p in self.mezo_named_parameters_to_optim.items()
                   if n not in self._ternary_param_names)
        print(f"[QuZO] ternary (SR, latent-free): {n_ter:,} weights in "
              f"{len(self._tau)} layers — latents discarded, tau frozen")
        print(f"[QuZO] full-precision (ordinary MeZO): {n_fp:,} params")

        if self._tau:
            taus = torch.stack([t.reshape(()) for t in self._tau.values()])
            tbar = float(taus.mean())
            lr0 = self._get_learning_rate()
            # delta = per-step flip prob; SNR = sqrt(T*delta). |ghat| unknown, so print coefficient.
            print(f"[QuZO] mean tau={tbar:.4e}  eps_fp={self.epsilon:.1e}  "
                  f"eps_ter={self._eps_ter:.1e} (s_ter={self._s_ter:g})  "
                  f"eps_ter/tau={self._eps_ter / tbar:.4f}")
            print(f"[QuZO] probe flip prob = 2*eps_ter*E|z|/tau = "
                  f"{2 * self._eps_ter * 0.7979 / tbar:.4f}   "
                  f"probe noise/signal = sqrt(tau/(2*eps_ter*E|z|)) = "
                  f"{(tbar / (2 * self._eps_ter * 0.7979)) ** 0.5:.2f}")
            print(f"[QuZO] update flip prob delta = lr*|z*ghat|/(tau*s_ter) "
                  f"~= {lr0 * 0.7979 / (tbar * self._s_ter):.3e} * |ghat|  "
                  f"(SNR after T steps = sqrt(T*delta); measured flips run ~2/3 "
                  f"of this, saturated a=+-1 can only move inward)")

    def _gen_z(self, param, gen):
        return sample_z(param.data.size(), gen, param.data.device, torch.float32, self.rademacher).to(torch.float32)

    def _probe(self, seed, sign):
        """Write the SR'd probe state for `sign` in {+1, -1, 0} (0 = restore canonical).

        Ternary params are written absolutely, not incrementally. Generators are
        re-seeded each call so +1/-1 share z and uniform draws (CRN). Since a is
        on-grid, CRN barely reduces variance here; it just makes +/- flips disjoint.
        """
        if sign == 0:
            # Exact restore; no RNG pass needed.
            for name, param in self.mezo_named_parameters_to_optim.items():
                if name in self._ternary_param_names:
                    _write_state(param, self._tau[name], self._a[name].float())
            return

        dev = next(iter(self.mezo_named_parameters_to_optim.values())).data.device
        g_z = torch.Generator(device=dev); g_z.manual_seed(seed)
        g_r = torch.Generator(device=dev); g_r.manual_seed(seed + _SR_SEED_OFFSET)

        for name, param in self.mezo_named_parameters_to_optim.items():
            if name not in self._ternary_param_names:
                continue
            tau = self._tau[name]
            z = self._gen_z(param, g_z)
            # Centre on canonical a, not on weight.data.
            a = self._a[name].float()
            v = a + (sign * self._eps_ter / tau) * z
            # Clamp is biased at saturation, matching the real quantizer.
            a_probe = _stoch_round(v, g_r).clamp_(-1.0, 1.0)
            _write_state(param, tau, a_probe)

    def _perturb_fp(self, seed, scaling_factor):
        """Ordinary MeZO in-place perturbation, full-precision params only."""
        dev = next(iter(self.mezo_named_parameters_to_optim.values())).data.device
        g = torch.Generator(device=dev); g.manual_seed(seed + _FP_SEED_OFFSET)
        for name, param in self.mezo_named_parameters_to_optim.items():
            if name in self._ternary_param_names:
                continue
            z = self._gen_z(param, g)
            param.data.add_(z.to(param.data.dtype), alpha=scaling_factor * self.epsilon)

    def zo_step(self, inputs):
        """Two-sided probe: ternary rewritten absolutely; FP uses MeZO's +1/-2/+1 walk."""
        for n in range(self.args.num_perturb):
            self.zo_random_seed = np.random.randint(1000000000)
            self.random_seed_list[n] = self.zo_random_seed

            self._probe(self.zo_random_seed, +1)
            self._perturb_fp(self.zo_random_seed, +1)
            loss_plus, _ = self.zo_forward(inputs)

            self._probe(self.zo_random_seed, -1)
            self._perturb_fp(self.zo_random_seed, -2)
            loss_minus, _ = self.zo_forward(inputs)

            self.projected_grad = (loss_plus - loss_minus) / (2 * self.epsilon)
            self.projected_grad_list[n] = self.projected_grad.item()

            self._probe(self.zo_random_seed, 0)       # canonical a
            self._perturb_fp(self.zo_random_seed, +1)  # FP back to base

        loss, logits = self.zo_forward(inputs)
        return loss, logits

    def compute_grads(self):
        """a <- SR(a - lr*zbar*ghat/tau) for ternary; ordinary MeZO for FP.

        Step is in grid units (~1e-3), so most coordinates don't move per step;
        the update holds only in expectation.
        """
        N = self.args.num_perturb
        lr = self._get_learning_rate()
        dev = next(iter(self.mezo_named_parameters_to_optim.values())).data.device

        accums = {name: torch.zeros(param.data.shape, dtype=torch.float32,
                                    device=param.data.device)
                  for name, param in self.mezo_named_parameters_to_optim.items()}

        for n in range(N):
            g_z = torch.Generator(device=dev); g_z.manual_seed(self.random_seed_list[n])
            g_fp = torch.Generator(device=dev); g_fp.manual_seed(self.random_seed_list[n] + _FP_SEED_OFFSET)
            for name, param in self.mezo_named_parameters_to_optim.items():
                gen = g_z if name in self._ternary_param_names else g_fp
                z = self._gen_z(param, gen)
                accums[name].add_(z, alpha=self.projected_grad_list[n] / N)

        g_u = torch.Generator(device=dev)
        g_u.manual_seed(int(self.global_step) + _UPD_SEED_OFFSET)
        n_flipped = 0
        for name, param in self.mezo_named_parameters_to_optim.items():
            if name in self._ternary_param_names:
                tau = self._tau[name]
                a = self._a[name].float()
                # /_s_ter keeps the heterogeneous probe unbiased:
                # E[z_i * ghat] = s_i*grad_i, so divide by s_i to get -lr*grad_i.
                step = (lr / (tau * self._s_ter)) * accums[name]
                a_new = _stoch_round(a - step, g_u).clamp_(-1.0, 1.0)
                n_flipped += int((a_new != a).sum())
                self._a[name] = a_new.to(torch.int8)
                _write_state(param, tau, a_new)
            else:
                param.data.add_(accums[name].to(param.data.dtype), alpha=-lr)

        if self.global_step % self.args.eval_interval == 0:
            print(f'Step {self.global_step}: Projected grads: {self.projected_grad_list}',
                  'lr', lr)
            print(f'[QuZO] step {self.global_step}: SR update flipped '
                  f'{n_flipped:,} ternary weights')
