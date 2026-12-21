import torch

from termezo.optim.termezo import compute_pq_indices
from termezo.quant.layers import ternary_param_names


def _register_pq_hooks(named_params):
    for param in named_params.values():
        dev  = param.device
        mask = torch.zeros(param.numel(), dtype=torch.bool, device=dev)
        mask[param.mezo_P_idx.to(dev).long()] = True
        mask[param.mezo_Q_idx.to(dev).long()] = True
        param._pq_grad_mask = mask
        param.register_hook(lambda g, m=param._pq_grad_mask: g.masked_fill_(~m.view_as(g), 0.0))


def _refresh_pq_masks(named_params):
    for param in named_params.values():
        dev = param._pq_grad_mask.device
        param._pq_grad_mask.fill_(False)
        param._pq_grad_mask[param.mezo_P_idx.to(dev).long()] = True
        param._pq_grad_mask[param.mezo_Q_idx.to(dev).long()] = True


class SparseBP:
    """--sparse_bp: only P∪Q boundary weights get grads; ternary layers are updated every
    ternary_update_freq optimizer steps (mirrors TerMeZO)."""

    def __init__(self, model, ternary_epsilon, weight_fraction, update_freq):
        self.ternary_epsilon = ternary_epsilon
        self.weight_fraction = weight_fraction
        self.update_freq = update_freq
        self.param_names = ternary_param_names(model)
        self.named = {}
        self.do_ternary = False
        if self.param_names:
            self.named = {
                n: p for n, p in model.named_parameters()
                if n in self.param_names and p.requires_grad
            }
            compute_pq_indices(self.named, self.param_names,
                               None, ternary_epsilon, weight_fraction)
            _register_pq_hooks(self.named)
            print(f'Sparse BP: {len(self.named)} ternary layers, '
                  f'ternary_epsilon={ternary_epsilon}, '
                  f'flip_fraction={weight_fraction}, '
                  f'ternary_update_freq={update_freq}')

    @property
    def active(self):
        return bool(self.named)

    def after_backward(self, optimizer_step):
        self.do_ternary = (optimizer_step % self.update_freq == 0)
        if not self.do_ternary:
            for param in self.named.values():
                if param.grad is not None:
                    param.grad.zero_()

    def after_optimizer_step(self):
        if self.do_ternary:
            compute_pq_indices(self.named, self.param_names,
                               None, self.ternary_epsilon, self.weight_fraction)
            _refresh_pq_masks(self.named)
