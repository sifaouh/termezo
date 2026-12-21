import math

import numpy as np
import torch
from torch.optim.lr_scheduler import LambdaLR
from transformers import get_cosine_schedule_with_warmup

from termezo.models.heads import collect_last_layer_params
from termezo.models.precision import zo_autocast_context
from termezo.optim.perturbation import sample_z
from termezo.quant.boundary import latent_boundary_dist
from termezo.quant.layers import TERNARY_LAYER_TYPES


class MeZO:
    def __init__(self, model, tokenizer, config, rademacher=True):
        self.model = model
        self.tokenizer = tokenizer
        self.lr = config.ft_lr
        self.device = config.device
        self.num_perturb = config.num_perturb
        self.epsilon = config.epsilon
        self.args = config
        self.global_step = 0

        self.rademacher = rademacher
        self.mezo_named_parameters_to_optim = dict()
        for name_param, param in model.named_parameters():
            if param.requires_grad:
                self.mezo_named_parameters_to_optim[name_param] = param
        # Snapshot before MeZO sets requires_grad_(False) globally
        self._frozen_param_names = {
            name for name, p in model.named_parameters() if not p.requires_grad
        }

        self.projected_grad = 0.0
        optimizer = DummyOptimizer(lr = self.lr)
        if self.args.lr_scheduler_type == 'linear':
            lr_lambda = lambda _: max(1 - self.global_step / (2 * self.args.num_training_steps), 0.01)
            self.lr_scheduler = LambdaLR(optimizer, lr_lambda)
        elif self.args.lr_scheduler_type == 'cosine':
            self.lr_scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=self.args.num_training_steps)
        elif self.args.lr_scheduler_type == 'constant':
            lr_lambda = lambda _: 1.0
            self.lr_scheduler = LambdaLR(optimizer, lr_lambda)
        self.projected_grad_list = [0.0 for _ in range(self.num_perturb)]
        self.random_seed_list = [0 for _ in range(self.num_perturb)]


        self.opt_for_last_layer = None
        if config.last_layer_warmup:
            self.last_layer_params, self.last_layer_param_names = collect_last_layer_params(self.model)
            for param in self.last_layer_params:
                param.requires_grad = True
            # Only last-layer params require grad
            for name_param, param in self.mezo_named_parameters_to_optim.items():
                if name_param not in self.last_layer_param_names:
                    param.requires_grad = False
            self.opt_for_last_layer = torch.optim.AdamW(self.last_layer_params, lr=self.args.warmup_lr)
            self.lr_scheduler_for_last_layer = get_cosine_schedule_with_warmup(self.opt_for_last_layer, num_warmup_steps=0, num_training_steps=self.args.warmup_steps)
            print(f'Last layer parameters for warmup: {self.last_layer_param_names}')
            print(f'Last layer parameter count: {sum(p.numel() for p in self.last_layer_params) / 1e6:.2f}M')
        elif config.bp_for_last_layer:
            self.last_layer_params, self.last_layer_param_names = collect_last_layer_params(self.model)
            # Last layer is trained by BP, not MeZO
            for name in self.last_layer_param_names:
                if name in self.mezo_named_parameters_to_optim:
                    del self.mezo_named_parameters_to_optim[name]

            self.opt_for_last_layer = torch.optim.AdamW(self.last_layer_params, lr=self.args.last_layer_lr)
            self.lr_scheduler_for_last_layer = get_cosine_schedule_with_warmup(self.opt_for_last_layer, num_warmup_steps=0, num_training_steps=self.args.num_training_steps)
            print(f'Last layer parameters for BP: {self.last_layer_param_names}')
            print(f'Last layer parameter count: {sum(p.numel() for p in self.last_layer_params) / 1e6:.2f}M')

        print('Mezo trainable params (B):', sum(p.numel() for p in self.mezo_named_parameters_to_optim.values()) / 1e9)
        self.eps_scales = [1.0 for _ in self.mezo_named_parameters_to_optim]
        self.model.requires_grad_(False)
        if config.last_layer_warmup:
            for param in self.last_layer_params:
                param.requires_grad = True

    def zo_perturb_parameters(self, scaling_factor=1):
        """In-place theta += scaling_factor * eps * z, with z seeded by self.zo_random_seed."""
        first_param = next(iter(self.mezo_named_parameters_to_optim.values()))
        g = torch.Generator(device=first_param.data.device)
        g.manual_seed(self.zo_random_seed)
        for eps_scale, (name, param) in zip(self.eps_scales, self.mezo_named_parameters_to_optim.items()):
            z = sample_z(param.data.size(), g, param.data.device, param.data.dtype, self.rademacher)
            param.data.add_(z, alpha=scaling_factor * self.epsilon * eps_scale)

    def compute_grads(self):
        N  = self.args.num_perturb
        lr = self._get_learning_rate()

        first_param = next(iter(self.mezo_named_parameters_to_optim.values()))
        dev = first_param.data.device
        accums = {name: torch.zeros(param.data.shape, dtype=torch.float32, device=param.data.device)
                  for name, param in self.mezo_named_parameters_to_optim.items()}
        for n in range(N):
            g = torch.Generator(device=dev)
            g.manual_seed(self.random_seed_list[n])
            for eps_scale, (name, param) in zip(self.eps_scales, self.mezo_named_parameters_to_optim.items()):
                z = sample_z(param.data.size(), g, param.data.device, param.data.dtype, self.rademacher)
                accums[name].add_(z.to(torch.float32), alpha=self.projected_grad_list[n] / N)
        for eps_scale, (name, param) in zip(self.eps_scales, self.mezo_named_parameters_to_optim.items()):
            param.data.add_(accums[name].to(param.data.dtype), alpha=-lr / eps_scale)
        if self.global_step % self.args.eval_interval == 0:
            print(f'Step {self.global_step}: Projected grads: {self.projected_grad_list}',
                  'lr', lr)

    def _manual_cls_head_grad_step(self, inputs, use_autograd=False):
        """Gradient step for cls_head.

        use_autograd=False: backbone under no_grad, only cls_head in the graph (minimal memory).
        use_autograd=True: full autograd via _autograd_last_layer_grad_step.
        """
        if use_autograd:
            return self._autograd_last_layer_grad_step(inputs)

        self.model.eval()
        input_ids = inputs.get('input_ids')
        labels = inputs.get('labels')
        attention_mask = inputs.get('attention_mask', None)
        num_options = inputs.get('num_options', None)

        backbone_kwargs = {}
        if attention_mask is not None:
            backbone_kwargs['attention_mask'] = attention_mask

        with torch.no_grad():
            outputs = self.model.model(input_ids=input_ids, output_hidden_states=True, **backbone_kwargs)
            last_token_hidden = outputs.hidden_states[-1][:, -1, :].detach()  # (B*opts, D)

        for p in self.model.cls_head.parameters():
            p.requires_grad_(True)

        all_logits = self.model.cls_head(last_token_hidden)         # (B*opts, num_labels)

        num_opts = num_options[0].item() if num_options is not None and len(num_options) > 0 else self.args.num_labels
        batch_size = all_logits.shape[0] // num_opts
        all_logits_3d = all_logits.view(batch_size, num_opts, self.args.num_labels)

        option_logits = torch.stack([all_logits_3d[i, j, j]
                                     for i in range(batch_size)
                                     for j in range(num_opts)])
        option_logits = option_logits.view(batch_size, num_opts)

        actual_labels = labels.view(batch_size, num_opts)[:, 0]
        loss = torch.nn.functional.cross_entropy(option_logits, actual_labels)

        self.opt_for_last_layer.zero_grad()
        loss.backward()
        self.opt_for_last_layer.step()
        self.lr_scheduler_for_last_layer.step()

        for p in self.model.cls_head.parameters():
            p.requires_grad_(False)

        return loss.detach(), option_logits.detach()

    def _manual_lm_head_grad_step(self, inputs, use_autograd=False):
        """Gradient step for lm_head.

        use_autograd=False: analytic CE gradient for lm_head.weight, all under no_grad (no activations kept).
        use_autograd=True: full autograd via _autograd_last_layer_grad_step.
        Handles LM next-token CE, or option-averaged logit scoring when num_options is given.
        """
        if use_autograd:
            return self._autograd_last_layer_grad_step(inputs)

        self.model.eval()
        with torch.no_grad():
            input_ids = inputs.get('input_ids')
            attention_mask = inputs.get('attention_mask', None)
            labels = inputs.get('labels')
            option_len = inputs.get('option_len', None)
            num_options = inputs.get('num_options', None)
            backbone_kwargs = {}
            if attention_mask is not None:
                backbone_kwargs['attention_mask'] = attention_mask
            backbone_out = self.model.model(input_ids=input_ids, **backbone_kwargs)
            hidden_states = backbone_out.last_hidden_state          # (B, T, D)

            W = self.model.lm_head.weight                           # (V, D)
            shift_hidden = hidden_states[:, :-1, :].contiguous()    # (B, T-1, D)
            shift_logits = shift_hidden @ W.t()                     # (B, T-1, V)

            shift_labels = input_ids[:, 1:].contiguous().clone()
            pad_token_id = getattr(self.tokenizer, 'pad_token_id', None)
            if pad_token_id is None:
                pad_token_id = getattr(self.tokenizer, 'eos_token_id', 0)
            shift_labels[shift_labels == pad_token_id] = -100
            if attention_mask is not None:
                shift_labels[attention_mask[:, 1:] == 0] = -100
            if option_len is not None:
                for i, length in enumerate(option_len):
                    if length > 0:
                        seq_len = shift_labels.size(1)
                        if length <= seq_len:
                            shift_labels[i, :-length] = -100
                        else:
                            shift_labels[i, :] = -100

            valid_mask = shift_labels != -100                        # (B, T-1)
            safe_labels = shift_labels.clone()
            safe_labels[~valid_mask] = 0

            if num_options is not None:
                selected_logits = shift_logits.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)  # (B, T-1)
                mask_sum = valid_mask.sum(-1).clamp(min=1).float()   # (B,)
                # Mean selected logit over valid positions
                option_scores = (selected_logits * valid_mask).sum(-1) / mask_sum  # (B,)

                num_opts = num_options[0]
                option_scores = option_scores.view(-1, num_opts)     # (batch, num_opts)
                actual_labels = labels.view(-1, num_opts)[:, 0]      # (batch,)

                log_probs_opts = option_scores.float().log_softmax(dim=-1)
                loss = -log_probs_opts[torch.arange(actual_labels.shape[0], device=actual_labels.device), actual_labels].mean()

                # dL/d(option_scores) = softmax - one_hot
                batch_size = actual_labels.shape[0]
                probs_opts = option_scores.float().softmax(dim=-1)       # (batch, num_opts)
                grad_option_scores = probs_opts
                grad_option_scores[torch.arange(batch_size, device=actual_labels.device), actual_labels] -= 1.0
                grad_option_scores.div_(batch_size)                      # (batch, num_opts)

                # dL/d(selected_logits): undo the mean over mask_sum
                grad_option_flat = grad_option_scores.view(-1)           # (B,)
                grad_selected = (grad_option_flat / mask_sum).unsqueeze(-1) * valid_mask.float()  # (B, T-1)

                # dL/d(shift_logits): nonzero only at gathered positions
                grad_shift_logits = torch.zeros_like(shift_logits)       # (B, T-1, V)
                grad_shift_logits.scatter_(-1, safe_labels.unsqueeze(-1), grad_selected.unsqueeze(-1))

                output_logits = option_scores
            else:
                n_valid = valid_mask.sum().clamp(min=1)
                log_probs = shift_logits.float().log_softmax(dim=-1)
                token_losses = -log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
                token_losses[~valid_mask] = 0.0
                loss = token_losses.sum() / n_valid

                # dL/d(shift_logits) = (softmax - one_hot) / n_valid
                probs = shift_logits.float().softmax(dim=-1)
                grad_shift_logits = probs
                grad_shift_logits.scatter_(-1, safe_labels.unsqueeze(-1),
                                           grad_shift_logits.gather(-1, safe_labels.unsqueeze(-1)) - 1.0)
                grad_shift_logits[~valid_mask] = 0.0
                grad_shift_logits.div_(n_valid)

                output_logits = None

            BT = grad_shift_logits.shape[0] * grad_shift_logits.shape[1]
            grad_W = grad_shift_logits.reshape(BT, -1).t() @ shift_hidden.reshape(BT, -1)  # (V, D)

        self.opt_for_last_layer.zero_grad()
        W.grad = grad_W.to(W.dtype)
        self.opt_for_last_layer.step()
        self.lr_scheduler_for_last_layer.step()

        with torch.no_grad():
            if output_logits is None:
                output_logits = hidden_states @ W.t()
        return loss, output_logits

    def _autograd_last_layer_grad_step(self, inputs):
        """Autograd step for the last layer; other params are already requires_grad=False."""
        self.model.train()
        for param in self.last_layer_params:
            param.requires_grad_(True)

        with self._autocast_context():
            out = self.trainer.model_forward(inputs, train_mode='bp')

        self.opt_for_last_layer.zero_grad()
        out.loss.backward()
        self.opt_for_last_layer.step()
        self.lr_scheduler_for_last_layer.step()

        for param in self.last_layer_params:
            param.requires_grad_(False)

        return out.loss.detach(), out.logits

    def _autocast_context(self):
        return zo_autocast_context(self.args)

    @torch.no_grad()
    def log_flip_stats(self, step):
        """Logging only (--log_flip_stats): how many quantized latents a ±epsilon probe can flip.

        Flip probability of a latent at boundary distance d under w ± eps*z (Gaussian z):
        p = erfc(d / (eps * sqrt 2)). Reports mean p and the fraction with p >= 0.5 over all
        quantized latents (what a dense probe reaches) and, when a P∪Q mask exists (TerMeZO),
        over the selected set — a falling P∪Q mean p means the fixed mask is going stale.
        """
        c = 1.0 / (self.epsilon * math.sqrt(2.0))
        n_all = n_sel = 0
        sp_all = sp_sel = 0.0
        h_all = h_sel = 0
        for mod in self.model.modules():
            if not isinstance(mod, TERNARY_LAYER_TYPES) or not hasattr(mod, "weight"):
                continue
            p = mod.weight
            pf = torch.erfc(latent_boundary_dist(p).float() * c)
            n_all += pf.numel(); sp_all += pf.sum().item(); h_all += (pf >= 0.5).sum().item()
            idx = getattr(p, "_mezo_PQ_idx_dev", None)
            if idx is not None and idx.numel() > 0:
                ps = pf[idx]
                n_sel += ps.numel(); sp_sel += ps.sum().item(); h_sel += (ps >= 0.5).sum().item()
            del pf
        msg = (f"[flip stats] step {step}: all latents mean p={sp_all / max(1, n_all):.4f}, "
               f"p>=0.5 {100.0 * h_all / max(1, n_all):.2f}% (n={n_all:,})")
        if n_sel:
            msg += f" | P∪Q mean p={sp_sel / n_sel:.4f}, p>=0.5 {100.0 * h_sel / n_sel:.2f}% (n={n_sel:,})"
        print(msg)

    def _last_layer_bp_step(self, inputs):
        """--bp_for_last_layer: one BP step on lm_head / cls_head before the ZO probes."""
        use_autograd = getattr(self.args, 'bp_last_layer_autograd', False)
        if self.args.classifier_head:
            self._manual_cls_head_grad_step(inputs, use_autograd=use_autograd)
        else:
            self._manual_lm_head_grad_step(inputs, use_autograd=use_autograd)

    def zo_step(self, inputs):
        """MeZO gradient estimate (optionally after a last-layer BP step); returns loss/logits at theta."""
        if self.args.bp_for_last_layer:
            self._last_layer_bp_step(inputs)
        for n in range(self.args.num_perturb):
            self.zo_random_seed = np.random.randint(1000000000)
            self.random_seed_list[n] = self.zo_random_seed
            self.zo_perturb_parameters(scaling_factor=1)
            loss_plus, _ = self.zo_forward(inputs)
            self.zo_perturb_parameters(scaling_factor=-2)
            loss_minus, _ = self.zo_forward(inputs)
            self.projected_grad = (loss_plus - loss_minus)/(2*self.epsilon)

            self.projected_grad_list[n] = self.projected_grad.item()
            self.zo_perturb_parameters(scaling_factor=1)
        loss, logits = self.zo_forward(inputs)
        return loss, logits

    def zo_forward(self, inputs):
        """No-grad loss in eval mode (dropout off)."""
        self.model.eval()
        with torch.no_grad():
            with self._autocast_context():
                out = self.trainer.model_forward(inputs)

            loss = out.loss
            logits = out.logits
        return loss, logits

    def zo_update(self):
        """Apply the estimated gradients and step the scheduler."""
        self.compute_grads()
        self.global_step += 1
        self.lr_scheduler.step()

    def _get_learning_rate(self):
        return self.lr_scheduler.get_last_lr()[0]

    def warmup_back_prop_steps_on_last_layer(self, inputs):
        """Warmup BP step on the last layer only."""
        if self.opt_for_last_layer is None:
            return

        self.model.train()
        for param in self.last_layer_params:
            param.requires_grad = True

        with self._autocast_context():
            out = self.trainer.model_forward(inputs, train_mode='bp')

        loss = out.loss
        self.opt_for_last_layer.zero_grad()
        loss.backward()
        self.opt_for_last_layer.step()

        for param in self.last_layer_params:
            param.requires_grad = False

        return loss, out.logits


class DummyOptimizer(torch.optim.Optimizer):
    """Fake optimizer for scheduler compatibility"""
    def __init__(self, lr=1e-3):
        dummy_param = torch.nn.Parameter(torch.zeros(1))
        defaults = {'lr': lr}
        super(DummyOptimizer, self).__init__([dummy_param], defaults)

    def step(self, closure=None):
        pass

    def zero_grad(self, set_to_none=False):
        pass
