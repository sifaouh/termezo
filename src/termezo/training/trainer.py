import copy
import csv
import json
import os
import time
from collections import deque
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss
from torch.optim import AdamW, SGD

from transformers import (
    get_cosine_schedule_with_warmup,
    get_cosine_with_min_lr_schedule_with_warmup,
    GenerationConfig,
)
from transformers.modeling_outputs import CausalLMOutputWithPast
from tqdm.auto import tqdm

from termezo.tasks.loading import get_data
from termezo.optim.registry import ZO_OPTIMIZERS
from termezo.modes import is_zo_mode
from termezo.models.precision import zo_autocast_context
from termezo.paths import LM_EVAL_TASKS_DIR
from termezo.quant.grid_quant import GridQuantLinear
from termezo.quant.weight_changes import count_ternary_weight_changes
from termezo.training.generation_metrics import exact_match, token_f1
from termezo.training.sparse_bp import SparseBP
from termezo.training.zo_accumulation import ZOGradAccumulator


def _format_eta(seconds):
    seconds = int(seconds)
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


class Trainer():
    def __init__(self, model, tokenizer, args, is_interactive=False):
        self.model = model
        # CPU copy for the ternary weight-change report; skipped for QALoRA (base weights frozen).
        self.base_model = None if args.training_mode == 'QALoRAMeZO' else copy.deepcopy(model).to('cpu')
        self.model.train()
        self.args = args
        self.model.to(self.args.device)
        self.tokenizer = tokenizer
        self.model.config.use_cache = False

        self.is_interactive = is_interactive
        self.load_data()

        if getattr(args, 'max_steps', 0):
            # Step-budget mode: run enough epochs to cover max_steps, stop mid-epoch when reached.
            self.num_training_steps = args.max_steps
            self.args.ft_epochs = -(-args.max_steps // len(self.train_dataloader))  # ceil
        else:
            self.num_training_steps = len(self.train_dataloader) * self.args.ft_epochs
        self.accum_steps = getattr(args, 'grad_accum_steps', 1)
        self.num_optimizer_steps = (self.num_training_steps + self.accum_steps - 1) // self.accum_steps
        self.args.num_training_steps = self.num_optimizer_steps

        # Eval-only baseline: skip optimizer (min-lr schedule with ft_lr=0 would divide by zero).
        if getattr(self.args, 'eval_baseline_only', False):
            self.optimizer = None
            self.lr_scheduler = None
        else:
            self.set_optimizer()
        self.device = self.args.device
        self.progress_bar = tqdm(range(self.num_training_steps), disable=not is_interactive)
        self.results_dict = {
            'epochs': [],
            'steps': [],
            'tr_loss': [],  
            'val_loss': [],
            'tr_acc': [],
            'val_acc': [],
            'peak_memory_mb': [],
            'avg_step_time': []
            }
        self.max_memory_allocated = 0
        self.baseline_metrics = None  # set by --eval_baseline[_only]
        self.loss_fct = CrossEntropyLoss()
        self.avg_step_time = 0.0
        self._step_times = deque(maxlen=50)
        self.args.warmup_steps = max(int(self.args.warmup_frac * self.num_training_steps), self.args.warmup_steps)

    def _eval_autocast(self):
        """Autocast for eval forwards, matching ZO training (fp32 latents -> bf16). BP needs none."""
        if not is_zo_mode(self.args.training_mode):
            return nullcontext()
        return zo_autocast_context(self.args)

    def set_optimizer(self):
        if self.args.training_mode == 'BP':
            self.model.train()

            self.trainable_params = []
            names = []

            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    self.trainable_params.append(param)
                    names.append(name)

            bp_warmup = max(int(0.06 * self.args.num_training_steps), 100)
            min_lr = getattr(self.args, 'min_lr', None)
            if getattr(self.args, 'gradient_checkpointing', False):
                # 8B BP-STE on one GPU: recompute activations instead of storing them.
                self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                self.model.config.use_cache = False
                print("Gradient checkpointing enabled")
            if self.args.optimizer == 'adafactor':
                # Factored second moment, no first moment: optimizer state is ~O(rows+cols) per matrix,
                # so fp32 latents + fp32 grads of an 8B model fit on one 80GB GPU (AdamW would need ~2x more).
                from transformers.optimization import Adafactor
                self.optimizer = Adafactor(self.trainable_params, lr=self.args.ft_lr, weight_decay=self.args.weight_decay,
                                           scale_parameter=False, relative_step=False, warmup_init=False,
                                           beta1=None, clip_threshold=1.0)
                if min_lr is not None:   # same schedule as the AdamW min-lr branch below
                    warmup_steps = round((getattr(self.args, 'warmup_ratio', None) or 0.03) * self.args.num_training_steps)
                    self.lr_scheduler = get_cosine_with_min_lr_schedule_with_warmup(
                        self.optimizer, num_warmup_steps=warmup_steps,
                        num_training_steps=self.args.num_training_steps, min_lr=min_lr)
                else:
                    self.lr_scheduler = get_cosine_schedule_with_warmup(self.optimizer, num_warmup_steps=bp_warmup,
                                                                        num_training_steps=self.args.num_training_steps)
            elif self.args.optimizer == 'sgd':
                self.optimizer = SGD(self.trainable_params, lr=self.args.ft_lr, weight_decay=self.args.weight_decay)
                self.lr_scheduler = get_cosine_schedule_with_warmup(self.optimizer, num_warmup_steps=0, num_training_steps=self.args.num_training_steps)
            elif min_lr is not None:
                # Cosine with min-lr floor + ratio warmup (matches test_ternary/train.py).
                warmup_ratio = getattr(self.args, 'warmup_ratio', None) or 0.03
                warmup_steps = round(warmup_ratio * self.args.num_training_steps)
                self.optimizer = AdamW(self.trainable_params, lr=self.args.ft_lr, weight_decay=self.args.weight_decay)
                self.lr_scheduler = get_cosine_with_min_lr_schedule_with_warmup(
                    self.optimizer,
                    num_warmup_steps=warmup_steps,
                    num_training_steps=self.args.num_training_steps,
                    min_lr=min_lr,
                )
                print(f'BP cosine-with-min-lr schedule: warmup_steps={warmup_steps} '
                      f'(ratio={warmup_ratio}), min_lr={min_lr}')
            else:
                self.optimizer = AdamW(self.trainable_params, lr=self.args.ft_lr, weight_decay=self.args.weight_decay)
                self.lr_scheduler = get_cosine_schedule_with_warmup(self.optimizer, num_warmup_steps=bp_warmup, num_training_steps=self.args.num_training_steps)
            print(f'Total trainable parameters:{sum(p.numel() for p in self.trainable_params) / 1e9:2.2f}B')
        else:
            self.optimizer = None
            self.lr_scheduler = None
    
    def load_data(self):
        result = get_data(self.args, self.tokenizer)
        self.train_dataloader, self.dev_dataloader, self.collate_fn, gen_eval_info, self.test_dataloader = result
        if gen_eval_info is not None:
            self.is_generation_task = True
            self.gen_task, self.gen_dev_samples, self.gen_test_samples = gen_eval_info
        else:
            self.is_generation_task = False
            self.gen_task = None
            self.gen_dev_samples = None
            self.gen_test_samples = None

    def model_forward(self, batch, train_mode="zo"):
        """forward_cls_head or forward, depending on --classifier_head."""
        forward = self.forward_cls_head if self.args.classifier_head else self.forward
        return forward(**batch, train_mode=train_mode, return_dict=True)

    def train(self):
        self.step = 0
        self.tr_loss = 0.0
        self.tr_correct = 0
        self.tr_count = 0
        self.tr_acc = 0.0
        self.num_tr_samples = 0
        self.best_acc = 0.0
        self.best_val_loss = float('inf')  # generation tasks select best ckpt by min val_loss
        # Lets evaluate_test() skip a duplicate pass when best ckpt == last step.
        self.best_val_step = None
        rademacher = not self.args.perturbation_type == 'Gaussian'
        is_zo = is_zo_mode(self.args.training_mode)

        # Pre-training baseline, before any update; evaluate_test() reports the delta.
        if getattr(self.args, 'eval_baseline', False):
            self.evaluate_baseline()

        self.args.warmup_batches = self.train_dataloader

        zo_cls = ZO_OPTIMIZERS.get(self.args.training_mode)
        if zo_cls is not None:
            self.mezo = zo_cls(self.model, self.tokenizer, self.args, rademacher=rademacher)

        if is_zo and torch.cuda.is_available():
            # Drop one-time setup memory (e.g. FIMMeZO's Fisher calibration backward) so
            # peak_mem reflects steady-state training, comparable across modes.
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self.device)

        if is_zo:
            self.mezo.trainer = self
            self._zo_accum = ZOGradAccumulator(self.mezo, self.args.num_perturb)
        elif self.args.training_mode == 'BP':
            self.optimizer.zero_grad()
        self._setup_bp_extras()

        self.model.train()
        print('initial peak_memory :', torch.cuda.memory_allocated(self.device) / (1024 ** 2), "MB")
        save_file = self.args.training_mode + '_results.csv'
        if self.args.freeze_ternary_weights:
            save_file = 'qzo' + '_results.csv'

        # Step tensors (batch, loss, logits, BP output...) live here until the next step
        # overwrites them, as plain loop variables would. Freeing them earlier changes peak_mem.
        self._step_vars = {}
        for epoch in range(self.args.ft_epochs):
            for batch in self.train_dataloader:
                self._train_step(batch, epoch, save_file)
                if self._reached_max_steps():
                    break
            if self._reached_max_steps():
                break
        print(f"Finetuning completed. Results saved to {self.args.save_folder}")
        self._release_training_state()
        self.evaluate_test()
        self._step_vars = None

    def _reached_max_steps(self):
        return getattr(self.args, 'max_steps', 0) and self.step >= self.args.max_steps

    def _setup_bp_extras(self):
        # None = no clipping (historical BP behaviour).
        self._bp_max_grad_norm = getattr(self.args, 'max_grad_norm', None)
        if self._bp_max_grad_norm is not None and self.args.training_mode == 'BP':
            print(f'BP gradient clipping enabled: max_grad_norm={self._bp_max_grad_norm}')
        self._bp_optimizer_step = 0   # counts optimizer steps, not mini-steps
        self._sparse_bp = None
        if self.args.training_mode == 'BP' and getattr(self.args, 'sparse_bp', False):
            sparse_bp = SparseBP(self.model,
                                 ternary_epsilon=getattr(self.args, 'ternary_epsilon', 1e-3),
                                 weight_fraction=getattr(self.args, 'weight_fraction', None),
                                 update_freq=getattr(self.args, 'ternary_update_freq', 1))
            if sparse_bp.active:
                self._sparse_bp = sparse_bp

    def _train_step(self, batch, epoch, save_file):
        live = self._step_vars
        live['batch'] = batch  # releases the previous step's device batch
        self.step += 1
        current_time = time.time()

        batch_size = None
        if self.args.classifier_head:
            # batch holds all candidates: (batch_size * num_options, seq_len)
            total_size = batch["labels"].shape[0]
            batch_size = total_size // self.args.num_labels

        live['batch'] = batch = {k: v.to(self.args.device) for k, v in batch.items()}

        if is_zo_mode(self.args.training_mode):
            self._zo_step(batch)
        else:
            self._bp_step(batch)

        elapsed_time = time.time() - current_time
        self._step_times.append(elapsed_time)
        self.avg_step_time = sum(self._step_times) / len(self._step_times)

        current_memory = torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)  # MB
        self.max_memory_allocated = max(self.max_memory_allocated, current_memory)

        self.progress_bar.update(1)
        self._accumulate_train_metrics(batch_size)

        if self.step % self.args.eval_interval == 0:
            self._eval_and_log(epoch, save_file)

    def _zo_step(self, batch):
        live = self._step_vars
        if self.args.last_layer_warmup and self.step <= self.args.warmup_steps:
            live['loss'], live['logits'] = self.mezo.warmup_back_prop_steps_on_last_layer(batch)
            return
        live['loss'], live['logits'] = self.mezo.zo_step(batch)
        self._zo_accum.collect()
        if self.step % self.accum_steps == 0:
            self._zo_accum.apply()

    def _bp_step(self, batch):
        """One BP micro-step; steps the optimizer every accum_steps."""
        live = self._step_vars
        if (self.step - 1) % self.accum_steps == 0:
            self.optimizer.zero_grad()
        live['out'] = out = self.model_forward(batch, train_mode='bp')
        live['raw_loss'] = out.loss.detach()  # pre-scale loss for display
        live['loss'] = out.loss / self.accum_steps
        live['logits'] = out.logits
        live['loss'].backward()
        if self._sparse_bp is not None:
            self._sparse_bp.after_backward(self._bp_optimizer_step)
        if self.step % self.accum_steps == 0 or self.step == self.num_training_steps:
            # Clip after ternary-grad zeroing and the last micro-batch. Off by
            # default to keep existing BP baselines unchanged, but without it one
            # bad batch at peak lr can diverge (Countdown @1e-4 flipped 179M weights).
            if self._bp_max_grad_norm is not None:
                live['grad_norm'] = torch.nn.utils.clip_grad_norm_(
                    self.trainable_params, self._bp_max_grad_norm)
                if self.step % self.args.eval_interval == 0:
                    print(f"  grad_norm (pre-clip): {live['grad_norm']:.3f} "
                          f"(clip={self._bp_max_grad_norm})")
            self.optimizer.step()
            self.lr_scheduler.step()
            self._bp_optimizer_step += 1
            if self._sparse_bp is not None:
                self._sparse_bp.after_optimizer_step()

    def _accumulate_train_metrics(self, batch_size):
        live = self._step_vars
        batch, logits = live['batch'], live['logits']
        # Report unscaled loss (BP divides by accum_steps for accumulation).
        live['display_loss'] = live['raw_loss'] if not is_zo_mode(self.args.training_mode) else live['loss']
        display_loss = live['display_loss']
        if self.is_generation_task:
            # Generation: LM loss only, no token accuracy
            batch_n = batch['input_ids'].shape[0]
            self.tr_loss += display_loss * batch_n
            self.num_tr_samples += batch_n
            self.tr_count += batch_n
            return
        if self.args.classifier_head:
            # logits: (batch_size, num_options); take one label per group
            live['labels'] = batch["labels"].view(batch_size, self.args.num_labels)[:, 0]
        else:
            live['labels'] = batch["labels"]
            live['labels'] = live['labels'].view(-1, logits.shape[1])[:, 0]
        labels = live['labels']
        self.tr_loss += display_loss * labels.shape[0]
        self.num_tr_samples += labels.shape[0]
        live['predictions'] = torch.argmax(logits, dim=-1)
        self.tr_correct += (live['predictions'] == labels).sum().item()
        self.tr_count += labels.shape[0]
        self.tr_acc = float(self.tr_correct / self.tr_count)

    def _eval_and_log(self, epoch, save_file):
        if self.is_generation_task:
            # Dev loss only (no decode); task metric only at baseline/final test.
            val_loss, val_acc = self.evaluate_generation(
                self.dev_dataloader, self.gen_dev_samples,
                max_gen_samples=500, loss_only=True)
        else:
            val_loss, val_acc = self.evaluate(self.dev_dataloader)
        self.results_dict['tr_loss'].append(self.tr_loss.item()/self.num_tr_samples)
        self.results_dict['val_loss'].append(val_loss)
        self.results_dict['tr_acc'].append(self.tr_acc)
        self.results_dict['val_acc'].append(val_acc)
        self.results_dict['epochs'].append(epoch+1)
        self.results_dict['steps'].append(self.step)
        self.results_dict['peak_memory_mb'].append(self.max_memory_allocated)
        self.results_dict['avg_step_time'].append(self.avg_step_time)
        val_metric_name = f"val_{getattr(self.gen_task, 'metric_name', 'f1')}" if self.is_generation_task else "val_acc"
        remaining_steps = max(self.num_training_steps - self.step, 0)
        eta_seconds = remaining_steps * self.avg_step_time
        # val_acc is None for generation tasks.
        val_acc_str = f" || {val_metric_name}:{val_acc:.4f}" if val_acc is not None else ""
        # No token accuracy for generation tasks, so tr_acc would always be 0.
        tr_acc_str = "" if self.is_generation_task else f" || tr_acc:{self.tr_acc:.4f}"
        print(f"Step:{self.step:05d}/{self.num_training_steps:05d} || tr_loss:{self.tr_loss.item()/self.num_tr_samples:.4f} || val_loss:{val_loss:.4f}{tr_acc_str}{val_acc_str} || peak_mem:{self.max_memory_allocated:.0f}MB || avg_step_time:{self.avg_step_time:.4f}s || eta:{_format_eta(eta_seconds)}")
        # Skip for QALoRA: base frozen and layers wrapped, so the report is always zero.
        if self.args.training_mode != 'QALoRAMeZO':
            self._step_vars['ternary_changes'] = ternary_changes = count_ternary_weight_changes(self.base_model, self.model)
            print(f"  Ternary weight changes: {ternary_changes['percentage_changed']:.2f}% , {ternary_changes['percentage_changed_latent']:.2f}/o of ternary weights, {ternary_changes['num_changed']:,} changed out of {ternary_changes['total_ternary']:,} total ternary weights")
            print(f'scale difference (average across layers): {ternary_changes["scale_diffs_average"]:.2f}%')

        if is_zo_mode(self.args.training_mode):
            self._print_zo_diagnostics()
        if self.args.save_model:
            self._maybe_save_best(val_loss, val_acc, val_metric_name)
        with open(os.path.join(self.args.save_folder, save_file), 'w') as f:
            writer = csv.DictWriter(f, fieldnames=self.results_dict.keys())
            writer.writeheader()
            writer.writerows([{key: values[i] for key, values in self.results_dict.items()} for i in range(len(self.results_dict['epochs']))])
        self.tr_loss = 0.0
        self.num_tr_samples = 0
        self.tr_count = 0
        self.tr_correct = 0

    def _print_zo_diagnostics(self):
        if getattr(self.args, 'log_flip_stats', False):
            self.mezo.log_flip_stats(self.step)
        if self.args.training_mode in ('TerMeZO', 'QZO'):
            print(f"Ternary Flip Fraction: {self.mezo.frac_of_ternary_params:.6f}, Ternary Epsilon: {self.mezo._ternary_epsilon:.6e}")
            if hasattr(self.mezo, '_gamma_debug') and self.mezo._gamma_debug:
                gammas = [v[1] for v in self.mezo._gamma_debug.values()]
                grads  = [v[2] for v in self.mezo._gamma_debug.values()]
                steps  = [v[3] for v in self.mezo._gamma_debug.values()]
                deltas = [v[1] - v[0] for v in self.mezo._gamma_debug.values()]
                print(f"  γ values:  min={min(gammas):.6e} mean={sum(gammas)/len(gammas):.6e} max={max(gammas):.6e}")
                print(f"  γ grads:   min={min(grads):.6e} mean={sum(grads)/len(grads):.6e} max={max(grads):.6e}")
                print(f"  γ steps:   min={min(steps):.6e} mean={sum(steps)/len(steps):.6e} max={max(steps):.6e}")
                print(f"  γ deltas:  min={min(deltas):.6e} mean={sum(deltas)/len(deltas):.6e} max={max(deltas):.6e}")
        print(f"Learning Rate: {self.mezo._get_learning_rate()}, Projected Gradient: {self.mezo.projected_grad:.6f}")

    def _maybe_save_best(self, val_loss, val_acc, val_metric_name):
        # Best ckpt: min val_loss (generation) or max val_acc (classification).
        if self.is_generation_task:
            improved = val_loss < self.best_val_loss
            if improved:
                self.best_val_loss = val_loss
        else:
            improved = val_acc > self.best_acc
            if improved:
                self.best_acc = val_acc
        if improved:
            torch.save(self.model.state_dict(), self._best_ckpt_path())
            self.best_val_step = self.step
            sel = f"val_loss: {val_loss:.4f}" if self.is_generation_task else f"{val_metric_name}: {val_acc:.4f}"
            print(f"Saved best model checkpoint at step {self.step} with {sel}")

    def _release_training_state(self):
        """Free BP gradients and optimizer state before the final test evals. On an 8B model
        the fp32 grads alone are ~33 GB, and with them generation (plus the bf16 eval-weight
        cache) runs out of memory (Qwen3-8B BP-STE on TuluIF). No-op for ZO runs."""
        if self.optimizer is not None:
            self.optimizer.zero_grad(set_to_none=True)
            self.optimizer.state.clear()
        for p in self.model.parameters():
            p.grad = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def evaluate_baseline(self):
        """
        Evaluate the untrained model on the same test metrics as evaluate_test() (generation
        tasks only). Stored on self.baseline_metrics and written to baseline_metric.json.
        """
        if not self.is_generation_task:
            # Classification: candidate-scoring test loss + accuracy, same pass as the final test eval.
            print("===== Pre-training baseline evaluation (untrained base model) =====")
            baseline = self._test_eval_pass(tag="baseline")
            self.baseline_metrics = baseline
            with open(os.path.join(self.args.save_folder, "baseline_metric.json"), 'w') as f:
                json.dump(baseline, f, indent=2)
            return baseline

        print("===== Pre-training baseline evaluation (untrained base model) =====")
        # LM loss only; the task metric comes from the lm-eval pass below.
        test_loss, _ = self.evaluate_generation(
            self.test_dataloader, self.gen_test_samples,
            max_gen_samples=len(self.gen_test_samples), loss_only=True)
        baseline = {"test_loss": test_loss,
                    "num_test_samples": len(self.gen_test_samples)}
        print(f"[baseline] test_loss:{test_loss:.4f}")

        task_metric = self.evaluate_task_accuracy()
        if task_metric is not None:
            key = f"{self.gen_task.lm_eval_task}_{self.gen_task.lm_eval_metric_key}"
            baseline[key] = task_metric
            print(f"[baseline] {key}:{task_metric:.4f}")

        self.baseline_metrics = baseline
        with open(os.path.join(self.args.save_folder, "baseline_metric.json"), 'w') as f:
            json.dump(baseline, f, indent=2)
        return baseline

    def _test_eval_pass(self, tag=None):
        """
        Test-eval the currently loaded weights (LM loss + lm-eval task metric); returns a dict.

        `tag` prefixes log lines; tag=None keeps the untagged format existing log parsing expects.
        """
        prefix = f"[{tag}] " if tag else ""
        if self.is_generation_task:
            # LM loss only; the task metric comes from evaluate_task_accuracy below.
            test_loss, _ = self.evaluate_generation(
                self.test_dataloader, self.gen_test_samples,
                max_gen_samples=len(self.gen_test_samples), loss_only=True)
            test_metric = None
            metric_name = None
            num_test_samples = len(self.gen_test_samples)
        else:
            test_loss, test_metric = self.evaluate(self.test_dataloader)
            metric_name = "test_acc"
            num_test_samples = len(self.test_dataloader.dataset)

        header = f"Final test evaluation [{tag}]" if tag else "Final test evaluation"
        print(f"===== {header} ({num_test_samples} samples) =====")
        results = {"test_loss": test_loss, "num_test_samples": num_test_samples}
        if metric_name is not None:
            results[metric_name] = test_metric
            print(f"{prefix}test_loss:{test_loss:.4f} || {metric_name}:{test_metric:.4f}")
        else:
            print(f"{prefix}test_loss:{test_loss:.4f}")

        if self.is_generation_task:
            task_metric = self.evaluate_task_accuracy(tag=tag)
            if task_metric is not None:
                results[f"{self.gen_task.lm_eval_task}_{self.gen_task.lm_eval_metric_key}"] = task_metric
        return results

    def _print_baseline_delta(self, results, label):
        """Print each test metric as baseline -> value (delta), for --eval_baseline runs."""
        print(f"===== Fine-tuning delta ({label} vs. pre-training baseline) =====")
        for k, v in results.items():
            if k == "num_test_samples" or not isinstance(v, (int, float)):
                continue
            b = self.baseline_metrics.get(k)
            if b is not None:
                print(f"  {k}: {b:.4f} -> {v:.4f} (delta={v - b:+.4f})")

    def _best_ckpt_path(self):
        # Set by main.py (honours --ckpt_dir); fall back for callers that build args elsewhere.
        return getattr(self.args, 'best_ckpt_path', None) or \
            os.path.join(self.args.save_folder, "finetuned_model.pth")

    def evaluate_test(self):
        """
        Final test evaluation (held-out split) of two checkpoints:
          * "final" - last-step weights (in memory; evaluated first so no stash is needed).
          * "best"  - dev-selected checkpoint reloaded from finetuned_model.pth; untagged
                      and top-level in final_test_metric.json.
        Both are reported since dev loss is a weak proxy for the task metric.
        --skip_final_ckpt_eval skips "final". With no best checkpoint, the final weights
        are reported once, untagged.
        """
        best_ckpt = self._best_ckpt_path()
        have_best = bool(self.args.save_model) and os.path.exists(best_ckpt)
        # Only skip the extra pass if best ckpt is exactly the last step.
        best_is_final = have_best and self.best_val_step == self.step
        eval_final = (not getattr(self.args, 'skip_final_ckpt_eval', False)
                      and have_best and not best_is_final)

        final_results = None
        if eval_final:
            print(f"===== Evaluating last-step (final) checkpoint from step {self.step} =====")
            final_results = self._test_eval_pass(tag="final")
            if self.baseline_metrics is not None:
                self._print_baseline_delta(final_results, "final checkpoint")

        if have_best:
            sel_step = f" from step {self.best_val_step}" if self.best_val_step is not None else ""
            print(f"Loading best (dev-selected) checkpoint{sel_step} for final test evaluation...")
            # Via CPU: loading straight to the GPU holds a second full copy of the weights.
            self.model.load_state_dict(torch.load(best_ckpt, map_location="cpu"))
            if best_is_final:
                print("(dev-selected checkpoint is the last-step model; reporting one pass)")

        results = self._test_eval_pass()
        # Without a distinct best ckpt, this pass *is* the final weights.
        if final_results is None and (best_is_final or not have_best):
            final_results = dict(results)
        if self.baseline_metrics is not None:
            self._print_baseline_delta(
                results, "best checkpoint" if have_best else "final checkpoint")
            results["baseline"] = self.baseline_metrics

        # Record the source of top-level numbers; keep last-step numbers alongside.
        results["reported_checkpoint"] = "best_dev" if have_best else "final_step"
        results["best_checkpoint_step"] = self.best_val_step
        results["final_step"] = self.step
        results["final_checkpoint"] = final_results

        with open(os.path.join(self.args.save_folder, "final_test_metric.json"), 'w') as f:
            json.dump(results, f, indent=2)

        if have_best:
            if getattr(self.args, 'keep_checkpoint', False):
                print(f"Kept checkpoint {best_ckpt} (--keep_checkpoint).")
            else:
                os.remove(best_ckpt)
                print(f"Removed checkpoint {best_ckpt} to save disk space.")

    def evaluate_task_accuracy(self, tag=None):
        """
        Run the lm-eval benchmark for this task (gen_task.lm_eval_task / lm_eval_metric_key,
        e.g. GSM8K exact-match, HumanEval pass@1) on the in-memory model, using the custom
        lm_eval_tasks/ configs (comparable with ../test_ternary).

        Returns the metric, or None if no lm_eval_task is configured or --skip_task_eval.
        `tag` prefixes the result line (None = untagged format).
        """
        if getattr(self.args, 'skip_task_eval', False):
            return None
        lm_eval_task = getattr(self.gen_task, 'lm_eval_task', None)
        if lm_eval_task is None:
            print(f"No task-accuracy benchmark configured for '{self.args.task_name}'; skipping "
                  "(test loss/score above still covers this dataset)")
            return None

        from lm_eval import simple_evaluate
        from lm_eval.models.huggingface import HFLM
        from lm_eval.tasks import TaskManager

        requires_code_exec = "humaneval" in lm_eval_task
        if requires_code_exec:
            os.environ["HF_ALLOW_CODE_EVAL"] = "1"

        self.model.eval()
        # Chat-model tasks (e.g. IFEval on Qwen3) set these on the dataset class.
        chat = getattr(self.gen_task, 'lm_eval_apply_chat_template', False)
        hflm_kwargs = dict(getattr(self.gen_task, 'lm_eval_hflm_kwargs', {}) or {})
        lm = HFLM(pretrained=self.model, tokenizer=self.tokenizer,
                  batch_size=getattr(self.args, 'gen_batch_size', self.args.ft_batch_size), **hflm_kwargs)
        task_manager = TaskManager(include_path=LM_EVAL_TASKS_DIR)
        limit = getattr(self.args, 'task_eval_limit', None)
        # Fixed-grid layers: quantize once for the whole eval instead of on every decoding step.
        grid_layers = [m for m in self.model.modules() if isinstance(m, GridQuantLinear)]
        for m in grid_layers:
            m.cache_quantized(torch.bfloat16)
        # log_samples feeds the empty-prediction canary (catches prompt/stop-sequence mismatch).
        # Autocast must wrap simple_evaluate, else ZO runs would benchmark in fp32, not bf16.
        try:
            with self._eval_autocast():
                results = simple_evaluate(model=lm, tasks=[lm_eval_task], limit=limit, task_manager=task_manager,
                                           confirm_run_unsafe_code=requires_code_exec, log_samples=True,
                                           apply_chat_template=chat)
        finally:
            for m in grid_layers:
                m.drop_cache()
        metric_value = results["results"][lm_eval_task][self.gen_task.lm_eval_metric_key]
        prefix = f"[{tag}] " if tag else ""
        print(f"{prefix}{lm_eval_task} {self.gen_task.lm_eval_metric_key}: {metric_value:.4f}")
        # Secondary metrics of the same task (e.g. FinQA strict accuracy / answer-tag rate), log only.
        for k, v in results["results"][lm_eval_task].items():
            if k != self.gen_task.lm_eval_metric_key and "stderr" not in k and isinstance(v, (int, float)):
                print(f"{prefix}{lm_eval_task} {k}: {v:.4f}")
        self._report_task_samples(results, lm_eval_task, tag)
        self.model.train()
        return metric_value

    def _report_task_samples(self, results, lm_eval_task, tag=None, n_preview=2, preview_chars=600):
        """
        Summarise task-eval generations: empty-output counts (canary for prompt/stop-sequence
        mismatch) plus a few raw previews. --log_task_samples dumps all samples to
        task_samples_<task>[_<tag>].json. Best-effort: never raises.
        """
        prefix = f"[{tag}] " if tag else ""
        try:
            samples = (results.get("samples") or {}).get(lm_eval_task) or []
            if not samples:
                return

            def _first(x):
                while isinstance(x, (list, tuple)) and x:
                    x = x[0]
                return x if isinstance(x, str) else ""

            n_empty_gen = sum(1 for s in samples if not _first(s.get("resps")).strip())
            n_empty_filt = sum(1 for s in samples if not _first(s.get("filtered_resps")).strip())
            n = len(samples)
            print(f"{prefix}generation diagnostics: {n} docs | "
                  f"empty raw generations: {n_empty_gen} ({n_empty_gen / n:.1%}) | "
                  f"empty post-filter predictions: {n_empty_filt} ({n_empty_filt / n:.1%})")
            if n_empty_filt > n * 0.5:
                print(f"{prefix}WARNING: >50% of predictions are empty after filtering — the metric "
                      f"above is likely measuring prompt/stop-sequence formatting, not capability. "
                      f"Check doc_to_text and generation_kwargs.until in "
                      f"{os.path.join(LM_EVAL_TASKS_DIR, lm_eval_task + '.yaml')}")

            for s in samples[:n_preview]:
                gen = _first(s.get("resps"))
                print(f"{prefix}  sample doc_id={s.get('doc_id')} raw generation "
                      f"({len(gen)} chars):\n{gen[:preview_chars]!r}")

            if getattr(self.args, 'log_task_samples', False):
                name = f"task_samples_{lm_eval_task}" + (f"_{tag}" if tag else "") + ".json"
                path = os.path.join(self.args.save_folder, name)
                with open(path, 'w') as f:
                    json.dump([{k: v for k, v in s.items() if k != "doc"} for s in samples], f,
                              indent=2, default=str)
                print(f"{prefix}wrote {n} per-doc samples to {path}")
        except Exception as e:  # diagnostics only - never mask a completed eval
            print(f"{prefix}(sample diagnostics unavailable: {type(e).__name__}: {e})")

    def forward(
        self,
        input_ids=None,
        labels=None,
        option_len=None,
        num_options=None,
        generation=False,
        train_mode="zo",
        return_dict=True,        
        **kwargs,
        ):
        """
        Unified forward:
        - generation=True: returns per-token log-probs of the last option_len tokens.
        - num_options given: multiple-choice classification loss.
        - otherwise: standard LM loss.

        Args:
            input_ids: (batch_size, seq_len)
            labels: (batch_size,) or (batch_size, num_options)
            option_len: option-token length per example
            num_options: number of options per example
            train_mode: "zo" (no grad) or anything else (grad)
            return_dict: return CausalLMOutputWithPast
        """
        if generation:
            input_ids = torch.tensor([input_ids]).to(self.model.device)
            with torch.inference_mode():
                self.model.eval()
                logits = self.model(input_ids=input_ids).logits

            labels = input_ids[0, 1:]
            logits = logits[0, :-1]
            log_probs = F.log_softmax(logits, dim=-1)
            selected_log_probs = log_probs[torch.arange(len(labels), device=labels.device), labels]
            return selected_log_probs[-option_len:].cpu().detach()

        if train_mode == "zo":
            with torch.no_grad():
                outputs = self.model(input_ids=input_ids, **kwargs)
        else:
            outputs = self.model(input_ids=input_ids, **kwargs)

        logits = outputs.logits
        loss = None
        selected_logits = None
        if labels is not None:
            # A view, not a copy: with a 152k vocab (Qwen3) a contiguous copy of B x L x V logits
            # costs as much as the logits themselves.
            shift_logits = logits[..., :-1, :]
            shift_labels = input_ids[..., 1:].contiguous().clone()
            
            attention_mask = kwargs.get('attention_mask', None)
            if attention_mask is not None:
                # Prefer the mask: pad_token_id == eos_token_id here, so value-matching
                # would also drop a real trailing EOS after generation answers.
                attention_mask_shifted = attention_mask[..., 1:].contiguous()
                shift_labels[attention_mask_shifted == 0] = -100
            else:
                pad_token_id = getattr(self.tokenizer, 'pad_token_id', None)
                if pad_token_id is None:
                    pad_token_id = getattr(self.tokenizer, 'eos_token_id', 0)
                shift_labels[shift_labels == pad_token_id] = -100

            # Mask non-option tokens
            if option_len is not None:
                for i, length in enumerate(option_len):
                    if length > 0:
                        seq_len = shift_labels.size(1)
                        if length <= seq_len:
                            shift_labels[i, :-length] = -100
                        else:
                            # option longer than sequence: mask everything
                            shift_labels[i, :] = -100

            
            self.loss_fct = CrossEntropyLoss(ignore_index=-100)

            if num_options is not None:
                mask = shift_labels != -100
                
                if not mask.any():
                    # No valid tokens: zero loss
                    loss = torch.tensor(0.0, device=shift_logits.device, requires_grad=True)
                else:
                    shift_labels[~mask] = 0  # safe gather index

                    # Raw logits (not log-probs) of the option tokens
                    selected_logits = torch.gather(shift_logits, -1, shift_labels.unsqueeze(-1)).squeeze(-1)
                    
                    mask_sum = mask.sum(-1)
                    mask_sum = torch.clamp(mask_sum, min=1)
                    # Per-option score = mean logit over option tokens
                    selected_logits = (selected_logits * mask).sum(-1) / mask_sum

                    if any(x != num_options[0] for x in num_options):
                        # Variable #options per example
                        loss, count, start = 0, 0, 0
                        while start < len(num_options):
                            end = start + num_options[start]
                            if end <= len(selected_logits):
                                _logits = selected_logits[start:end].unsqueeze(0)
                                _labels = labels[start:end][0].unsqueeze(0)
                                loss = loss + self.loss_fct(_logits, _labels)
                                count += 1
                            start = end
                        loss = loss / max(count, 1)
                    else:
                        # Fixed #options
                        num_opts = num_options[0]
                        if len(selected_logits) >= num_opts:
                            selected_logits = selected_logits.view(-1, num_opts)
                            labels = labels.view(-1, num_opts)[:, 0]
                            loss = self.loss_fct(selected_logits, labels)
                        else:
                            loss = torch.tensor(0.0, device=shift_logits.device, requires_grad=True)
            else:
                # Same value as CE(ignore_index=-100) over all positions (mean over supervised
                # tokens), but the fp32 log-softmax autocast inserts only sees supervised rows:
                # full-vocab CE at 16 x 1536 tokens x 152k would need ~30 GB on an 8B model.
                valid = shift_labels != -100
                loss = self.loss_fct(shift_logits[valid], shift_labels[valid])

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        output_logits = selected_logits if selected_logits is not None else logits
        return CausalLMOutputWithPast(
            loss=loss, 
            logits=output_logits, 
            past_key_values=outputs.past_key_values
        )

    def evaluate_generation(self, dataloader, samples, max_gen_samples=500, loss_only=False):
        """Generation-task eval: LM loss over `dataloader` + greedy-decode score on up to
        `max_gen_samples` of `samples`. Score is token F1, or exact-match on the extracted
        final number when gen_task.metric_name == "exact_match" (GSM8K CoT).

        loss_only=True skips decoding (task metric comes from lm-eval instead).

        Returns:
            (avg_loss, avg_score), with avg_score None if loss_only.
        """
        score_fn = exact_match if getattr(self.gen_task, 'metric_name', 'f1') == 'exact_match' else token_f1

        self.model.eval()
        template = self.gen_task.get_template()
        pad_id = self.tokenizer.pad_token_id or self.tokenizer.eos_token_id

        # out.loss is mean CE per answer token; weight by answer-token count for a dataset-level mean.
        total_loss = 0.0
        total_answer_tokens = 0
        with torch.no_grad(), self._eval_autocast():
            for inputs in dataloader:
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                out = self.forward(**inputs, return_dict=True)
                if out.loss is not None:
                    n_tokens = inputs['option_len'].sum().item() if 'option_len' in inputs else inputs['input_ids'].shape[0]
                    total_loss += out.loss.item() * n_tokens
                    total_answer_tokens += n_tokens
        avg_loss = total_loss / total_answer_tokens if total_answer_tokens > 0 else 0.0

        if loss_only:
            self.model.train()
            return avg_loss, None

        # Batched left-padded greedy decoding on a subset (full set too slow per interval).
        eval_subset = samples[:max_gen_samples]
        gen_batch_size = getattr(self.args, 'gen_batch_size', self.args.ft_batch_size)
        greedy_config = GenerationConfig(
            do_sample=False,
            max_new_tokens=self.args.max_new_tokens,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=pad_id,
        )
        # Decoder-only batched generation needs left padding; restored afterwards.
        prev_padding_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = 'left'
        total_score = 0.0
        with torch.no_grad(), self._eval_autocast():
            for start in range(0, len(eval_subset), gen_batch_size):
                batch_samples = eval_subset[start:start + gen_batch_size]
                prompts = [template.encode(s).strip() for s in batch_samples]
                encoded = self.tokenizer(prompts, return_tensors='pt', padding=True)
                input_ids = encoded['input_ids'].to(self.device)
                attention_mask = encoded['attention_mask'].to(self.device)
                generated = self.model.generate(
                    input_ids,
                    attention_mask=attention_mask,
                    generation_config=greedy_config,
                )
                # Left padding: shared prompt length across the batch.
                new_tokens = generated[:, input_ids.shape[1]:]
                predictions = self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
                for sample, prediction in zip(batch_samples, predictions):
                    # EOS isn't guaranteed after the answer, so truncate rambling output.
                    if score_fn is exact_match:
                        # Multi-line CoT: cut at next "Instruction:", not first line (keeps "####").
                        prediction = prediction.split("Instruction:")[0].strip()
                    else:
                        # Single-line answer: first line only, matching the training target.
                        prediction = prediction.strip().split('\n')[0].strip()
                    golds = sample.correct_candidate if isinstance(sample.correct_candidate, list) else [sample.correct_candidate]
                    total_score += score_fn(prediction, golds)
        self.tokenizer.padding_side = prev_padding_side

        avg_score = total_score / len(eval_subset) if eval_subset else 0.0
        self.model.train()
        return avg_loss, avg_score

    def evaluate(self, eval_dataloader):
        """Classification eval; returns (avg_loss, accuracy)."""
        total_loss = 0
        total_correct = 0
        total_count = 0
        self.model.eval()
        with torch.no_grad(), self._eval_autocast():
            for inputs in eval_dataloader:
                inputs={k:v.to(self.device) for k, v in inputs.items()}

                out = self.model_forward(inputs)
                if self.args.classifier_head:
                    mask_logits = out.logits  # (batch_size, num_options)
                    # Labels are repeated per option; take one per group
                    batch_size = inputs["labels"].shape[0] // self.args.num_labels
                    labels = inputs["labels"].view(batch_size, self.args.num_labels)[:, 0]
                else:
                    mask_logits = out.logits
                    labels = inputs["labels"]
                    labels = labels.view(-1, mask_logits.shape[1])[:, 0]
                
                loss = out.loss
                total_loss += loss.item() * labels.shape[0]
                predicted_ids = torch.argmax(mask_logits, dim=-1)
                correct = (predicted_ids == labels).sum().item()            
                total_correct += correct
                total_count += labels.shape[0]
                
        avg_loss = total_loss / total_count 
        accuracy = total_correct / total_count
        self.model.train()
        return avg_loss, accuracy
        
    def forward_cls_head(self, input_ids=None, labels=None, train_mode="zo", num_options=None,
                         option_len=None, **kwargs):
        # input_ids: (batch_size * num_options, seq_len); labels, option_len: (batch_size * num_options,)

        if train_mode == "zo":
            with torch.no_grad():
                outputs = self.model(input_ids=input_ids, output_hidden_states=True, **kwargs)
        else:
            outputs = self.model(input_ids=input_ids, output_hidden_states=True, **kwargs)

        # Use the hidden state just BEFORE the option tokens: the label token's own state
        # would let the classifier detect the appended label instead of the context.
        hidden_states = outputs.hidden_states[-1]  # (batch_size * num_options, seq_len, hidden_size)
        if option_len is not None:
            context_hidden = torch.stack([
                hidden_states[i, -(int(option_len[i]) + 1), :]
                for i in range(hidden_states.size(0))
            ])  # (batch_size * num_options, hidden_size)
        else:
            context_hidden = hidden_states[:, -1, :]

        if hasattr(self.model, 'cls_head'):
            all_logits = self.model.cls_head(context_hidden)  # (batch_size * num_options, num_labels)
        else:
            raise AttributeError("Model does not have cls_head")

        # -> (batch_size, num_options, num_labels)
        num_opts = num_options[0].item() if num_options is not None and len(num_options) > 0 else self.args.num_labels
        batch_size = all_logits.shape[0] // num_opts
        all_logits = all_logits.view(batch_size, num_opts, self.args.num_labels)

        # Diagonal: score of label i for option i
        option_logits = torch.stack([all_logits[i, j, j] for i in range(batch_size) for j in range(num_opts)])
        option_logits = option_logits.view(batch_size, num_opts)  # (batch_size, num_options)

        loss = None
        if labels is not None:
            labels = labels.view(batch_size, num_opts)[:, 0]  # (batch_size,)
            loss = self.loss_fct(option_logits, labels)

        return CausalLMOutputWithPast(
            loss=loss,
            logits=option_logits,
            past_key_values=outputs.past_key_values
        )
