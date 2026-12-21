"""
FIM-MeZO — extreme-sparsity MeZO with a Fisher-information mask.

Baseline for terMeZO (`TerMeZO`). Both perturb/update a small fixed subset of
ternary latent weights; only the selection differs:

  • terMeZO   : weights closest to the quantization boundary (P∪Q).
  • FIM-MeZO  : weights with largest Σ grad² over a few backward passes on
                WikiText-2-raw, before fine-tuning.

Otherwise plain MeZO: FP params stay dense, budget = `weight_fraction`,
symmetric two-sided perturbation. terMeZO's default (joint) mode is also
symmetric, so defaults give a clean selection-rule ablation; its legacy
`sequential_ternary_perturbation: true` path is not comparable.

Flip counts: P∪Q is within ~ε of the boundary so ~half flips almost at once;
Fisher-selected weights flip far less. Flip count reflects the selection rule,
not task progress.

Opt-in `lm_head_structured: true` freezes embeddings and applies the same
Fisher top-`weight_fraction` mask to lm_head.weight (see _structured_lm_head).

Mask: `param.mezo_active_idx` (flat int32), cached on-device as
`param._mezo_active_idx_dev` (int64), same convention as TerMeZO.
"""

import torch

from termezo.optim.lm_head_selection import setup_structured_selection
from termezo.optim.mezo import MeZO
from termezo.optim.perturbation import sample_z
from termezo.quant.layers import ternary_param_names


def _pack_ids_to_batches(ids, block_size, batch_size):
    """Pack token ids into CPU {input_ids, attention_mask} batches of shape (batch_size, block_size)."""
    if len(ids) < block_size:
        raise RuntimeError(f"corpus yielded only {len(ids)} tokens (< block_size "
                           f"{block_size}) — cannot build a Fisher batch.")
    n = len(ids) // block_size
    blocks = torch.tensor(ids[:n * block_size], dtype=torch.long).view(n, block_size)
    batches = []
    for i in range(0, n, batch_size):
        chunk = blocks[i:i + batch_size]
        batches.append({"input_ids": chunk, "attention_mask": torch.ones_like(chunk)})
    return n, batches


def _wikitext_fisher_batches(tokenizer, block_size, batch_size, n_blocks,
                             dataset_path="Salesforce/wikitext",
                             dataset_cfg="wikitext-2-raw-v1", split="train"):
    """Return CPU batches of contiguous WikiText tokens (see _pack_ids_to_batches)."""
    from datasets import load_dataset
    need = n_blocks * block_size
    ds = load_dataset(dataset_path, dataset_cfg, split=split)
    ids = []
    for row in ds:
        text = row["text"]
        if not text:
            continue
        ids.extend(tokenizer(text, add_special_tokens=False)["input_ids"])
        if len(ids) >= need:
            break
    n, batches = _pack_ids_to_batches(ids, block_size, batch_size)
    print(f"[FIM-MeZO] WikiText corpus: {n} blocks × {block_size} tok "
          f"→ {len(batches)} batches (bs={batch_size})")
    return batches


def _accumulate_fisher(model, ternary_params: dict, batches, n_steps: int, device: str):
    """Accumulate Σ grad² over up to n_steps causal-LM backward passes (no weight
    update). Returns {name: fisher_tensor}."""
    saved = {n: p.requires_grad for n, p in model.named_parameters()}
    for p in model.parameters():
        p.requires_grad_(False)
    for p in ternary_params.values():
        p.requires_grad_(True)

    fisher = {n: torch.zeros_like(p.data, dtype=torch.float32) for n, p in ternary_params.items()}
    model.train()

    autocast = None
    if str(device).startswith("cuda"):
        autocast = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)

    n_run = min(n_steps, len(batches))
    print(f"[FIM-MeZO] accumulating Fisher over {n_run} backward passes …")
    for step in range(n_run):
        batch = batches[step]
        input_ids = batch["input_ids"].to(device)
        attn = batch["attention_mask"].to(device)
        ctx = autocast if autocast is not None else torch.enable_grad()
        with ctx:
            out = model(input_ids=input_ids, attention_mask=attn, labels=input_ids.clone())
            loss = out.loss
        loss.backward()
        for n, p in ternary_params.items():
            if p.grad is not None:
                # nan_to_num: a NaN would poison the score and fail every comparison later.
                fisher[n].add_(torch.nan_to_num(p.grad.float()).pow(2))
                p.grad = None
        if (step + 1) % max(1, n_run // 10) == 0:
            print(f"[FIM-MeZO] Fisher step {step + 1}/{n_run}  loss={loss.item():.4f}")

    model.eval()
    for n, p in model.named_parameters():
        p.requires_grad_(saved.get(n, False))
    return fisher


def compute_fisher_indices(named_params, ternary_param_names, k_global, fisher):
    """Store global top-k_global Fisher coordinates as param.mezo_active_idx
    (flat int32, CPU). Returns the fraction of ternary weights selected."""
    items = [(n, p) for n, p in named_params.items() if n in ternary_param_names]
    if not items:
        return 0.0

    total = sum(p.data.numel() for _, p in items)
    if k_global <= 0:
        for _, p in items:
            p.mezo_active_idx = torch.tensor([], dtype=torch.int32)
        return 0.0
    k_global = min(k_global, total)

    # Global k-th largest score as threshold. Don't use torch.kthvalue: its CUDA
    # kernel silently returns 0.0 for numel > 2**31 (Falcon-E-3B is 2.9e9).
    flat_all = torch.cat([fisher[n].view(-1) for n, _ in items])
    thresh = torch.topk(flat_all, k_global, largest=True, sorted=False).values.min()
    del flat_all

    sel = 0
    for n, p in items:
        idx = (fisher[n].view(-1) >= thresh).nonzero(as_tuple=True)[0].to(torch.int32)
        p.mezo_active_idx = idx.cpu()
        sel += idx.numel()

    # Ties at thresh can overshoot k_global; warn.
    if sel > 1.05 * k_global:
        print(f"[FIM-MeZO] WARNING: selected {sel:,} coordinates for a budget of "
              f"{k_global:,} ({sel / k_global:.2f}x) — Fisher scores are heavily "
              f"tied at thresh={thresh:.3e}.")
    return sel / total if total > 0 else 0.0


class FIMMeZO(MeZO):
    """MeZO on a fixed Fisher-selected subset of ternary weights. See module docstring."""

    def __init__(self, model, tokenizer, config, rademacher=True):
        super().__init__(model, tokenizer, config, rademacher)

        self._ternary_param_names = ternary_param_names(model)

        fraction = getattr(config, 'weight_fraction', None)
        if fraction is None:
            fraction = 0.001  # 0.1% of ternary weights

        self._structured_lm_head(model, config, fraction)

        # Built after _structured_lm_head, which may drop the embedding.
        ternary_params = {n: p for n, p in self.mezo_named_parameters_to_optim.items()
                          if n in self._ternary_param_names}
        n_ternary = sum(p.data.numel() for p in ternary_params.values())
        k_global = max(1, int(n_ternary * float(fraction)))

        n_steps    = int(getattr(config, 'fisher_warmup_steps', 100))
        block_size = int(getattr(config, 'fisher_block_size', 512))
        batch_size = int(getattr(config, 'fisher_batch_size', getattr(config, 'ft_batch_size', 8)))

        print(f"[FIM-MeZO] ternary weights={n_ternary:,}  target k={k_global:,} "
              f"({100.0 * k_global / max(1, n_ternary):.3f}%)")

        batches = _wikitext_fisher_batches(
            tokenizer, block_size=block_size, batch_size=batch_size,
            n_blocks=max(1, n_steps * batch_size))
        fisher = _accumulate_fisher(model, ternary_params, batches, n_steps, self.device)
        del batches
        self.frac_of_ternary_params = compute_fisher_indices(
            self.mezo_named_parameters_to_optim, self._ternary_param_names, k_global, fisher)
        del fisher
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"[FIM-MeZO] selected {self.frac_of_ternary_params * 100:.3f}% of ternary "
              f"weights by Fisher information")

        self._move_active_idx_to_device()

    def _structured_lm_head(self, model, config, fraction):
        """Opt-in (`lm_head_structured: true`): untie lm_head from embeddings,
        freeze embeddings, and train only the top-`fraction` lm_head coordinates
        by task-text Fisher score.

        The explicit insert of lm_head.weight into mezo_named_parameters_to_optim
        is required: the dict was built while lm_head was tied (deduplicated),
        and untying creates a new Parameter. Without it the mask is never used
        (as in GLUE terMeZO runs before commit 725068b).

        Gated on its own key, not `last_layer_warmup` (which adds AdamW + BP warmup).
        """
        self._lm_head_active_count = 0
        if not getattr(config, 'lm_head_structured', False):
            return

        task_batches = getattr(config, 'warmup_batches', None)
        if task_batches is None:
            print("[FIM-MeZO] lm_head_structured set but warmup_batches is missing — "
                  "skipping lm_head Fisher calibration and embedding freeze")
            return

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

        lm_head_w = model.lm_head.weight
        name = 'lm_head.weight'
        if name in self._ternary_param_names:
            raise RuntimeError(
                f"{name} is a ternary layer on this model — the ternary Fisher pass "
                "would overwrite its mezo_active_idx. lm_head_structured assumes a "
                "full-precision head; drop the key for this model.")
        self.mezo_named_parameters_to_optim[name] = lm_head_w

        # Rebuild eps_scales: zip() with a stale, shorter list would silently drop lm_head.
        self.eps_scales = [1.0 for _ in self.mezo_named_parameters_to_optim]

        # Count active coordinates, not full numel.
        n_fp = sum(getattr(p, 'mezo_active_idx', p.data.view(-1)).numel()
                   for n, p in self.mezo_named_parameters_to_optim.items()
                   if n not in self._ternary_param_names)
        print(f"[FIM-MeZO] lm_head: {self._lm_head_active_count:,} / {lm_head_w.numel():,} "
              f"coordinates trainable ({100.0 * self._lm_head_active_count / lm_head_w.numel():.2f}%), "
              f"embeddings frozen. FP trainable (norms + lm_head mask): {n_fp:,} params "
              f"across {len(self.eps_scales)} tensors")

    def _move_active_idx_to_device(self):
        """Cache each masked param's active index on-device as int64.

        Keyed on mezo_active_idx, not ternary-ness, so a masked lm_head is included.
        """
        for name, param in self.mezo_named_parameters_to_optim.items():
            if hasattr(param, 'mezo_active_idx'):
                param._mezo_active_idx_dev = param.mezo_active_idx.to(param.data.device).long()

    def _gen_z(self, n, param, generator):
        return sample_z((n,), generator, param.data.device, param.data.dtype, self.rademacher)

    def _iter_z(self, param, generator):
        """Return (idx, z): z over active coordinates if masked, else full tensor (idx=None)."""
        idx = getattr(param, '_mezo_active_idx_dev', None)
        if idx is not None:
            return idx, self._gen_z(idx.numel(), param, generator)
        return None, self._gen_z(param.data.numel(), param, generator)

    def zo_perturb_parameters(self, scaling_factor=1):
        first_param = next(iter(self.mezo_named_parameters_to_optim.values()))
        g = torch.Generator(device=first_param.data.device)
        g.manual_seed(self.zo_random_seed)
        for eps_scale, (name, param) in zip(self.eps_scales, self.mezo_named_parameters_to_optim.items()):
            idx, z = self._iter_z(param, g)
            alpha = scaling_factor * self.epsilon * eps_scale
            if idx is not None:
                param.data.view(-1).index_add_(0, idx, z.to(param.data.dtype) * alpha)
            else:
                param.data.add_(z.view_as(param.data), alpha=alpha)

    def compute_grads(self):
        N  = self.args.num_perturb
        lr = self._get_learning_rate()

        first_param = next(iter(self.mezo_named_parameters_to_optim.values()))
        dev = first_param.data.device

        accums = {}
        for name, param in self.mezo_named_parameters_to_optim.items():
            idx = getattr(param, '_mezo_active_idx_dev', None)
            size = idx.numel() if idx is not None else param.data.numel()
            accums[name] = (idx, torch.zeros(size, dtype=torch.float32, device=param.data.device))

        for n in range(N):
            g = torch.Generator(device=dev)
            g.manual_seed(self.random_seed_list[n])
            for eps_scale, (name, param) in zip(self.eps_scales, self.mezo_named_parameters_to_optim.items()):
                idx, accum = accums[name]
                z = self._gen_z(accum.numel(), param, g)
                accum.add_(z.to(torch.float32), alpha=self.projected_grad_list[n] / N)

        for eps_scale, (name, param) in zip(self.eps_scales, self.mezo_named_parameters_to_optim.items()):
            idx, accum = accums[name]
            if idx is not None:
                param.data.view(-1).index_add_(0, idx, (accum * (-lr / eps_scale)).to(param.data.dtype))
            else:
                param.data.add_(accum.view_as(param.data).to(param.data.dtype), alpha=-lr / eps_scale)

        if self.global_step % self.args.eval_interval == 0:
            print(f'Step {self.global_step}: Projected grads: {self.projected_grad_list}', 'lr', lr)
