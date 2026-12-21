"""lm_head structuring for TerMeZO / FIM-MeZO: untie, freeze embeddings, Fisher top-r head mask."""

import torch

from termezo.models.heads import untie_lm_head


def _embedding_param_names(model) -> set:
    """Return fully-qualified parameter names for every nn.Embedding in the model."""
    names = set()
    for mod_name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Embedding):
            for pname, _ in mod.named_parameters(recurse=False):
                names.add(f"{mod_name}.{pname}" if mod_name else pname)
    return names


def _calibrate_lm_head_fisher(model, batches, n_steps: int, device: str) -> torch.Tensor:
    """Accumulate Fisher (sum of grad²) for lm_head.weight over n_steps backward passes.

    Only lm_head.weight requires grad during calibration.
    Returns a float32 CPU tensor shaped like lm_head.weight.
    """
    lm_head = getattr(model, 'lm_head', None)
    if lm_head is None or not hasattr(lm_head, 'weight'):
        raise ValueError("Model has no lm_head.weight — cannot calibrate Fisher.")

    saved_requires_grad = {n: p.requires_grad for n, p in model.named_parameters()}
    for p in model.parameters():
        p.requires_grad_(False)
    lm_head.weight.requires_grad_(True)

    fisher = torch.zeros_like(lm_head.weight.data, dtype=torch.float32, device='cpu')
    model.train()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    print(f"[lm_head Fisher warmup] starting — {n_steps} SGD steps, "
          f"lm_head.weight shape {list(lm_head.weight.shape)}")
    for step, batch in enumerate(batches):
        if step >= n_steps:
            break
        batch = {k: v.to(device) if hasattr(v, 'to') else v for k, v in batch.items()}
        # Causal-LM loss on input_ids: classification labels are scalars the LM head can't consume.
        input_ids = batch['input_ids']
        lm_batch  = {k: batch[k] for k in ('input_ids', 'attention_mask') if k in batch}
        lm_batch['labels'] = input_ids.clone()
        outputs = model(**lm_batch)
        loss    = outputs.loss
        loss.backward()
        if lm_head.weight.grad is not None:
            fisher.add_(lm_head.weight.grad.float().cpu().pow(2))
            lm_head.weight.grad = None
        if (step + 1) % max(1, n_steps // 10) == 0:
            mem_str = ""
            if torch.cuda.is_available():
                peak_mb = torch.cuda.max_memory_allocated() / 1024 ** 2
                mem_str = f"  peak_mem={peak_mb:.0f}MB"
            print(f"[lm_head Fisher warmup] step {step + 1}/{n_steps}  "
                  f"loss={loss.item():.4f}{mem_str}")
    peak_mb = torch.cuda.max_memory_allocated() / 1024 ** 2 if torch.cuda.is_available() else 0
    print(f"[lm_head Fisher warmup] done — peak GPU memory: {peak_mb:.0f} MB")

    for n, p in model.named_parameters():
        p.requires_grad_(saved_requires_grad.get(n, False))

    return fisher  # [vocab_size, hidden_dim], CPU float32


def _build_lm_head_active_idx(lm_head_weight: torch.nn.Parameter,
                               fisher: torch.Tensor,
                               lm_head_r: float):
    """Select the top-r fraction of lm_head scalars by Fisher; store as .mezo_active_idx (int32, CPU).

    Returns (active_idx, n_active).
    """
    flat = fisher.view(-1)
    k    = max(1, int(flat.numel() * lm_head_r))
    idx  = torch.topk(flat, k, largest=True, sorted=False).indices.int().cpu()
    lm_head_weight.mezo_active_idx = idx
    return idx, k


def setup_structured_selection(
    model,
    mezo_named_params: dict,
    ternary_param_names: set,
    task_batches,
    lm_head_r: float,
    n_warmup_steps: int = 100,
    freeze_embeddings: bool = True,
    device: str = 'cuda',
) -> tuple:
    """One-shot structured selection for TerMeZO; call before _save_thresholds / compute_pq_indices.

    Unties lm_head from embed_tokens if tied, drops embeddings from mezo_named_params,
    calibrates lm_head Fisher, and stores the top-lm_head_r mask as lm_head.weight.mezo_active_idx.

    Returns (lm_head_active_idx: int32 CPU flat indices, n_lm_head_active: int).
    """
    
    lm_head = getattr(model, 'lm_head', None)
    embed   = getattr(getattr(model, 'model', model), 'embed_tokens', None)
    if (lm_head is not None and embed is not None
            and hasattr(lm_head, 'weight') and hasattr(embed, 'weight')
            and lm_head.weight.data_ptr() == embed.weight.data_ptr()):
        untie_lm_head(model)
        print("[structured_selection] lm_head untied from embed_tokens")
    else:
        print("[structured_selection] lm_head already untied (or no embed_tokens found)")

   
    if freeze_embeddings:
        emb_names = _embedding_param_names(model)
        removed   = [n for n in emb_names if n in mezo_named_params]
        for n in removed:
            del mezo_named_params[n]
        print(f"[structured_selection] Froze {len(removed)} embedding param(s): {removed}")

   
    print(f"[structured_selection] Calibrating lm_head Fisher over "
          f"{n_warmup_steps} SGD steps …")
    fisher = _calibrate_lm_head_fisher(model, task_batches, n_warmup_steps, device)

    
    lm_head_w = model.lm_head.weight
    idx, n_active = _build_lm_head_active_idx(lm_head_w, fisher, lm_head_r)
    print(f"[structured_selection] lm_head active: {n_active:,} / {lm_head_w.numel():,} "
          f"({100.0 * n_active / lm_head_w.numel():.2f}%)")

    return idx, n_active
