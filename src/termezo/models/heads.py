import torch
import torch.nn as nn


def untie_lm_head(model):
    """Copy embed_tokens weights into an independent lm_head.weight Parameter.

    Any lm_head.bias is zeroed (not dropped) to keep the forward signature.
    """
    embed_weight = model.model.embed_tokens.weight.detach().clone()
    model.lm_head.weight = torch.nn.Parameter(embed_weight)
    if model.lm_head.bias is not None:
        model.lm_head.bias = torch.nn.Parameter(
            torch.zeros_like(model.lm_head.bias)
        )


def collect_last_layer_params(model):
    """Return (params, names) for lm_head / cls_head.

    Uses direct module access: named_parameters() skips a tied lm_head.weight.
    """
    params, names = [], []
    for head_name in ('lm_head', 'cls_head'):
        head_module = getattr(model, head_name, None)
        if head_module is not None:
            for pname, param in head_module.named_parameters():
                params.append(param)
                names.append(f"{head_name}.{pname}")
    return params, names


def cls_head_prepare_model(config, model):
    if hasattr(model, 'lm_head'):
        for param in model.lm_head.parameters():
            param.requires_grad = False
    
    if hasattr(model.lm_head, 'decoder'):
        has_bias = model.model.lm_head.decoder.bias is not None
    else:
        has_bias = hasattr(model.model.embed_tokens, 'bias') and model.model.embed_tokens.bias is not None

    model.cls_head = nn.Linear(model.config.hidden_size, config.num_labels, bias=has_bias)
    
    model.lm_head = nn.Identity().to(model.device)  # remove lm_head to save memory
    for param in model.cls_head.parameters():
        param.requires_grad = True
    return model
