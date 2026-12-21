from termezo.quant.layers import BITNET_LAYER_TYPES

# Ternary layers only: GridQuantLinear is not counted in this report.
_TERNARY_LAYER_TYPES = BITNET_LAYER_TYPES


def weight_quant(weight):
    """Ternarize weights to {-1, 0, +1} with BitNet absmean scaling.

    Returns:
        (quantized weight, scale)
    """
    dtype = weight.dtype
    weight = weight.float()
    scale = 1.0 / weight.abs().mean().clamp_(min=1e-5)
    weight = (weight * scale).round().clamp(-1, 1)
    return weight.to(dtype), scale


def count_ternary_weight_changes(ref_model, model):
    """Compare ternary-layer weights of `model` against `ref_model` (on CPU).

    Returns:
        dict with percentage_changed, num_changed, total_ternary,
        percentage_changed_latent, per_layer_stats, scale_diffs_average.
    """
    
    total_ternary_weights = 0
    total_changed_weights = 0
    total_changed_latent = 0    
    scale_diffs_average = 0.0
    per_layer_stats = {}
    
    ref_modules = dict(ref_model.named_modules())
    model_modules = dict(model.named_modules())
    
    for name, ref_module in ref_modules.items():
        if isinstance(ref_module, _TERNARY_LAYER_TYPES):
            if name not in model_modules:
                print(f"Warning: Module {name} not found in comparison model")
                continue
                
            comp_module = model_modules[name]
            
            if not isinstance(comp_module, _TERNARY_LAYER_TYPES):
                print(f"Warning: Module {name} is not a ternary layer in comparison model")
                continue
            
            # ref_model is always on CPU
            comp_w = comp_module.weight.data.cpu()

            changed_latent = (ref_module.weight.data != comp_w).sum().item()
            total_changed_latent += changed_latent

            ref_weights, ref_scale = weight_quant(ref_module.weight.data)
            comp_weights, comp_scale = weight_quant(comp_w)
            
            if ref_weights.shape != comp_weights.shape:
                print(f"Warning: Shape mismatch in {name}: {ref_weights.shape} vs {comp_weights.shape}")
                continue
            
            num_weights = ref_weights.numel()
            changed = (ref_weights != comp_weights).sum().item()
            
            total_ternary_weights += num_weights
            total_changed_weights += changed

            scale_diff_percentage = abs(ref_scale - comp_scale) / ref_scale * 100 if ref_scale != 0 else 0
            scale_diffs_average += scale_diff_percentage / len(ref_modules)


            
            per_layer_stats[name] = {
                'total': num_weights,
                'changed': changed,
                'percentage': (changed / num_weights * 100) if num_weights > 0 else 0.0,
                'scale_diff_percentage': scale_diff_percentage
            }
    
    percentage_changed = (total_changed_weights / total_ternary_weights * 100) if total_ternary_weights > 0 else 0.0
    percentage_changed_latent = (total_changed_latent / total_ternary_weights * 100) if total_ternary_weights > 0 else 0.0
    return {
        'percentage_changed': percentage_changed,
        'num_changed': total_changed_weights,
        'total_ternary': total_ternary_weights,
        'percentage_changed_latent': percentage_changed_latent,
        'per_layer_stats': per_layer_stats,
        'scale_diffs_average': scale_diffs_average
    }
