from transformers.integrations.bitnet import AutoBitLinear

from termezo.quant.bitnet_patches import ONEBITLLMS_AVAILABLE, FalconBitNetLinear, apply_forward_patches
from termezo.quant.grid_quant import GridQuantLinear

# Patch the BitNet forwards as soon as the layer types are imported.
apply_forward_patches()

# BitNet (AutoBitLinear) and Falcon Edge (FalconBitNetLinear) ternary layers.
BITNET_LAYER_TYPES = ((AutoBitLinear, FalconBitNetLinear) if ONEBITLLMS_AVAILABLE and FalconBitNetLinear is not None
                      else (AutoBitLinear,))

# Plus fixed group-wise integer grids (GridQuantLinear, e.g. GPTQ INT4). All are "quantized latent"
# layers to TerMeZO; only the boundary geometry differs (see quant/boundary.py).
TERNARY_LAYER_TYPES = BITNET_LAYER_TYPES + (GridQuantLinear,)


def ternary_param_names(model):
    return {f"{mod_name}.weight" for mod_name, mod in model.named_modules()
            if isinstance(mod, TERNARY_LAYER_TYPES)}
