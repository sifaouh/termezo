from termezo.quant.layers import TERNARY_LAYER_TYPES


def freeze_embeddings(model):
    print("Freezing embedding layer...")
    for name, param in model.named_parameters():
        if 'embed' in name:
            param.requires_grad = False


def freeze_ternary_layers(model):
    frozen = 0
    for m in model.modules():
        if isinstance(m, TERNARY_LAYER_TYPES) and hasattr(m, 'weight'):
            m.weight.requires_grad = False
            frozen += 1
    print(f"Froze {frozen} BitNetLinear layers — training non-ternary params only")


def freeze_fp_params(model):
    ternary_ids = {id(m.weight) for m in model.modules()
                   if isinstance(m, TERNARY_LAYER_TYPES) and hasattr(m, 'weight')}
    n_frozen = 0
    for p in model.parameters():
        if id(p) not in ternary_ids and p.requires_grad:
            p.requires_grad = False
            n_frozen += p.numel()
    print(f"Froze {n_frozen:,} full-precision params — training ternary latents only")
