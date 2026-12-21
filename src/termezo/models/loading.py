"""Model + tokenizer loading: Falcon Edge, BitNet, GPTQ grid artifacts, Llama / Qwen."""

from transformers import AutoTokenizer, AutoConfig, AutoModelForCausalLM
from transformers.models.bitnet.modeling_bitnet import BitNetForCausalLM

try:
    from onebitllms import replace_linear_with_bitnet_linear
    from onebitllms.layers import BitNetLinear as FalconBitNetLinear
    _ONEBITLLMS_AVAILABLE = True
except ImportError:
    _ONEBITLLMS_AVAILABLE = False
    FalconBitNetLinear = None

from termezo.models.heads import untie_lm_head
from termezo.models.precision import DTYPE_MAP, resolve_load_dtype


def _patch_llama_config(cfg):
    cfg.attention_dropout = getattr(cfg, "attention_dropout", 0.0)
    cfg.attention_bias    = getattr(cfg, "attention_bias",    False)

def _patch_qwen2_config(cfg):
    cfg.attention_dropout  = getattr(cfg, "attention_dropout",  0.0)
    cfg.use_sliding_window = getattr(cfg, "use_sliding_window", False)

_MODEL_REGISTRY = {
    "llama": (AutoModelForCausalLM, _patch_llama_config),
    "qwen2": (AutoModelForCausalLM, _patch_qwen2_config),
    "qwen3": (AutoModelForCausalLM, lambda cfg: None),
}

SUPPORTED_MODEL_TYPES = list(_MODEL_REGISTRY.keys())


def _detect_model_type(model_config) -> str:
    raw = getattr(model_config, "model_type", "").lower()
    if "llama" in raw:
        return "llama"
    if "qwen2" in raw:
        return "qwen2"
    if "qwen3" in raw:
        return "qwen3"
    raise ValueError(
        f"Cannot auto-detect model type from config.model_type='{raw}'. "
        f"Pass `model_type` explicitly. Supported: {SUPPORTED_MODEL_TYPES}"
    )


def _is_falcon_edge_model(model_id: str) -> bool:
    return "falcon-e" in model_id.lower()


def _load_falcon_edge(config) -> tuple:
    """Load a prequantized Falcon Edge model via onebitllms.

    nn.Linear layers are replaced by BitNetLinear (latent weights + online STE
    ternary quantization), matching the BitNet fine-tuning setup.

    Args:
        config: needs model_id, device; optional falcon_edge_revision
                (default "prequantized"), weight_precision, untie_lm_head.

    Returns:
        (model, tokenizer, model_config)
    """
    if not _ONEBITLLMS_AVAILABLE:
        raise ImportError(
            "onebitllms is required to load Falcon Edge models. "
            "Install it with: pip install onebitllms"
        )

    model_id = config.model_id
    revision = getattr(config, "falcon_edge_revision", "prequantized")

    torch_dtype = resolve_load_dtype(config, "bfloat16")

    print(f"Loading Falcon Edge model '{model_id}' (revision='{revision}', dtype={torch_dtype})")

    model_config = AutoConfig.from_pretrained(model_id, revision=revision)

    if getattr(config, "untie_lm_head", False):
        model_config.tie_word_embeddings = False

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        config=model_config,
        revision=revision,
        torch_dtype=torch_dtype,
        device_map={"": "cuda"},
        attn_implementation="sdpa",
    )

    # nn.Linear (except lm_head) -> BitNetLinear
    model = replace_linear_with_bitnet_linear(model)
    print("Replaced nn.Linear -> BitNetLinear (onebitllms) in Falcon Edge model")

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, use_fast=True)
    model.config.pad_token_id = model.config.eos_token_id
    tokenizer.pad_token = tokenizer.eos_token

    if getattr(config, "untie_lm_head", False):
        untie_lm_head(model)

    return model, tokenizer, model_config


def load_model_and_tokenizer(config, model_type: str = None) -> tuple:
    """Load a causal LM and its tokenizer (Falcon Edge, BitNet, Llama or Qwen2).

    Args:
        config:     needs model_id, device.
        model_type: 'llama' or 'qwen2'; auto-detected if None.

    Returns:
        (model, tokenizer, model_config)
    """
    if _is_falcon_edge_model(config.model_id):
        return _load_falcon_edge(config)

    from termezo.quant.grid_quant import is_quantized_artifact, load_quantized_model
    if is_quantized_artifact(config.model_id):
        # Fixed-grid quantized model (quant/gptq_latent.py): GridQuantLinear latents, ZO keeps fp32.
        model, tokenizer, _ = load_quantized_model(config.model_id, dtype=resolve_load_dtype(config, "float32"),
                                                   device=getattr(config, "device", "cuda"))
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.pad_token_id
        return model, tokenizer, model.config

    if "bitnet" in config.model_id.lower():
        model_config = AutoConfig.from_pretrained(config.model_id)
        # Fix missing config attributes after FLA installation
        model_config.attention_dropout = getattr(model_config, "attention_dropout", 0.0)
        model_config.attention_bias = getattr(model_config, "attention_bias", False)
        if config.untie_lm_head:
            model_config.tie_word_embeddings = False
        
        # bf16 default for BitNet; ZO keeps float32 latents (see resolve_load_dtype).
        torch_dtype = resolve_load_dtype(config, "bfloat16")

        model = BitNetForCausalLM.from_pretrained(
            config.model_id,
            config=model_config,
            torch_dtype=torch_dtype,
            device_map="auto"
        )
        tokenizer = AutoTokenizer.from_pretrained(config.model_id, use_fast=True)
        model.config.pad_token_id = model.config.eos_token_id
        tokenizer.pad_token = tokenizer.eos_token

        if config.untie_lm_head:
            untie_lm_head(model)

        return model, tokenizer, model_config
    

    model_id = config.model_id
    model_config = AutoConfig.from_pretrained(model_id)
    if model_type is None:
        model_type = _detect_model_type(model_config)
    else:
        model_type = model_type.lower()
        if model_type not in _MODEL_REGISTRY:
            raise ValueError(
                f"Unsupported model_type='{model_type}'. "
                f"Choose from: {SUPPORTED_MODEL_TYPES}"
            )

    model_cls, patch_cfg = _MODEL_REGISTRY[model_type]
    patch_cfg(model_config)
    if getattr(config, 'untie_lm_head', False):
        model_config.tie_word_embeddings = False

    print(f"Loading '{model_id}' as model_type='{model_type}'")

    dtype = getattr(config, "weight_precision", "float32")
    if dtype not in DTYPE_MAP:
        raise ValueError(
            f"Unsupported weight_precision='{dtype}'. "
            "Choose from: float32, float16, bfloat16."
        )
    # ZO keeps float32 latents (see resolve_load_dtype).
    torch_dtype = resolve_load_dtype(config, "float32")

    model = model_cls.from_pretrained(
        model_id,
        config=model_config,
        torch_dtype=torch_dtype,
        device_map="auto",
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    model.to(config.device)

    if getattr(config, 'untie_lm_head', False):
        untie_lm_head(model)

    return model, tokenizer, model_config