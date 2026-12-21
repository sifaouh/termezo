import torch
import torch.nn.functional as F
from transformers.integrations.bitnet import AutoBitLinear, WeightQuant, ActQuant

try:
    from onebitllms.layers import BitNetLinear as FalconBitNetLinear
    from onebitllms.kernels import activation_quant_triton, weight_quant_triton
    ONEBITLLMS_AVAILABLE = True
except ImportError:
    ONEBITLLMS_AVAILABLE = False
    FalconBitNetLinear = None


def _patched_forward(self, input):
    if self.rms_norm is not None:
        input = self.rms_norm(input)
    if self.online_quant:
        weight = WeightQuant.apply(self.weight)
    else:
        weight = self.weight          # optimizer writes quantized values directly
    input = ActQuant.apply(input)
    output = F.linear(input, weight, self.bias)
    if not self.online_quant:
        output = output * self.weight_scale
    return output


def _falcon_patched_forward(self, x: torch.Tensor):
    w = self.weight
    with torch.cuda.device(w.device):
        x_quant = x + (activation_quant_triton(x) - x).detach()
        w_quant = w + (weight_quant_triton(w) - w).detach()
        y = F.linear(x_quant, w_quant, bias=self.bias)
    return y


def apply_forward_patches():
    """Swap in the forwards above for every AutoBitLinear / FalconBitNetLinear instance."""
    AutoBitLinear.forward = _patched_forward
    if ONEBITLLMS_AVAILABLE:
        FalconBitNetLinear.forward = _falcon_patched_forward
