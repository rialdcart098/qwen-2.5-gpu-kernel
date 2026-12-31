import torch
import pytest
from quant.kernels import int8_dequant
from quant.utils import load_model, distinct_layer_shapes
from quant.quantize import quantize, dequantize

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA needed for triton")
@pytest.mark.parametrize("layer_shape", distinct_layer_shapes(load_model("Qwen/Qwen2.5-0.5B", device="auto")).keys())
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_dequant_kernel(group_size, layer_shape):
    w = torch.randn(layer_shape, device="cuda", dtype=torch.float16)
    w_q, scale = quantize(w, group_size=group_size)
    x = torch.randn((w.shape[1],), device=w.device, dtype=torch.float16)
    dequant_torch = dequantize(w_q, scale.to(torch.float16)) @ x
    dequant_triton = int8_dequant(x, scale, w_q, group_size=group_size)
    torch.testing.assert_close(
        dequant_torch, dequant_triton, 
        atol=0.1, rtol=1e-2, 
        msg=f"Triton dequantization does not match PyTorch implementation for group size {group_size}")
