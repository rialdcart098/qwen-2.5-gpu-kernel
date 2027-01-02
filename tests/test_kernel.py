import torch
import pytest
from quant.kernels import int8_dequant, int4_dequant
from quant.utils import load_model, distinct_layer_shapes
from quant.quantize import quantize, dequantize, pack_int4, unpack_int4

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

@pytest.mark.parametrize("shape", distinct_layer_shapes(load_model("Qwen/Qwen2.5-0.5B", device="auto")).keys())
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_int4_kernel(shape, group_size):
    torch.manual_seed(0)
    w = torch.randn(shape, device="cuda", dtype=torch.float16)
    x = torch.randn(shape[1], device="cuda", dtype=torch.float16)

    q, scales = quantize(w, group_size=group_size, qmax=7)
    packed = pack_int4(q)
    ref = dequantize(unpack_int4(packed), scales).float() @ x.float()
    out = int4_dequant(x, scales, packed, group_size)

    torch.testing.assert_close(out.float(), ref, atol=0.1, rtol=1e-2)