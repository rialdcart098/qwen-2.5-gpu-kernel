import torch
from transformers import AutoModelForCausalLM
import triton
import triton.language as tl
from .quantize import quantize, dequantize

DEVICE = triton.runtime.driver.active.get_active_torch_device()

@triton.jit
def dequant_kernel(
    w_q_ptr, scale_ptr, x_ptr, y_ptr,
    M, K,
    stride_wq_m, stride_wq_k,
    stride_scale_m, stride_scale_k,
    GROUP_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    w_q_row_ptr = w_q_ptr + row_idx * stride_wq_m
    scale_row_ptr = scale_ptr + row_idx * stride_scale_m
    acc = 0.0
    for k_start in range(0, K, BLOCK_SIZE):
        k_offsets = k_start + tl.arange(0, BLOCK_SIZE)
        mask = k_offsets < K
        w_q = tl.load(w_q_row_ptr + k_offsets * stride_wq_k, mask=mask, other=0)
        x = tl.load(x_ptr + k_offsets, mask=mask, other=0)
        group_offsets = k_offsets // GROUP_SIZE
        scales = tl.load(scale_row_ptr + group_offsets * stride_scale_k, mask=mask, other=0.0)
        w_fp16 = w_q.to(tl.float16) * scales
        acc += tl.sum(w_fp16.to(tl.float32) * x.to(tl.float32), axis=0)
    tl.store(y_ptr + row_idx, acc)
    

def int8_dequant(x, scale, w_q, group_size):
    orig_shape = x.shape
    x_1d = x.view(-1)
    M, K = w_q.shape
    y = torch.empty((M, ), device=x.device, dtype=torch.float16)
    grid = (M,)
    BLOCK_SIZE = 128
    dequant_kernel[grid](
        w_q, scale, x_1d, y,
        M, K,
        w_q.stride(0), w_q.stride(1),
        scale.stride(0), scale.stride(1),
        GROUP_SIZE=group_size,
        BLOCK_SIZE=BLOCK_SIZE
    )
    return y.view(*orig_shape[:-1], M)

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", device_map="auto")
w = model.model.layers[0].mlp.up_proj.weight
del model
w_q, scale = quantize(w, group_size=32)
x = torch.randn((w.shape[1],), device=w.device, dtype=torch.float16)
dequant_torch = dequantize(w_q, scale.to(torch.float16)) @ x
dequant_triton = int8_dequant(x, scale, w_q, group_size=32)
assert torch.allclose(dequant_torch, dequant_triton, atol=1e-2), "Triton dequantization does not match PyTorch implementation"