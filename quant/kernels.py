import torch
from transformers import AutoModelForCausalLM
import triton
import triton.language as tl
from .quantize import quantize, dequantize

DEVICE = triton.runtime.driver.active.get_active_torch_device()

@triton.jit
def int8_dequant_kernel(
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
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for k_start in range(0, K, BLOCK_SIZE):
        k_offsets = k_start + tl.arange(0, BLOCK_SIZE)
        mask = k_offsets < K
        w_q = tl.load(w_q_row_ptr + k_offsets * stride_wq_k, mask=mask, other=0)
        x = tl.load(x_ptr + k_offsets, mask=mask, other=0)
        group_offsets = k_offsets // GROUP_SIZE
        scales = tl.load(scale_row_ptr + group_offsets * stride_scale_k, mask=mask, other=0)
        w = w_q.to(tl.float32) * scales.to(tl.float32)
        acc += w * x.to(tl.float32)
    tl.store(y_ptr + row_idx, tl.sum(acc, axis=0))
    
@triton.jit
def int4_dequant_kernel(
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
    HALF_BLOCK_SIZE: tl.constexpr = BLOCK_SIZE // 2
    acc = tl.zeros((HALF_BLOCK_SIZE,), dtype=tl.float32)
    for k_start in range(0, K, BLOCK_SIZE):
        k_offsets = k_start // 2 + tl.arange(0, HALF_BLOCK_SIZE)
        low_cols = 2 * k_offsets
        high_cols = low_cols + 1
        mask = low_cols < K
        w_q = tl.load(w_q_row_ptr + k_offsets * stride_wq_k, mask=mask, other=0).to(tl.int32)
        low = (((w_q & 0x0F) ^ 0x08) - 8).to(tl.float32)
        high = ((((w_q >> 4) & 0x0F) ^ 0x08) - 8).to(tl.float32)
        x_low = tl.load(x_ptr + low_cols, mask=mask, other=0)
        x_high = tl.load(x_ptr + high_cols, mask=mask, other=0)
        group_offsets = low_cols // GROUP_SIZE
        scales = tl.load(scale_row_ptr + group_offsets * stride_scale_k, mask=mask, other=0)
        acc += (low * x_low + high * x_high) * scales.to(tl.float32)
    tl.store(y_ptr + row_idx, tl.sum(acc, axis=0))
    

def int8_dequant(x, scale, w_q, group_size):
    orig_shape = x.shape
    x_1d = x.view(-1)
    M, K = w_q.shape
    y = torch.empty((M, ), device=x.device, dtype=torch.float16)
    BLOCK_SIZE = 256
    int8_dequant_kernel[(M,)](
        w_q, scale, x_1d, y,
        M, K,
        w_q.stride(0), w_q.stride(1),
        scale.stride(0), scale.stride(1),
        GROUP_SIZE=group_size,
        BLOCK_SIZE=BLOCK_SIZE
    )
    return y.view(*orig_shape[:-1], M)

def int4_dequant(x, scale, w_packed, group_size):
    orig_shape = x.shape
    x_1d = x.view(-1)
    M, K_HALF = w_packed.shape
    K = K_HALF * 2
    y = torch.empty((M,), device=x.device, dtype=torch.float16)
    BLOCK_SIZE = 256
    int4_dequant_kernel[(M,)](
        w_packed, scale, x_1d, y,
        M, K,
        w_packed.stride(0), w_packed.stride(1),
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