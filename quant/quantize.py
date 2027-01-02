import torch

def quantize(x, group_size=32, qmax=127.0):
    """
    Runs Symmetric per group quantization on input tensor x via PyTorch
    """
    assert x.dim() == 2
    assert x.shape[1] % group_size == 0

    num_groups = x.shape[1] // group_size
    x_reshaped = x.float().view(x.shape[0], num_groups, group_size)
    max_vals = x_reshaped.abs().max(dim=2, keepdim=True)[0]
    scales = max_vals / qmax
    scales = scales.clamp(min=1e-8)
    x_quantized = (x_reshaped / scales).round().clamp(-qmax, qmax).to(torch.int8)
    return x_quantized.view_as(x), scales.squeeze(2).to(x.dtype)

def dequantize(x_quantized, scales):
    assert x_quantized.dim() == 2
    assert scales.dim() == 2
    assert x_quantized.shape[0] == scales.shape[0]
    assert x_quantized.shape[1] % scales.shape[1] == 0

    x_reshaped = x_quantized.view(x_quantized.shape[0], scales.shape[1], -1)
    return (x_reshaped.float() * scales.unsqueeze(2)).view_as(x_quantized).to(scales.dtype)

def pack_int4(x):
    """
    Packs a tensor of int8 values into a tensor of int4 values.
    """
    assert x.shape[-1] % 2 == 0, "Last dimension must be even to pack int4 values."
    x = x.to(torch.int8) & 0x0F
    low = x[..., 0::2]
    high = x[..., 1::2]

    packed = (high << 4) | low
    return packed.to(torch.uint8)

def unpack_int4(packed):
    low = packed & 0x0F
    high = (packed >> 4) & 0x0F
    unpacked = torch.stack([low, high], dim=-1).flatten(-2)
    unpacked = ((unpacked ^ 0x08).to(torch.int8)) - 8
    return unpacked
