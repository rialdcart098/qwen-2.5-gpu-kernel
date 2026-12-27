import torch
from transformers import AutoModelForCausalLM

def quantize(x, group_size=32):
    """
    Runs Symmetric per group quantization on input tensor x via PyTorch
    """
    assert x.dim() == 2
    assert x.shape[1] % group_size == 0

    num_groups = x.shape[1] // group_size
    x_reshaped = x.float().view(x.shape[0], num_groups, group_size)
    max_vals = x_reshaped.abs().max(dim=2, keepdim=True)[0]
    scales = max_vals / 127.0
    scales = scales.clamp(min=1e-8)
    x_quantized = (x_reshaped / scales).round().clamp(-127, 127).to(torch.int8)
    return x_quantized.view_as(x), scales.squeeze(2).to(x.dtype)

def dequantize(x_quantized, scales):
    assert x_quantized.dim() == 2
    assert scales.dim() == 2
    assert x_quantized.shape[0] == scales.shape[0]
    assert x_quantized.shape[1] % scales.shape[1] == 0

    x_reshaped = x_quantized.view(x_quantized.shape[0], scales.shape[1], -1)
    return (x_reshaped.float() * scales.unsqueeze(2)).view_as(x_quantized).to(scales.dtype)

def quantize_error(x, x_dequantized):
    """
    MSE of dequantized and original
    """
    return ((x - x_dequantized.float()) ** 2).mean()

if __name__ == "__main__":
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", device_map="auto")
    w = model.model.layers[0].mlp.up_proj.weight
    del model

    for gs in [32, 64, 128]:
        w_quantized, scales = quantize(w, group_size=gs)
        w_dequantized = dequantize(w_quantized, scales)
        error = quantize_error(w, w_dequantized)
        print(f"Group size: {gs}, Quantization error: {error.item()}")