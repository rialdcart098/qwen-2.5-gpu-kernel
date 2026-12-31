import torch
import triton
import csv
import triton.language as tl
from quant.utils import load_model, distinct_layer_shapes
from quant.kernels import int8_dequant
from quant.quantize import quantize, dequantize

def benchmark_layer(w_fp16, w_q, scales, x, group_size):
    fp16_fn = lambda: w_fp16 @ x
    torch_fn = lambda: dequantize(w_q, scales.to(torch.float16)) @ x
    triton_fn = lambda: int8_dequant(x, scales, w_q, group_size)

    for fn in (fp16_fn, torch_fn, triton_fn):
        fn()
    torch.cuda.synchronize()
    results = {
        "fp16_ms": triton.testing.do_bench(fp16_fn, return_mode="median"),
        "torch_dequant_ms": triton.testing.do_bench(torch_fn, return_mode="median"),
        "triton_fused_ms": triton.testing.do_bench(triton_fn, return_mode="median"),
    }
    return results

SHAPES = distinct_layer_shapes(load_model("Qwen/Qwen2.5-0.5B", device="auto")).keys()
torch.cuda.empty_cache()
with open("benchmark_results/int8_vs_fp16.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["out", "in", "provider", "ms", "gbps"])
    for out, inp in SHAPES:
        torch.manual_seed(0)
        w = torch.randn((out, inp), device="cuda", dtype=torch.float16)
        x = torch.randn((inp,), device="cuda", dtype=torch.float16)
        w_q, scales = quantize(w, group_size=128)
        res = benchmark_layer(w, w_q, scales, x, group_size=128)
        loaded = {
            "fp16_ms": [w, x],
            "triton_fused_ms": [w_q, scales, x],
            "torch_dequant_ms": [w_q, scales, x],
        }
        for provider, ms in res.items():
            b = sum(t.numel() * t.element_size() for t in loaded[provider])
            gbps = round(b / (ms * 1e6), 1)
            writer.writerow([out, inp, provider, round(ms, 4), gbps])
            print(out, inp, provider, round(ms, 4), gbps)