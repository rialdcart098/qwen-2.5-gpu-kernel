import torch
import triton
import csv
import triton.language as tl
from quant.utils import load_model, distinct_layer_shapes
from quant.kernels import int8_dequant, int4_dequant
from quant.quantize import quantize, dequantize, pack_int4, unpack_int4

def benchmark_layer(w_fp16, w_q, scales, x, group_size):
    fp16_fn = lambda: w_fp16 @ x
    w_q4, scales4 = quantize(w_fp16, group_size=group_size, qmax=7)
    packed = pack_int4(w_q4)
    torch_int8 = lambda: dequantize(w_q, scales.to(torch.float16)) @ x
    triton_int8 = lambda: int8_dequant(x, scales, w_q, group_size)
    torch_int4 = lambda: dequantize(unpack_int4(packed), scales4.to(torch.float16)) @ x
    triton_int4 = lambda: int4_dequant(x, scales4, packed, group_size)

    for fn in (fp16_fn, torch_int8, triton_int8, torch_int4, triton_int4):
        fn()
    torch.cuda.synchronize()
    results = {
        "fp16_ms": triton.testing.do_bench(fp16_fn, return_mode="median"),
        "torch_int8_dequant_ms": triton.testing.do_bench(torch_int8, return_mode="median"),
        "triton_int8_fused_ms": triton.testing.do_bench(triton_int8, return_mode="median"),
        "torch_int4_dequant_ms": triton.testing.do_bench(torch_int4, return_mode="median"),
        "triton_int4_fused_ms": triton.testing.do_bench(triton_int4, return_mode="median"),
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
            "triton_int8_fused_ms": [w_q, scales, x],
            "torch_int8_dequant_ms": [w_q, scales, x],
            "torch_int4_dequant_ms": [w_q, scales, x],
            "triton_int4_fused_ms": [w_q, scales, x],
        }
        for provider, ms in res.items():
            b = sum(t.numel() * t.element_size() for t in loaded[provider])
            gbps = round(b / (ms * 1e6), 1)
            writer.writerow([out, inp, provider, round(ms, 4), gbps])
            print(out, inp, provider, round(ms, 4), gbps)