import torch
import triton
import csv

DEVICE = triton.runtime.driver.active.get_active_torch_device()

def bandwidth():
    """
    Calculates GPU Bandwidth by copying a large tensor and measuring the time taken.
    """
    with open('../benchmark_results/bandwidth.csv', 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Size (MB)', 'Width', 'Bandwidth (GB/s)'])
    for size in [2**i for i in range(11)]:
        width = int(((size * 1e6) / 2) ** 0.5)
        x = torch.randn(width, width, device=DEVICE, dtype=torch.float16)
        y = torch.empty_like(x)
        median_ms = triton.testing.do_bench(lambda: y.copy_(x), return_mode="median")
        gbps = 2 * x.numel() * x.element_size() * 1e-9 / (median_ms * 1e-3)
        with open('../benchmark_results/bandwidth.csv', 'a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([size, width, gbps])
bandwidth()