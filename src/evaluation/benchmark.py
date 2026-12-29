import time
import torch


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def measure_latency_ms(model, image_size=256, warmup=20, runs=100):
    model.eval()
    device = next(model.parameters()).device
    x = torch.randn(1, 3, image_size, image_size, device=device)

    with torch.no_grad():
        # Warm-up runs (not timed)
        for _ in range(warmup):
            model(x)

        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)

        # Timed runs
        start = time.perf_counter()
        for _ in range(runs):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        end = time.perf_counter()

    latency_ms = ((end - start) / runs) * 1000
    peak_mem_mb = 0.0
    if device.type == "cuda":
        peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

    return latency_ms, peak_mem_mb


def benchmark_model(model, image_size=256, warmup=20, runs=100):
    total, trainable = count_params(model)
    latency_ms, peak_mem_mb = measure_latency_ms(model, image_size, warmup, runs)
    return {
        "total_params": total,
        "trainable_params": trainable,
        "latency_ms": round(latency_ms, 2),
        "peak_mem_mb": round(peak_mem_mb, 2),
    }
