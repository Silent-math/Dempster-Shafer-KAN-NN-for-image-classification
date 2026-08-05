"""Efficiency measurements under one fixed protocol.

MAC counting convention: multiply accumulate operations of convolutions and
matrix multiplications only (Conv2d, Linear, and the two matmuls of a
KANLinear including its B-spline basis expansion). Normalization layers,
activations and the DS combination contribute a negligible share and are
not counted; the convention is stated with every table.

Latency protocol: eval mode, no grad, fixed input shape, 50 warmup
iterations, 200 timed iterations with CUDA synchronization around each,
reported as median, interquartile range and p95. Host to device transfer is
not included (the input tensor lives on the device before timing starts).
"""

import time

import numpy as np
import torch
import torch.nn as nn

from efficient_kan.kan import KANLinear


def count_macs(model, input_shape, device):
    """MACs of one forward pass at batch size one, via forward hooks."""
    macs = [0]
    hooks = []

    def conv_hook(module, inputs, output):
        out_elems = output.numel()
        per_out = module.in_channels // module.groups * np.prod(module.kernel_size)
        macs[0] += int(out_elems * per_out)

    def linear_hook(module, inputs, output):
        macs[0] += int(np.prod(output.shape[:-1]) * module.in_features * module.out_features)

    def kan_hook(module, inputs, output):
        n = int(np.prod(inputs[0].shape[:-1]))
        base = module.in_features * module.out_features
        coeffs = module.grid_size + module.spline_order
        spline_matmul = module.in_features * coeffs * module.out_features
        # b_splines runs spline_order refinement sweeps over the basis tensor
        basis = module.in_features * coeffs * module.spline_order * 2
        macs[0] += n * (base + spline_matmul + basis)

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))
        elif isinstance(m, KANLinear):
            hooks.append(m.register_forward_hook(kan_hook))
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, *input_shape, device=device))
    for h in hooks:
        h.remove()
    return macs[0]


@torch.no_grad()
def measure_latency(model, input_shape, device, batch_size, warmup=50, reps=200):
    """Median, IQR and p95 latency in milliseconds at one batch size."""
    model.eval()
    x = torch.randn(batch_size, *input_shape, device=device)
    cuda = device.type == 'cuda'
    for _ in range(warmup):
        model(x)
    if cuda:
        torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        model(x)
        if cuda:
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    t = np.array(times)
    return dict(batch_size=batch_size,
                median_ms=float(np.median(t)),
                iqr_ms=float(np.percentile(t, 75) - np.percentile(t, 25)),
                p95_ms=float(np.percentile(t, 95)),
                throughput_images_s=float(batch_size / (np.median(t) / 1000)))


@torch.no_grad()
def peak_inference_vram(model, input_shape, device, batch_size=128):
    if device.type != 'cuda':
        return None
    torch.cuda.reset_peak_memory_stats(device)
    model.eval()
    model(torch.randn(batch_size, *input_shape, device=device))
    torch.cuda.synchronize()
    return int(torch.cuda.max_memory_allocated(device))


def benchmark_model(model, input_shape, device):
    """The full efficiency row for one model on the current hardware."""
    params_total = sum(p.numel() for p in model.parameters())
    params_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    row = dict(params_total=params_total, params_trainable=params_trainable,
               macs=count_macs(model, input_shape, device))
    for bs in (1, 128):
        lat = measure_latency(model, input_shape, device, bs)
        suffix = f'b{bs}'
        row[f'latency_{suffix}_median_ms'] = lat['median_ms']
        row[f'latency_{suffix}_iqr_ms'] = lat['iqr_ms']
        row[f'latency_{suffix}_p95_ms'] = lat['p95_ms']
        if bs > 1:
            row['throughput_images_s'] = lat['throughput_images_s']
    vram = peak_inference_vram(model, input_shape, device)
    row['peak_inference_vram_mb'] = vram / 2 ** 20 if vram else None
    return row
