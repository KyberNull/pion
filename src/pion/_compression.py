"""Pure PyTorch Gefen-inspired optimizer state compression (arXiv:2606.13894).

Implements the core memory-saving mechanisms from Gefen without requiring CUDA
JIT kernels, ``nvcc``, or Numba:

1. **Automatic block-period detection** (``find_period_by_block_variance``):
   Measures the mean absolute difference between adjacent log-block-means of
   squared gradients across proper divisors of ``numel``. Large mixed Hessian
   entries constrain squared-gradient ratios within a block toward 1, so the
   true block boundary shows up as an interior local maximum.
2. **Exact 1D k-means DP codebook** (``build_codebook``):
   Computes the globally optimal non-uniform quantization centroids on ``[-1, 1]``
   via vectorized dynamic programming over an empirical histogram (``K = 256``
   for 8-bit, ``K = 16`` for 4-bit; ``num_bins = min(max(16 * K, 256), 512)``).
   Non-uniform centroids outperform uniform grids because momentum values
   concentrate sharply around zero (similar to NF4).
3. **8-bit and packed 4-bit block-scaled quantization** (``quantize_tensor`` /
   ``dequantize_tensor``):
   Normalizes each block by its ``float32`` absmax scale, then encodes indices
   either as ``uint8`` (8-bit, ~4x smaller than fp32) or nibble-packed pairs in
   ``uint8`` (4-bit, ``low | (high << 4)``, ~7.5x-7.8x smaller than fp32).
4. **Unbiased stochastic rounding** (default for 4-bit):
   With ``beta1 in [0.9, 0.95]``, each EMA update moves a buffer entry by only
   ``(1 - beta1) * (g - m)``, which can be smaller than the ~0.13 average gap
   between 16 codebook levels. Nearest-neighbor rounding stalls momentum;
   stochastic rounding between bracketing centroids ``(c_left, c_right)`` keeps
   ``E[Q(x)] = x`` unbiased and prevents stalling.
5. **Bit-width-aware block caps**:
   4-bit uses tighter caps (``max_period=128``, ``fallback_block_size=64``) than
   8-bit (``max_period=1024``, ``fallback_block_size=256``) so a single outlier
   does not crush all 16 quantization levels inside a block.
6. **Block-shared second moment** (``update_block_variance`` /
   ``expand_block_variance``):
   Optional when ``use_second_momentum=True``; stores one ``float32`` mean
   squared value per detected block instead of one per element.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch

PERIOD_CAP_8BIT = 1024
PERIOD_CAP_4BIT = 128
FALLBACK_BLOCK_8BIT = 256
FALLBACK_BLOCK_4BIT = 64
PERIOD_CAP = PERIOD_CAP_8BIT
DEFAULT_MIN_NUM_BLOCKS = 4


def divisors(n: int, max_divisor: Optional[int] = None) -> List[int]:
    """Return sorted proper divisors of ``n`` (optionally capped at ``max_divisor``)."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if max_divisor is not None:
        max_divisor = int(max_divisor)
        if max_divisor < 1:
            raise ValueError(f"max_divisor must be positive, got {max_divisor}")

    small: List[int] = []
    large: List[int] = []
    for i in range(1, int(math.isqrt(n)) + 1):
        if n % i == 0:
            if i != n and (max_divisor is None or i <= max_divisor):
                small.append(i)
            paired = n // i
            if i != paired and paired != n and (max_divisor is None or paired <= max_divisor):
                large.append(paired)
    return small + large[::-1]


def find_period_by_block_variance(
    tensor: torch.Tensor,
    max_period: Optional[int] = PERIOD_CAP,
    min_num_blocks: int = DEFAULT_MIN_NUM_BLOCKS,
    eps: float = 1e-12,
    input_is_squared: bool = False,
    max_elements: int = 262_144,
) -> int:
    """Detect block period from squared gradients via adjacent log-block-mean variance.

    Mirrors ``Gefen/partitioning.py`` in pure PyTorch on the tensor's own device:
    for each candidate divisor ``p`` of the full ``numel`` with at least
    ``min_num_blocks`` blocks, computes
    ``mean(|diff(log(values_sq + eps).view(-1, p).mean(dim=1))|)`` in
    ``float32`` (avoiding 1/64th FP64 throughput on consumer GPUs) and batches
    the host readback into a single sync after scoring all divisors.

    When ``tensor.numel() > max_elements``, evaluates scores on a contiguous
    prefix slice of ``max_elements`` elements while still restricting returned
    periods to exact divisors of the full ``tensor.numel()``.
    Returns ``1`` if no clear periodic block structure is present.
    """
    flat = tensor.detach().reshape(-1)
    n = flat.numel()
    if n < 2 * min_num_blocks:
        return 1

    sample = flat[:max_elements] if n > max_elements else flat
    values = sample.to(dtype=torch.float32)
    if not input_is_squared:
        values = values.square()
    sample_n = values.numel()

    if input_is_squared and bool(torch.any(values + eps <= 0.0).item()):
        return 1

    log_values = torch.log(values + eps)
    divs = divisors(n, max_divisor=max_period)

    candidate_periods: List[int] = []
    score_tensors: List[torch.Tensor] = []
    for p in divs:
        usable = (sample_n // p) * p
        if usable // p < min_num_blocks:
            continue
        block_means = log_values[:usable].view(-1, p).mean(dim=1)
        if block_means.numel() < 2:
            continue
        score_tensors.append(torch.abs(block_means[1:] - block_means[:-1]).mean())
        candidate_periods.append(p)

    if len(candidate_periods) < 3:
        return 1

    scores = torch.stack(score_tensors).cpu().tolist()
    periods_and_scores = list(zip(candidate_periods, scores))

    last_period = periods_and_scores[-1][0]
    candidates: List[Tuple[float, int]] = []
    for idx in range(1, len(periods_and_scores) - 1):
        p, score = periods_and_scores[idx]
        prev_score = periods_and_scores[idx - 1][1]
        next_score = periods_and_scores[idx + 1][1]
        if p <= 8 or p == last_period:
            continue
        if score <= prev_score or score <= next_score:
            continue
        candidates.append((score, p))

    if not candidates:
        return 1

    best_score, best_period = max(candidates)
    if not math.isfinite(best_score):
        return 1

    cap = max_period if max_period is not None else PERIOD_CAP
    if best_period > cap:
        capped = [p for p in divisors(n) if p > cap and p <= best_period and best_period % p == 0]
        if capped:
            best_period = min(capped)

    return int(best_period)


def resolve_scale_period(
    numel: int,
    period: int,
    fallback_block_size: int = FALLBACK_BLOCK_8BIT,
) -> int:
    """Resolve the block size used for per-block absmax quantization scaling.

    When ``period > 1`` and divides ``numel``, uses ``period``. Otherwise chooses
    the largest divisor of ``numel`` that is ``<= fallback_block_size`` (falling
    back to ``1`` if ``numel`` has no eligible divisor).
    """
    if period > 1 and numel % period == 0:
        return period
    if numel <= fallback_block_size:
        return numel
    eligible = divisors(numel, max_divisor=fallback_block_size)
    return max(eligible) if eligible else 1


def _build_padded_codebook(
    active_centers: torch.Tensor,
    num_levels: int,
    force_endpoints: bool,
) -> torch.Tensor:
    """Pad active histogram bin centers to ``num_levels`` with optional ``[-1, 1]`` endpoints."""
    codebook = torch.empty(num_levels, device=active_centers.device, dtype=torch.float32)
    n_active = int(active_centers.numel())
    codebook[:n_active] = active_centers
    codebook[n_active:] = active_centers[-1]
    if force_endpoints:
        codebook[0] = -1.0
        codebook[-1] = 1.0
    codebook, _ = codebook.sort()
    return codebook


def build_codebook(
    normalized_values: torch.Tensor,
    num_levels: int = 256,
    num_bins: Optional[int] = None,
    force_endpoints: bool = True,
) -> torch.Tensor:
    """Build a sorted 1D ``float32`` codebook in ``[-1, 1]`` via exact 1D k-means DP.

    Follows Gefen's exact dynamic-programming quantization (arXiv:2606.13894)
    using a vectorized PyTorch DP transition over ``num_bins`` histogram bins
    so it executes quickly on CPU and CUDA without Numba or C++ extensions.

    Args:
        normalized_values: Tensor normalized into ``[-1, 1]``.
        num_levels: Number of codebook centroids (``256`` for 8-bit, ``16`` for 4-bit).
        num_bins: Histogram resolution. Defaults to ``256`` so exact DP stays fast.
        force_endpoints: If ``True``, pins the first and last centroids to ``-1.0``
            and ``1.0`` so full block-absmax dynamic range is always representable.
    """
    device = normalized_values.device
    if num_levels < 2:
        raise ValueError(f"num_levels must be >= 2, got {num_levels}")
    if num_bins is None:
        num_bins = 256

    vals = normalized_values.detach().reshape(-1).to(dtype=torch.float32)
    if vals.numel() < num_levels or not torch.isfinite(vals).all():
        return torch.linspace(-1.0, 1.0, num_levels, device=device, dtype=torch.float32)

    vals = vals.clamp(-1.0, 1.0)
    if float(vals.max().item() - vals.min().item()) == 0.0:
        return torch.linspace(-1.0, 1.0, num_levels, device=device, dtype=torch.float32)

    hist = torch.histc(vals, bins=num_bins, min=-1.0, max=1.0)
    bin_edges = torch.linspace(-1.0, 1.0, steps=num_bins + 1, device=device, dtype=torch.float32)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    mask = hist > 0
    active_centers = bin_centers[mask]
    active_counts = hist[mask]
    num_points = int(active_centers.numel())

    if num_points == 0:
        return torch.linspace(-1.0, 1.0, num_levels, device=device, dtype=torch.float32)
    if num_points <= num_levels:
        return _build_padded_codebook(active_centers, num_levels, force_endpoints)

    # Prefix sums in float64 on CPU for accurate small-matrix vectorized DP
    w64 = active_counts.to(device="cpu", dtype=torch.float64)
    x64 = active_centers.to(device="cpu", dtype=torch.float64)

    prefix_w = torch.zeros(num_points + 1, dtype=torch.float64)
    prefix_wx = torch.zeros(num_points + 1, dtype=torch.float64)
    prefix_wx2 = torch.zeros(num_points + 1, dtype=torch.float64)
    prefix_w[1:] = torch.cumsum(w64, dim=0)
    prefix_wx[1:] = torch.cumsum(w64 * x64, dim=0)
    prefix_wx2[1:] = torch.cumsum(w64 * x64.square(), dim=0)

    # Upper-triangular segment sums for inclusive bins [s, e] (0 <= s <= e < num_points)
    sum_w = prefix_w[1:].unsqueeze(0) - prefix_w[:-1].unsqueeze(1)
    sum_wx = prefix_wx[1:].unsqueeze(0) - prefix_wx[:-1].unsqueeze(1)
    sum_wx2 = prefix_wx2[1:].unsqueeze(0) - prefix_wx2[:-1].unsqueeze(1)

    valid = torch.triu(torch.ones((num_points, num_points), dtype=torch.bool))
    inf = float("inf")

    safe_w = torch.where(valid, sum_w, torch.ones_like(sum_w))
    cost_free = torch.where(valid, sum_wx2 - (sum_wx * sum_wx) / safe_w, inf)

    dp = torch.full((num_levels + 1, num_points + 1), inf, dtype=torch.float64)
    backtrack = torch.full((num_levels + 1, num_points + 1), -1, dtype=torch.long)
    dp[0, 0] = 0.0

    if force_endpoints:
        c_left = -1.0
        cost_left = sum_wx2[0] - 2.0 * c_left * sum_wx[0] + (c_left * c_left) * sum_w[0]
        dp[1, 1:] = cost_left
        backtrack[1, 1:] = 0
    else:
        dp[1, 1:] = cost_free[0]
        backtrack[1, 1:] = 0

    last_free = num_levels - 1 if force_endpoints else num_levels
    for k in range(2, last_free + 1):
        cand = dp[k - 1, :-1].unsqueeze(1) + cost_free
        best_cost, best_start = cand.min(dim=0)
        dp[k, 1:] = best_cost
        backtrack[k, 1:] = best_start

    if force_endpoints:
        c_right = 1.0
        cost_right = torch.where(
            valid,
            sum_wx2 - 2.0 * c_right * sum_wx + (c_right * c_right) * sum_w,
            inf,
        )
        cand = dp[num_levels - 1, :-1].unsqueeze(1) + cost_right
        best_cost, best_start = cand.min(dim=0)
        dp[num_levels, 1:] = best_cost
        backtrack[num_levels, 1:] = best_start

    codebook = torch.empty(num_levels, dtype=torch.float32)
    end_idx = num_points
    for k in range(num_levels, 0, -1):
        start_idx = int(backtrack[k, end_idx].item())
        if force_endpoints and k == 1:
            codebook[k - 1] = -1.0
        elif force_endpoints and k == num_levels:
            codebook[k - 1] = 1.0
        else:
            sw = prefix_w[end_idx] - prefix_w[start_idx]
            swx = prefix_wx[end_idx] - prefix_wx[start_idx]
            codebook[k - 1] = float((swx / sw).item())
        end_idx = start_idx

    codebook, _ = codebook.sort()
    return codebook.to(device=device)


def normalize_by_block(x: torch.Tensor, scale_period: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Normalize ``x`` into ``[-1, 1]`` using per-block ``float32`` absmax scales.

    Returns ``(normalized_2d, scales_1d)`` where ``normalized_2d`` has shape
    ``(numel // scale_period, scale_period)`` and ``scales_1d`` has shape
    ``(numel // scale_period,)``. Zero blocks map cleanly to zero without NaNs.
    """
    flat = x.float().reshape(-1, scale_period)
    scales = flat.abs().amax(dim=1)
    tiny = torch.finfo(torch.float32).tiny
    denom = scales.unsqueeze(-1).clamp(min=tiny)
    norm = torch.where(scales.unsqueeze(-1) > 0.0, flat / denom, torch.zeros_like(flat))
    return norm.clamp_(-1.0, 1.0), scales


def pack_uint4(indices: torch.Tensor) -> torch.Tensor:
    """Pack 4-bit integer indices (``0..15``) into ``uint8`` bytes, 2 indices per byte.

    Layout: ``byte[i] = idx[2*i] | (idx[2*i + 1] << 4)``. Odd-length inputs are
    zero-padded in the upper nibble of the final byte; callers pass the original
    ``numel`` to :func:`unpack_uint4` to recover the exact length.

    Masks inputs to the low 4 bits (``& 0x0F``) without a host-syncing bounds
    check so the hot path stays ``torch.compile`` graph-break-free.
    """
    flat = indices.reshape(-1)
    if flat.numel() == 0:
        return torch.empty(0, device=indices.device, dtype=torch.uint8)

    u8 = flat.to(dtype=torch.uint8) & 0x0F
    if u8.numel() % 2 == 1:
        u8 = torch.cat([u8, torch.zeros(1, device=u8.device, dtype=torch.uint8)], dim=0)
    pairs = u8.view(-1, 2)
    return (pairs[:, 0] | (pairs[:, 1] << 4)).contiguous()


def unpack_uint4(packed: torch.Tensor, numel: int) -> torch.Tensor:
    """Unpack nibble-packed ``uint8`` bytes into ``numel`` 4-bit indices (``0..15``).

    Reverses :func:`pack_uint4` and returns a 1D ``torch.uint8`` tensor of length
    ``numel``.
    """
    if numel < 0:
        raise ValueError(f"numel must be non-negative, got {numel}")
    if numel == 0:
        return torch.empty(0, device=packed.device, dtype=torch.uint8)
    expected_bytes = (numel + 1) // 2
    if packed.numel() != expected_bytes:
        raise ValueError(
            f"Expected {expected_bytes} packed bytes for numel={numel}, got {packed.numel()}"
        )

    flat = packed.reshape(-1)
    low = flat & 0x0F
    high = (flat >> 4) & 0x0F
    unpacked = torch.stack([low, high], dim=1).reshape(-1)
    return unpacked[:numel].contiguous()


def quantize_tensor(
    x: torch.Tensor,
    period: int,
    codebook: torch.Tensor,
    *,
    bits: int = 8,
    stochastic_rounding: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``x`` to 8-bit or packed 4-bit codebook indices with blockwise scales.

    Args:
        x: Input tensor to compress.
        period: Block size dividing ``x.numel()`` for per-block absmax scaling.
        codebook: Sorted 1D ``float32`` tensor of centroids in ``[-1, 1]``.
        bits: Bit width (``4`` or ``8``). For ``4``, packs two indices per ``uint8``
            byte via :func:`pack_uint4`.
        stochastic_rounding: If ``True``, rounds each value randomly between its
            bracketing centroids ``(c_left, c_right)`` with probability
            ``(x - c_left) / (c_right - c_left)``, ensuring ``E[Q(x)] = x``.
            Strongly recommended for 4-bit EMA momentum buffers so small
            per-step updates ``(1 - beta1) * g`` do not stall.

    Returns:
        ``(packed_indices_uint8, block_scales_fp32)``.
    """
    if bits not in (4, 8):
        raise ValueError(f"bits must be 4 or 8, got {bits}")
    max_levels = 1 << bits
    if codebook.numel() > max_levels:
        raise ValueError(
            f"{bits}-bit quantization supports at most {max_levels} levels, got {codebook.numel()}"
        )

    norm, scales = normalize_by_block(x, period)
    flat_norm = norm.reshape(-1)
    k = codebook.numel()
    idx = torch.searchsorted(codebook, flat_norm)
    left = (idx - 1).clamp(0, k - 1)
    right = idx.clamp(0, k - 1)

    if stochastic_rounding:
        c_l = codebook[left]
        c_r = codebook[right]
        span = c_r - c_l
        p_right = torch.where(
            span > 0.0,
            (flat_norm - c_l) / span.clamp(min=1e-30),
            torch.zeros_like(flat_norm),
        ).clamp_(0.0, 1.0)
        u = torch.rand_like(p_right)
        chosen = torch.where(u < p_right, right, left)
    else:
        chosen = torch.where(
            (flat_norm - codebook[left]).abs() <= (flat_norm - codebook[right]).abs(),
            left,
            right,
        )

    if bits == 4:
        return pack_uint4(chosen), scales
    return chosen.to(dtype=torch.uint8), scales


def dequantize_tensor(
    indices: torch.Tensor,
    scales: torch.Tensor,
    codebook: torch.Tensor,
    shape: torch.Size,
    dtype: torch.dtype,
    *,
    bits: int = 8,
) -> torch.Tensor:
    """Reconstruct a quantized tensor from codebook indices, block scales, and codebook."""
    if bits not in (4, 8):
        raise ValueError(f"bits must be 4 or 8, got {bits}")

    numel = math.prod(shape)
    if bits == 4:
        idx = unpack_uint4(indices, numel).to(dtype=torch.long)
    else:
        idx = indices.to(dtype=torch.long)

    num_blocks = scales.numel()
    vals = codebook[idx].reshape(num_blocks, -1) * scales.unsqueeze(-1)
    return vals.reshape(shape).to(dtype=dtype)


def update_block_variance(
    v_blocks: torch.Tensor,
    values_sq: torch.Tensor,
    beta2: float,
    period: int,
) -> torch.Tensor:
    """Update per-block EMA of squared values in-place."""
    block_means = values_sq.float().reshape(-1, period).mean(dim=1)
    v_blocks.mul_(beta2).add_(block_means, alpha=1.0 - beta2)
    return v_blocks


def expand_block_variance(
    v_blocks: torch.Tensor,
    shape: torch.Size,
    period: int,
) -> torch.Tensor:
    """Expand per-block variance vector back to full tensor ``shape``."""
    return v_blocks.unsqueeze(-1).expand(-1, period).reshape(shape)
