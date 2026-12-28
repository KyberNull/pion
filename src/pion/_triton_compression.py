"""Hardware-agnostic fused Triton kernels for 4-bit and 8-bit block quantization.

Eliminates eager PyTorch ``int64`` temporaries (from ``indices.long()`` and
``torch.searchsorted``) and fuses dequantize -> EMA -> block absmax -> codebook
search -> stochastic rounding -> repack into a single SRAM pass per block.

Processes multiple quantization blocks per CTA (``ROWS_PER_CTA``) using a 2D
tile so even small 4-bit blocks (e.g. ``period=64`` -> 32 pairs) achieve full
warp utilization with dramatically fewer CTA launches.

No GPU-specific constants are hardcoded: block tiling uses
``triton.next_power_of_2`` directly from the runtime block period. Gracefully
falls back to pure PyTorch when Triton is unavailable, inputs are on CPU, or
block geometry is ineligible.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False

_TRITON_DRIVER_OK: Optional[bool] = None


def _triton_driver_ready() -> bool:
    """Lazily verify Triton's active GPU driver initializes (safe fallback on NixOS/minimal hosts)."""
    global _TRITON_DRIVER_OK
    if not TRITON_AVAILABLE:
        return False
    if _TRITON_DRIVER_OK is not None:
        return _TRITON_DRIVER_OK
    try:
        triton.runtime.driver.active.get_current_device()
        _TRITON_DRIVER_OK = True
    except Exception:
        _TRITON_DRIVER_OK = False
    return _TRITON_DRIVER_OK


def can_use_triton(
    tensor: torch.Tensor,
    period: int,
    bits: int,
    max_period: int = 1024,
) -> bool:
    """Return True when the fused Triton path supports this tensor and block layout."""
    if not TRITON_AVAILABLE or not tensor.is_cuda or not _triton_driver_ready():
        return False
    if bits not in (4, 8):
        return False
    if period <= 0 or period > max_period:
        return False
    if tensor.numel() % period != 0:
        return False
    if bits == 4 and period % 2 != 0:
        return False
    return True


def _rows_per_cta(block_cols: int) -> int:
    """Choose a power-of-2 number of blocks per CTA targeting ~256 active lanes."""
    if block_cols >= 256:
        return 1
    return min(16, max(1, 256 // block_cols))


if TRITON_AVAILABLE:

    @triton.jit
    def _cb_search_and_quant(
        val,
        cb_ptr,
        global_offs,
        seed,
        K: tl.constexpr,
        N_STEPS: tl.constexpr,
        STOCHASTIC: tl.constexpr,
    ):
        """Binary-search sorted codebook ``cb_ptr[0..K-1]`` in registers.

        Returns ``(chosen_index_int32, chosen_centroid_fp32)``.
        """
        lo = tl.zeros(val.shape, dtype=tl.int32)
        hi = tl.full(val.shape, K - 1, dtype=tl.int32)
        for _ in range(N_STEPS):
            mid = (lo + hi) >> 1
            c_mid = tl.load(cb_ptr + mid)
            go_right = c_mid < val
            lo = tl.where(go_right, mid + 1, lo)
            hi = tl.where(go_right, hi, mid)

        idx_hi = tl.minimum(lo, K - 1)
        idx_lo = tl.maximum(idx_hi - 1, 0)
        c_lo = tl.load(cb_ptr + idx_lo)
        c_hi = tl.load(cb_ptr + idx_hi)

        if STOCHASTIC:
            span = c_hi - c_lo
            p_hi = tl.where(span > 0.0, (val - c_lo) / tl.maximum(span, 1e-30), 0.0)
            p_hi = tl.minimum(tl.maximum(p_hi, 0.0), 1.0)
            u = tl.rand(seed, global_offs)
            pick_hi = u < p_hi
        else:
            pick_hi = tl.abs(val - c_hi) < tl.abs(val - c_lo)

        chosen_idx = tl.where(pick_hi, idx_hi, idx_lo)
        chosen_val = tl.where(pick_hi, c_hi, c_lo)
        return chosen_idx, chosen_val

    @triton.jit
    def _fused_ema_quantize_8bit_kernel(
        idx_ptr,
        scale_ptr,
        cb_ptr,
        grad_ptr,
        out_ptr,
        num_blocks,
        beta1,
        one_minus_beta1,
        seed,
        period: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        K: tl.constexpr,
        N_STEPS: tl.constexpr,
        IS_INIT: tl.constexpr,
        STOCHASTIC: tl.constexpr,
        WRITE_OUT: tl.constexpr,
    ):
        pid = tl.program_id(0)
        row_ids = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        col_offs = tl.arange(0, BLOCK_SIZE)
        row_mask = row_ids < num_blocks
        col_mask = col_offs < period
        mask = row_mask[:, None] & col_mask[None, :]
        global_offs = row_ids[:, None] * period + col_offs[None, :]

        g = tl.load(grad_ptr + global_offs, mask=mask, other=0.0).to(tl.float32)
        if IS_INIT:
            new_m = one_minus_beta1 * g
        else:
            old_idx = tl.load(idx_ptr + global_offs, mask=mask, other=0).to(tl.int32)
            old_scale = tl.load(scale_ptr + row_ids, mask=row_mask, other=0.0).to(tl.float32)
            old_m = tl.load(cb_ptr + old_idx, mask=mask, other=0.0) * old_scale[:, None]
            new_m = beta1 * old_m + one_minus_beta1 * g

        abs_m = tl.where(mask, tl.abs(new_m), 0.0)
        new_scale = tl.max(abs_m, axis=1)
        inv_scale = tl.where(new_scale > 0.0, 1.0 / tl.maximum(new_scale, 1e-38), 0.0)
        norm = tl.minimum(tl.maximum(new_m * inv_scale[:, None], -1.0), 1.0)

        chosen_idx, chosen_c = _cb_search_and_quant(
            norm,
            cb_ptr,
            global_offs,
            seed,
            K=K,
            N_STEPS=N_STEPS,
            STOCHASTIC=STOCHASTIC,
        )

        tl.store(idx_ptr + global_offs, chosen_idx.to(tl.uint8), mask=mask)
        tl.store(scale_ptr + row_ids, new_scale, mask=row_mask)
        if WRITE_OUT:
            tl.store(
                out_ptr + global_offs,
                (chosen_c * new_scale[:, None]).to(out_ptr.dtype.element_ty),
                mask=mask,
            )

    @triton.jit
    def _fused_ema_quantize_4bit_kernel(
        packed_ptr,
        scale_ptr,
        cb_ptr,
        grad_ptr,
        out_ptr,
        num_blocks,
        beta1,
        one_minus_beta1,
        seed,
        half_period: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        K: tl.constexpr,
        N_STEPS: tl.constexpr,
        IS_INIT: tl.constexpr,
        STOCHASTIC: tl.constexpr,
        WRITE_OUT: tl.constexpr,
    ):
        """Multi-row pair-per-thread 4-bit kernel: each lane processes (even, odd) elements."""
        pid = tl.program_id(0)
        row_ids = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        col_offs = tl.arange(0, BLOCK_HALF)
        row_mask = row_ids < num_blocks
        col_mask = col_offs < half_period
        mask = row_mask[:, None] & col_mask[None, :]
        byte_offs = row_ids[:, None] * half_period + col_offs[None, :]
        elem_even = byte_offs * 2
        elem_odd = elem_even + 1

        g0 = tl.load(grad_ptr + elem_even, mask=mask, other=0.0).to(tl.float32)
        g1 = tl.load(grad_ptr + elem_odd, mask=mask, other=0.0).to(tl.float32)

        if IS_INIT:
            m0 = one_minus_beta1 * g0
            m1 = one_minus_beta1 * g1
        else:
            packed_old = tl.load(packed_ptr + byte_offs, mask=mask, other=0).to(tl.int32)
            idx0_old = packed_old & 0x0F
            idx1_old = (packed_old >> 4) & 0x0F
            old_scale = tl.load(scale_ptr + row_ids, mask=row_mask, other=0.0).to(tl.float32)
            os_2d = old_scale[:, None]
            m0 = (
                beta1 * (tl.load(cb_ptr + idx0_old, mask=mask, other=0.0) * os_2d)
                + one_minus_beta1 * g0
            )
            m1 = (
                beta1 * (tl.load(cb_ptr + idx1_old, mask=mask, other=0.0) * os_2d)
                + one_minus_beta1 * g1
            )

        pair_abs = tl.where(mask, tl.maximum(tl.abs(m0), tl.abs(m1)), 0.0)
        new_scale = tl.max(pair_abs, axis=1)
        inv_scale = tl.where(new_scale > 0.0, 1.0 / tl.maximum(new_scale, 1e-38), 0.0)
        is_2d = inv_scale[:, None]
        n0 = tl.minimum(tl.maximum(m0 * is_2d, -1.0), 1.0)
        n1 = tl.minimum(tl.maximum(m1 * is_2d, -1.0), 1.0)

        idx0, c0 = _cb_search_and_quant(
            n0,
            cb_ptr,
            elem_even,
            seed,
            K=K,
            N_STEPS=N_STEPS,
            STOCHASTIC=STOCHASTIC,
        )
        idx1, c1 = _cb_search_and_quant(
            n1,
            cb_ptr,
            elem_odd,
            seed,
            K=K,
            N_STEPS=N_STEPS,
            STOCHASTIC=STOCHASTIC,
        )

        packed_new = (idx0 | (idx1 << 4)).to(tl.uint8)
        tl.store(packed_ptr + byte_offs, packed_new, mask=mask)
        tl.store(scale_ptr + row_ids, new_scale, mask=row_mask)
        if WRITE_OUT:
            ns_2d = new_scale[:, None]
            tl.store(
                out_ptr + elem_even,
                (c0 * ns_2d).to(out_ptr.dtype.element_ty),
                mask=mask,
            )
            tl.store(
                out_ptr + elem_odd,
                (c1 * ns_2d).to(out_ptr.dtype.element_ty),
                mask=mask,
            )

    @triton.jit
    def _fused_quantize_8bit_kernel(
        x_ptr,
        idx_ptr,
        scale_ptr,
        cb_ptr,
        num_blocks,
        seed,
        period: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        K: tl.constexpr,
        N_STEPS: tl.constexpr,
        STOCHASTIC: tl.constexpr,
    ):
        pid = tl.program_id(0)
        row_ids = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        col_offs = tl.arange(0, BLOCK_SIZE)
        row_mask = row_ids < num_blocks
        col_mask = col_offs < period
        mask = row_mask[:, None] & col_mask[None, :]
        global_offs = row_ids[:, None] * period + col_offs[None, :]

        x = tl.load(x_ptr + global_offs, mask=mask, other=0.0).to(tl.float32)
        new_scale = tl.max(tl.where(mask, tl.abs(x), 0.0), axis=1)
        inv_scale = tl.where(new_scale > 0.0, 1.0 / tl.maximum(new_scale, 1e-38), 0.0)
        norm = tl.minimum(tl.maximum(x * inv_scale[:, None], -1.0), 1.0)

        chosen_idx, _ = _cb_search_and_quant(
            norm,
            cb_ptr,
            global_offs,
            seed,
            K=K,
            N_STEPS=N_STEPS,
            STOCHASTIC=STOCHASTIC,
        )
        tl.store(idx_ptr + global_offs, chosen_idx.to(tl.uint8), mask=mask)
        tl.store(scale_ptr + row_ids, new_scale, mask=row_mask)

    @triton.jit
    def _fused_quantize_4bit_kernel(
        x_ptr,
        packed_ptr,
        scale_ptr,
        cb_ptr,
        num_blocks,
        seed,
        half_period: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        K: tl.constexpr,
        N_STEPS: tl.constexpr,
        STOCHASTIC: tl.constexpr,
    ):
        pid = tl.program_id(0)
        row_ids = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        col_offs = tl.arange(0, BLOCK_HALF)
        row_mask = row_ids < num_blocks
        col_mask = col_offs < half_period
        mask = row_mask[:, None] & col_mask[None, :]
        byte_offs = row_ids[:, None] * half_period + col_offs[None, :]
        elem_even = byte_offs * 2
        elem_odd = elem_even + 1

        x0 = tl.load(x_ptr + elem_even, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(x_ptr + elem_odd, mask=mask, other=0.0).to(tl.float32)
        pair_abs = tl.where(mask, tl.maximum(tl.abs(x0), tl.abs(x1)), 0.0)
        new_scale = tl.max(pair_abs, axis=1)
        inv_scale = tl.where(new_scale > 0.0, 1.0 / tl.maximum(new_scale, 1e-38), 0.0)
        is_2d = inv_scale[:, None]
        n0 = tl.minimum(tl.maximum(x0 * is_2d, -1.0), 1.0)
        n1 = tl.minimum(tl.maximum(x1 * is_2d, -1.0), 1.0)

        idx0, _ = _cb_search_and_quant(
            n0,
            cb_ptr,
            elem_even,
            seed,
            K=K,
            N_STEPS=N_STEPS,
            STOCHASTIC=STOCHASTIC,
        )
        idx1, _ = _cb_search_and_quant(
            n1,
            cb_ptr,
            elem_odd,
            seed,
            K=K,
            N_STEPS=N_STEPS,
            STOCHASTIC=STOCHASTIC,
        )
        tl.store(packed_ptr + byte_offs, (idx0 | (idx1 << 4)).to(tl.uint8), mask=mask)
        tl.store(scale_ptr + row_ids, new_scale, mask=row_mask)

    @triton.jit
    def _fused_dequantize_8bit_kernel(
        idx_ptr,
        scale_ptr,
        cb_ptr,
        out_ptr,
        num_blocks,
        period: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
    ):
        pid = tl.program_id(0)
        row_ids = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        col_offs = tl.arange(0, BLOCK_SIZE)
        row_mask = row_ids < num_blocks
        col_mask = col_offs < period
        mask = row_mask[:, None] & col_mask[None, :]
        global_offs = row_ids[:, None] * period + col_offs[None, :]

        idx = tl.load(idx_ptr + global_offs, mask=mask, other=0).to(tl.int32)
        scale = tl.load(scale_ptr + row_ids, mask=row_mask, other=0.0).to(tl.float32)
        val = tl.load(cb_ptr + idx, mask=mask, other=0.0) * scale[:, None]
        tl.store(out_ptr + global_offs, val.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _fused_dequantize_4bit_kernel(
        packed_ptr,
        scale_ptr,
        cb_ptr,
        out_ptr,
        num_blocks,
        half_period: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
    ):
        pid = tl.program_id(0)
        row_ids = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        col_offs = tl.arange(0, BLOCK_HALF)
        row_mask = row_ids < num_blocks
        col_mask = col_offs < half_period
        mask = row_mask[:, None] & col_mask[None, :]
        byte_offs = row_ids[:, None] * half_period + col_offs[None, :]
        elem_even = byte_offs * 2
        elem_odd = elem_even + 1

        packed = tl.load(packed_ptr + byte_offs, mask=mask, other=0).to(tl.int32)
        idx0 = packed & 0x0F
        idx1 = (packed >> 4) & 0x0F
        scale = tl.load(scale_ptr + row_ids, mask=row_mask, other=0.0).to(tl.float32)
        s_2d = scale[:, None]
        v0 = tl.load(cb_ptr + idx0, mask=mask, other=0.0) * s_2d
        v1 = tl.load(cb_ptr + idx1, mask=mask, other=0.0) * s_2d
        tl.store(out_ptr + elem_even, v0.to(out_ptr.dtype.element_ty), mask=mask)
        tl.store(out_ptr + elem_odd, v1.to(out_ptr.dtype.element_ty), mask=mask)


def fused_ema_quantize_triton(
    indices: torch.Tensor,
    scales: torch.Tensor,
    codebook: torch.Tensor,
    grad: torch.Tensor,
    beta1: float,
    out_ema: Optional[torch.Tensor],
    *,
    period: int,
    bits: int,
    is_init: bool,
    stochastic_rounding: bool,
    seed: int = 0,
) -> Optional[torch.Tensor]:
    """Run fused dequantize -> EMA -> block absmax -> quantize (and optional output).

    Modifies ``indices`` and ``scales`` in-place. When ``out_ema`` is provided,
    writes the reconstructed quantized EMA directly into ``out_ema`` in a single
    SRAM pass with zero ``int64`` temporaries.
    """
    g_c = grad.contiguous()
    cb_c = codebook.contiguous()
    num_blocks = g_c.numel() // period
    k_levels = int(cb_c.numel())
    n_steps = max(1, math.ceil(math.log2(k_levels)))
    write_out = out_ema is not None
    out_buf = out_ema if out_ema is not None else g_c

    if bits == 4:
        half_period = period // 2
        block_half = triton.next_power_of_2(half_period)
        rows_per_cta = _rows_per_cta(block_half)
        grid = (triton.cdiv(num_blocks, rows_per_cta),)
        _fused_ema_quantize_4bit_kernel[grid](
            indices,
            scales,
            cb_c,
            g_c,
            out_buf,
            num_blocks,
            float(beta1),
            float(1.0 - beta1),
            int(seed),
            half_period=half_period,
            BLOCK_HALF=block_half,
            ROWS_PER_CTA=rows_per_cta,
            K=k_levels,
            N_STEPS=n_steps,
            IS_INIT=is_init,
            STOCHASTIC=stochastic_rounding,
            WRITE_OUT=write_out,
        )
    else:
        block_size = triton.next_power_of_2(period)
        rows_per_cta = _rows_per_cta(block_size)
        grid = (triton.cdiv(num_blocks, rows_per_cta),)
        _fused_ema_quantize_8bit_kernel[grid](
            indices,
            scales,
            cb_c,
            g_c,
            out_buf,
            num_blocks,
            float(beta1),
            float(1.0 - beta1),
            int(seed),
            period=period,
            BLOCK_SIZE=block_size,
            ROWS_PER_CTA=rows_per_cta,
            K=k_levels,
            N_STEPS=n_steps,
            IS_INIT=is_init,
            STOCHASTIC=stochastic_rounding,
            WRITE_OUT=write_out,
        )
    return out_ema


def fused_quantize_triton(
    x: torch.Tensor,
    period: int,
    codebook: torch.Tensor,
    *,
    bits: int,
    stochastic_rounding: bool,
    seed: int = 0,
    indices_out: Optional[torch.Tensor] = None,
    scales_out: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused Triton blockwise quantizer returning ``(indices_uint8, scales_fp32)``."""
    x_c = x.contiguous()
    cb_c = codebook.contiguous()
    numel = x_c.numel()
    num_blocks = numel // period
    k_levels = int(cb_c.numel())
    n_steps = max(1, math.ceil(math.log2(k_levels)))

    if indices_out is None:
        packed_len = (numel + 1) // 2 if bits == 4 else numel
        indices_out = torch.empty(packed_len, device=x_c.device, dtype=torch.uint8)
    if scales_out is None:
        scales_out = torch.empty(num_blocks, device=x_c.device, dtype=torch.float32)

    if bits == 4:
        half_period = period // 2
        block_half = triton.next_power_of_2(half_period)
        rows_per_cta = _rows_per_cta(block_half)
        grid = (triton.cdiv(num_blocks, rows_per_cta),)
        _fused_quantize_4bit_kernel[grid](
            x_c,
            indices_out,
            scales_out,
            cb_c,
            num_blocks,
            int(seed),
            half_period=half_period,
            BLOCK_HALF=block_half,
            ROWS_PER_CTA=rows_per_cta,
            K=k_levels,
            N_STEPS=n_steps,
            STOCHASTIC=stochastic_rounding,
        )
    else:
        block_size = triton.next_power_of_2(period)
        rows_per_cta = _rows_per_cta(block_size)
        grid = (triton.cdiv(num_blocks, rows_per_cta),)
        _fused_quantize_8bit_kernel[grid](
            x_c,
            indices_out,
            scales_out,
            cb_c,
            num_blocks,
            int(seed),
            period=period,
            BLOCK_SIZE=block_size,
            ROWS_PER_CTA=rows_per_cta,
            K=k_levels,
            N_STEPS=n_steps,
            STOCHASTIC=stochastic_rounding,
        )
    return indices_out, scales_out


def fused_dequantize_triton(
    indices: torch.Tensor,
    scales: torch.Tensor,
    codebook: torch.Tensor,
    shape: torch.Size,
    dtype: torch.dtype,
    *,
    bits: int,
) -> torch.Tensor:
    """Fused Triton blockwise dequantizer returning a tensor of ``(shape, dtype)``."""
    numel = math.prod(shape)
    num_blocks = scales.numel()
    period = numel // num_blocks
    cb_c = codebook.contiguous()
    out = torch.empty(shape, device=indices.device, dtype=dtype)

    if bits == 4:
        half_period = period // 2
        block_half = triton.next_power_of_2(half_period)
        rows_per_cta = _rows_per_cta(block_half)
        grid = (triton.cdiv(num_blocks, rows_per_cta),)
        _fused_dequantize_4bit_kernel[grid](
            indices.contiguous(),
            scales.contiguous(),
            cb_c,
            out,
            num_blocks,
            half_period=half_period,
            BLOCK_HALF=block_half,
            ROWS_PER_CTA=rows_per_cta,
        )
    else:
        block_size = triton.next_power_of_2(period)
        rows_per_cta = _rows_per_cta(block_size)
        grid = (triton.cdiv(num_blocks, rows_per_cta),)
        _fused_dequantize_8bit_kernel[grid](
            indices.contiguous(),
            scales.contiguous(),
            cb_c,
            out,
            num_blocks,
            period=period,
            BLOCK_SIZE=block_size,
            ROWS_PER_CTA=rows_per_cta,
        )
    return out
