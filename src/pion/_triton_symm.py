"""Hardware-agnostic symmetric Triton GEMM kernels for fast Newton-Schulz.

Inside Newton-Schulz, both ``G = X @ X^T`` and ``G @ G^T`` are symmetric.
Standard ``torch.mm`` / ``torch.addmm`` compute both upper and lower triangles
redundantly. These kernels skip strictly lower-triangular tiles
(``pid_m > pid_n``) and mirror each off-diagonal tile ``(pid_m, pid_n)`` to
``(pid_n, pid_m)`` in the epilogue, cutting GEMM FLOPs nearly in half.

Zero GPU-specific constants are hardcoded: ``@triton.autotune`` selects the
fastest square tile configuration at runtime on each device. Falls back cleanly
to ``torch.mm`` / ``torch.addmm`` when Triton/CUDA is unavailable or inputs are
ineligible.
"""

from __future__ import annotations

from typing import Optional

import torch

from ._triton_compression import TRITON_AVAILABLE, _triton_driver_ready

if TRITON_AVAILABLE:
    import triton
    import triton.language as tl


def can_use_symm_triton(x: torch.Tensor, min_dim: int = 512) -> bool:
    """Return True when symmetric Triton ``XX^T`` kernels are eligible for ``x``."""
    if not TRITON_AVAILABLE or not x.is_cuda or not _triton_driver_ready():
        return False
    if x.ndim != 2:
        return False
    if x.dtype != torch.bfloat16:
        return False
    if x.shape[0] < min_dim:
        return False
    return True


if TRITON_AVAILABLE:

    def _symm_autotune_configs():
        return [
            triton.Config({"BLOCK_M": 64, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=3, num_warps=4),
            triton.Config({"BLOCK_M": 64, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=3, num_warps=4),
            triton.Config({"BLOCK_M": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=3, num_warps=8),
            triton.Config({"BLOCK_M": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=3, num_warps=8),
        ]

    @triton.autotune(configs=_symm_autotune_configs(), key=["M", "K"])
    @triton.jit
    def _symm_xxt_kernel(
        x_ptr,
        c_ptr,
        M,
        K,
        stride_xm,
        stride_xk,
        stride_cm,
        stride_cn,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        """Compute symmetric ``C = X @ X^T`` using upper-triangular tiles only."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        if pid_m > pid_n:
            return

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_k = tl.arange(0, BLOCK_K)
        mask_m = offs_m < M
        mask_n = offs_n < M

        acc = tl.zeros((BLOCK_M, BLOCK_M), dtype=tl.float32)
        for k_start in range(0, K, BLOCK_K):
            k_offs = k_start + offs_k
            mask_k = k_offs < K
            a = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + k_offs[None, :] * stride_xk,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            b = tl.load(
                x_ptr + offs_n[:, None] * stride_xm + k_offs[None, :] * stride_xk,
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            )
            acc = tl.dot(a, tl.trans(b), acc)

        res = acc.to(c_ptr.dtype.element_ty)
        tl.store(
            c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
            res,
            mask=mask_m[:, None] & mask_n[None, :],
        )
        if pid_m != pid_n:
            tl.store(
                c_ptr + offs_n[:, None] * stride_cm + offs_m[None, :] * stride_cn,
                tl.trans(res),
                mask=mask_n[:, None] & mask_m[None, :],
            )

    @triton.autotune(configs=_symm_autotune_configs(), key=["M", "K"])
    @triton.jit
    def _symm_xxt_add_kernel(
        x_ptr,
        c_ptr,
        M,
        K,
        stride_xm,
        stride_xk,
        stride_cm,
        stride_cn,
        beta,
        alpha,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        """Compute symmetric ``C = beta * X + alpha * (X @ X^T)`` in one fused pass."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        if pid_m > pid_n:
            return

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_k = tl.arange(0, BLOCK_K)
        mask_m = offs_m < M
        mask_n = offs_n < M

        acc = tl.zeros((BLOCK_M, BLOCK_M), dtype=tl.float32)
        for k_start in range(0, K, BLOCK_K):
            k_offs = k_start + offs_k
            mask_k = k_offs < K
            a = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + k_offs[None, :] * stride_xk,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            b = tl.load(
                x_ptr + offs_n[:, None] * stride_xm + k_offs[None, :] * stride_xk,
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            )
            acc = tl.dot(a, tl.trans(b), acc)

        x_tile = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + offs_n[None, :] * stride_xk,
            mask=mask_m[:, None] & mask_n[None, :],
            other=0.0,
        ).to(tl.float32)
        res = (beta * x_tile + alpha * acc).to(c_ptr.dtype.element_ty)
        tl.store(
            c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
            res,
            mask=mask_m[:, None] & mask_n[None, :],
        )
        if pid_m != pid_n:
            tl.store(
                c_ptr + offs_n[:, None] * stride_cm + offs_m[None, :] * stride_cn,
                tl.trans(res),
                mask=mask_n[:, None] & mask_m[None, :],
            )

    @triton.autotune(configs=_symm_autotune_configs(), key=["M", "K"])
    @triton.jit
    def _skew_addmm_kernel(
        b_ptr,
        x_ptr,
        c_ptr,
        M,
        K,
        stride_bm,
        stride_bk,
        stride_xm,
        stride_xk,
        stride_cm,
        stride_cn,
        beta,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        """Compute skew-symmetric ``C = beta * X + B @ X`` using upper-triangular tiles.

        Valid when ``B`` is symmetric and ``X`` is skew-symmetric and commutes with
        ``B`` (guaranteed for ``B = b(XX^T) + c(XX^T)^2`` in Newton-Schulz).
        Diagonal tiles are anti-symmetrized in registers for bit-exact skew-symmetry.
        """
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        if pid_m > pid_n:
            return

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_k = tl.arange(0, BLOCK_K)
        mask_m = offs_m < M
        mask_n = offs_n < M

        acc = tl.zeros((BLOCK_M, BLOCK_M), dtype=tl.float32)
        for k_start in range(0, K, BLOCK_K):
            k_offs = k_start + offs_k
            mask_k = k_offs < K
            a = tl.load(
                b_ptr + offs_m[:, None] * stride_bm + k_offs[None, :] * stride_bk,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            b = tl.load(
                x_ptr + k_offs[:, None] * stride_xm + offs_n[None, :] * stride_xk,
                mask=mask_k[:, None] & mask_n[None, :],
                other=0.0,
            )
            acc = tl.dot(a, b, acc)

        x_tile = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + offs_n[None, :] * stride_xk,
            mask=mask_m[:, None] & mask_n[None, :],
            other=0.0,
        ).to(tl.float32)
        val = beta * x_tile + acc
        if pid_m == pid_n:
            val = 0.5 * (val - tl.trans(val))
        res = val.to(c_ptr.dtype.element_ty)

        tl.store(
            c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
            res,
            mask=mask_m[:, None] & mask_n[None, :],
        )
        if pid_m != pid_n:
            tl.store(
                c_ptr + offs_n[:, None] * stride_cm + offs_m[None, :] * stride_cn,
                tl.trans(-res),
                mask=mask_n[:, None] & mask_m[None, :],
            )


def symm_xxt(x: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Compute symmetric ``X @ X^T`` via Triton (or fallback to ``torch.mm``)."""
    m, k = x.shape
    if not can_use_symm_triton(x, min_dim=1):
        return x @ x.t()
    if out is None:
        out = torch.empty((m, m), device=x.device, dtype=x.dtype)

    def grid(meta):
        return (triton.cdiv(m, meta["BLOCK_M"]), triton.cdiv(m, meta["BLOCK_M"]))

    _symm_xxt_kernel[grid](
        x,
        out,
        m,
        k,
        x.stride(0),
        x.stride(1),
        out.stride(0),
        out.stride(1),
    )
    return out


def symm_xxt_add(
    x: torch.Tensor,
    beta: float,
    alpha: float,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute symmetric ``beta * X + alpha * (X @ X^T)`` via Triton (or ``torch.addmm``)."""
    m, k = x.shape
    if m != k or not can_use_symm_triton(x, min_dim=1):
        return torch.addmm(x, x, x.t(), beta=beta, alpha=alpha)
    if out is None:
        out = torch.empty((m, m), device=x.device, dtype=x.dtype)

    def grid(meta):
        return (triton.cdiv(m, meta["BLOCK_M"]), triton.cdiv(m, meta["BLOCK_M"]))

    _symm_xxt_add_kernel[grid](
        x,
        out,
        m,
        k,
        x.stride(0),
        x.stride(1),
        out.stride(0),
        out.stride(1),
        float(beta),
        float(alpha),
    )
    return out


def skew_addmm(
    x: torch.Tensor,
    b_mat: torch.Tensor,
    beta: float,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute skew-symmetric ``beta * X + B @ X`` via Triton (or ``torch.addmm``)."""
    m, k = x.shape
    if m != k or not can_use_symm_triton(x, min_dim=1):
        return torch.addmm(x, b_mat, x, beta=beta)
    if out is None:
        out = torch.empty((m, m), device=x.device, dtype=x.dtype)

    def grid(meta):
        return (triton.cdiv(m, meta["BLOCK_M"]), triton.cdiv(m, meta["BLOCK_M"]))

    _skew_addmm_kernel[grid](
        b_mat,
        x,
        out,
        m,
        k,
        b_mat.stride(0),
        b_mat.stride(1),
        x.stride(0),
        x.stride(1),
        out.stride(0),
        out.stride(1),
        float(beta),
    )
    return out
