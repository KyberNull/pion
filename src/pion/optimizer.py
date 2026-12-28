"""Pure PyTorch Pion optimizer with optional Gefen matrix-state compression.

References:
    - Pion: *A Spectrum-Preserving Optimizer via Orthogonal Equivalence Transformation*
      (arXiv:2605.12492).
    - Gefen: *Optimized Stochastic Optimizer* (arXiv:2606.13894).

Parameter routing:
    - 2D matrix parameters (excluding embeddings, LM heads, and parameters marked
      with ``_pion_skip = True``) are updated by Pion.
    - All non-matrix, 1D (biases, LayerNorm/RMSNorm), embedding, and LM head
      parameters are always routed to decoupled AdamW.

Second moment:
    Pion does **not** require a second moment (``use_second_momentum=False`` by
    default, matching the paper's 1.3B pretraining and GRPO RL recipes). RMS
    generator scaling (or Newton-Schulz ``msign``) controls update magnitude.

Distributed compatibility:
    Because all Pion operations run locally on each 2D tensor, this optimizer works
    out-of-the-box with single CPU/GPU, **DDP**, and **FSDP1** with
    ``use_orig_params=True`` (matching ``verl``). Intra-matrix sharded optimizer
    states (ZeRO-1 / FSDP2 / DTensor) require cross-rank collectives and are not
    part of this module.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.optim import Optimizer

from ._compression import (
    FALLBACK_BLOCK_4BIT,
    FALLBACK_BLOCK_8BIT,
    PERIOD_CAP_4BIT,
    PERIOD_CAP_8BIT,
    build_codebook,
    dequantize_tensor,
    expand_block_variance,
    find_period_by_block_variance,
    normalize_by_block,
    quantize_tensor,
    resolve_scale_period,
    update_block_variance,
)
from ._functional import (
    DEFAULT_NS_COEFFS,
    POLAR_EXPRESS_COEFFS,
    NSCoeffs,
    adamw_step,
    matrix_exp_truncated,
    matrix_exp_truncated_identity,
    newton_schulz,
    scale_generators_rms,
    skew_generators,
)
from ._triton_compression import (
    can_use_triton,
    fused_dequantize_triton,
    fused_ema_quantize_triton,
    fused_quantize_triton,
)

_MOMENTUM_ALIASES = {
    "lie": "lie_lie",
    "lie+lie": "lie_lie",
    "lie-lie": "lie_lie",
    "lie_lie": "lie_lie",
    "ambient": "transported_ambient_ambient",
    "ambient_transport": "transported_ambient_ambient",
    "transported_ambient": "transported_ambient_ambient",
    "transported_ambient+ambient": "transported_ambient_ambient",
    "transported_ambient_ambient": "transported_ambient_ambient",
    "ambient_ambient_transport": "transported_ambient_ambient",
    "ambient_ambient": "transported_ambient_ambient",
    "msign": "msign",
    "ortho_exp": "msign",
    "pion_msign": "msign",
}

_SIDE_ALIASES = {
    "both": "both",
    "bilateral": "both",
    "biside": "both",
    "alternate": "alternate",
    "alternate_update": "alternate",
    "alternating": "alternate",
    "in": "in",
    "right": "in",
    "input": "in",
    "out": "out",
    "left": "out",
    "output": "out",
    "min": "min",
    "smaller": "min",
}

_ADAMW_NAME_TOKENS = (
    "lm_head",
    "embed_tokens",
    "word_embeddings",
    "tok_embeddings",
    "token_embedding",
    "wte",
    "embedding",
)

_PER_HEAD_NAME_TOKENS = (
    "q_proj",
    "k_proj",
    "v_proj",
    ".query.",
    ".key.",
    ".value.",
)


def route_to_adamw_by_name(param_name: str) -> bool:
    """Return True when a named 2D parameter should use AdamW instead of Pion.

    Matches token embeddings and output LM heads (``lm_head``, ``embed_tokens``,
    ``word_embeddings``, ``tok_embeddings``, ``token_embedding``, ``wte``,
    ``embedding``).
    """
    if not param_name:
        return False
    lower = param_name.lower()
    return any(tok in lower for tok in _ADAMW_NAME_TOKENS)


def tag_parameters_for_pion(
    module: nn.Module,
    *,
    head_dim: Optional[int] = None,
) -> None:
    """Tag 2D module parameters with names and optional per-head attention metadata.

    Call once after constructing a model (before or after FSDP wrap). Parameters
    matching ``q_proj``, ``k_proj``, ``v_proj``, ``.query.``, ``.key.``, or
    ``.value.`` receive ``_pion_per_head = True`` and ``_pion_head_dim = head_dim``
    when ``head_dim > 0``, so Pion updates each attention head slice independently.

    Directly compatible with ``verl`` / Hugging Face transformer layouts.
    """
    for name, param in module.named_parameters():
        if param.dim() != 2:
            continue
        setattr(param, "_pion_param_name", name)

        if head_dim is None or int(head_dim) <= 0:
            continue
        if not (name.endswith(".weight") or name.endswith(".weight_orig")):
            continue
        if any(tok in name for tok in _PER_HEAD_NAME_TOKENS):
            setattr(param, "_pion_per_head", True)
            setattr(param, "_pion_head_dim", int(head_dim))


def _resolve_momentum(mode: str) -> str:
    key = str(mode).strip().lower()
    resolved = _MOMENTUM_ALIASES.get(key)
    if resolved is None:
        raise ValueError(
            f"Unsupported momentum mode: {mode!r}. "
            "Expected 'lie_lie', 'transported_ambient_ambient', or 'msign'."
        )
    return resolved


def _resolve_side(side: str) -> str:
    key = str(side).strip().lower()
    resolved = _SIDE_ALIASES.get(key)
    if resolved is None:
        raise ValueError(
            f"Unsupported update_side: {side!r}. "
            "Expected 'both', 'alternate', 'in', 'out', or 'min'."
        )
    return resolved


def _effective_side(configured_side: str, step: int) -> str:
    if configured_side != "alternate":
        return configured_side
    return "in" if (step % 2 == 1) else "out"


def _compression_caps(bits: int) -> Tuple[int, int]:
    """Return ``(max_period, fallback_block_size)`` tuned for ``bits``."""
    if bits == 4:
        return PERIOD_CAP_4BIT, FALLBACK_BLOCK_4BIT
    return PERIOD_CAP_8BIT, FALLBACK_BLOCK_8BIT


def _resolve_stochastic_rounding(setting: Optional[bool], bits: int) -> bool:
    """Default stochastic rounding to ``True`` for 4-bit and ``False`` for 8-bit."""
    if setting is not None:
        return bool(setting)
    return bits == 4


def _is_pion_candidate(p: torch.Tensor) -> bool:
    if p.ndim != 2:
        return False
    if getattr(p, "_pion_skip", False):
        return False
    name = str(getattr(p, "_pion_param_name", "") or "")
    return not route_to_adamw_by_name(name)


def _normalize_param_groups(
    params: Iterable[Any],
    *,
    lr: float,
    adamw_lr: Optional[float],
    weight_decay: float,
    adamw_weight_decay: Optional[float],
    betas: Tuple[float, float],
    eps: float,
    momentum: str,
    use_second_momentum: bool,
    update_side: str,
    scaling: str,
    rms: float,
    degree: int,
    msign_lambda: float,
    ns_steps: int,
    ns_coeffs: Tuple[float, float, float],
    ns_eps: float,
    ns_use_bf16: bool,
    use_fp8: bool,
    head_dim: Optional[int],
    compress_state: bool,
    compress_bits: int,
    stochastic_rounding: Optional[bool],
    codebook_refresh_interval: int,
) -> List[Dict[str, Any]]:
    resolved_adamw_lr = float(lr if adamw_lr is None else adamw_lr)
    resolved_adamw_wd = float(weight_decay if adamw_weight_decay is None else adamw_weight_decay)

    raw = list(params)
    if not raw:
        return []

    def _pion_defaults(override: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        g: Dict[str, Any] = {
            "use_pion": True,
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
            "momentum": momentum,
            "use_second_momentum": use_second_momentum,
            "update_side": update_side,
            "scaling": scaling,
            "rms": rms,
            "degree": degree,
            "msign_lambda": msign_lambda,
            "ns_steps": ns_steps,
            "ns_coeffs": ns_coeffs,
            "ns_eps": ns_eps,
            "ns_use_bf16": ns_use_bf16,
            "use_fp8": use_fp8,
            "head_dim": head_dim,
            "compress_state": compress_state,
            "compress_bits": compress_bits,
            "stochastic_rounding": stochastic_rounding,
            "codebook_refresh_interval": codebook_refresh_interval,
        }
        if override:
            for k, v in override.items():
                if k != "params":
                    g[k] = v
        return g

    def _adamw_defaults(override: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        g: Dict[str, Any] = {
            "use_pion": False,
            "lr": resolved_adamw_lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": resolved_adamw_wd,
        }
        if override:
            for k, v in override.items():
                if k != "params":
                    g[k] = v
        return g

    groups: List[Dict[str, Any]] = []
    if isinstance(raw[0], dict):
        for entry in raw:
            if not isinstance(entry, dict):
                raise TypeError("Parameter groups must all be dicts when passing group dicts.")
            entry_params = list(entry["params"])
            if not entry_params:
                continue
            if "use_pion" in entry:
                if entry["use_pion"]:
                    g = _pion_defaults(entry)
                    g["params"] = entry_params
                    groups.append(g)
                else:
                    g = _adamw_defaults(entry)
                    g["params"] = entry_params
                    groups.append(g)
            else:
                pion_ps = [p for p in entry_params if _is_pion_candidate(p)]
                adamw_ps = [p for p in entry_params if not _is_pion_candidate(p)]
                if pion_ps:
                    g = _pion_defaults(entry)
                    g["use_pion"] = True
                    g["params"] = pion_ps
                    groups.append(g)
                if adamw_ps:
                    g = _adamw_defaults(entry)
                    g["use_pion"] = False
                    g["params"] = adamw_ps
                    groups.append(g)
        return groups

    # Raw iterable of Parameters or (name, Parameter) pairs
    pion_ps: List[torch.Tensor] = []
    adamw_ps: List[torch.Tensor] = []
    for item in raw:
        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
            name, p = item
            if getattr(p, "_pion_param_name", None) is None:
                setattr(p, "_pion_param_name", name)
        else:
            p = item
        if _is_pion_candidate(p):
            pion_ps.append(p)
        else:
            adamw_ps.append(p)

    if pion_ps:
        g = _pion_defaults()
        g["params"] = pion_ps
        groups.append(g)
    if adamw_ps:
        g = _adamw_defaults()
        g["params"] = adamw_ps
        groups.append(g)
    return groups


def _store_buffer(
    state: Dict[str, Any],
    prefix: str,
    tensor: torch.Tensor,
    *,
    compress: bool,
    bits: int,
    stochastic_rounding: bool,
    step: int,
    refresh_interval: int,
    ref_for_period: Optional[torch.Tensor] = None,
    shared_codebooks: Optional[Dict[Tuple[int, torch.device], torch.Tensor]] = None,
    seed: int = 0,
) -> None:
    """Write a momentum buffer as ``float32`` or as block-scaled 4/8-bit Gefen state."""
    if not compress:
        state[prefix] = tensor.float()
        return

    max_period, fallback_block = _compression_caps(bits)
    period_key = f"{prefix}_period"
    cb_key = f"{prefix}_codebook"
    if period_key not in state:
        src = ref_for_period if ref_for_period is not None else tensor
        detected = find_period_by_block_variance(
            src,
            max_period=max_period,
            input_is_squared=False,
        )
        scale_period = resolve_scale_period(
            tensor.numel(),
            detected,
            fallback_block_size=fallback_block,
        )
        state[period_key] = scale_period
    else:
        scale_period = int(state[period_key])

    should_refresh = (cb_key not in state) or (
        refresh_interval > 0 and step % refresh_interval == 0
    )
    if should_refresh:
        cache_key = (bits, tensor.device)
        if cb_key not in state and shared_codebooks is not None and cache_key in shared_codebooks:
            state[cb_key] = shared_codebooks[cache_key]
        else:
            norm, _ = normalize_by_block(tensor, scale_period)
            cb = build_codebook(norm, num_levels=1 << bits)
            state[cb_key] = cb
            if shared_codebooks is not None and cb_key not in state:
                shared_codebooks[cache_key] = cb
            elif shared_codebooks is not None and cache_key not in shared_codebooks:
                shared_codebooks[cache_key] = cb

    codebook = state[cb_key]
    if can_use_triton(tensor, scale_period, bits, max_period=max_period):
        indices, scales = fused_quantize_triton(
            tensor,
            scale_period,
            codebook,
            bits=bits,
            stochastic_rounding=stochastic_rounding,
            seed=seed,
            indices_out=state.get(f"{prefix}_q"),
            scales_out=state.get(f"{prefix}_scale"),
        )
    else:
        indices, scales = quantize_tensor(
            tensor,
            scale_period,
            codebook,
            bits=bits,
            stochastic_rounding=stochastic_rounding,
        )
    state[f"{prefix}_q"] = indices
    state[f"{prefix}_scale"] = scales


def _load_buffer(
    state: Dict[str, Any],
    prefix: str,
    shape: torch.Size,
    device: torch.device,
    *,
    compress: bool,
    bits: int,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Read a momentum buffer as ``out_dtype``, returning zeros if not yet initialized."""
    if not compress:
        buf = state.get(prefix)
        if buf is None:
            buf = torch.zeros(shape, device=device, dtype=torch.float32)
            state[prefix] = buf
        return buf

    q_key = f"{prefix}_q"
    if q_key not in state:
        return torch.zeros(shape, device=device, dtype=out_dtype)

    max_period, _ = _compression_caps(bits)
    period = int(state.get(f"{prefix}_period", 1))
    if can_use_triton(state[q_key], period, bits, max_period=max_period):
        return fused_dequantize_triton(
            state[q_key],
            state[f"{prefix}_scale"],
            state[f"{prefix}_codebook"],
            shape,
            out_dtype,
            bits=bits,
        )

    return dequantize_tensor(
        state[q_key],
        state[f"{prefix}_scale"],
        state[f"{prefix}_codebook"],
        shape,
        out_dtype,
        bits=bits,
    )


def _update_second_moment(
    state: Dict[str, Any],
    prefix: str,
    values_sq: torch.Tensor,
    beta2: float,
    *,
    compress: bool,
    bits: int,
) -> torch.Tensor:
    """Update optional second-moment buffer (full ``float32`` or block-shared ``float32``)."""
    if not compress:
        buf = state.get(prefix)
        if buf is None:
            buf = torch.zeros_like(values_sq, dtype=torch.float32)
            state[prefix] = buf
        buf.mul_(beta2).add_(values_sq.float(), alpha=1.0 - beta2)
        return buf

    max_period, fallback_block = _compression_caps(bits)
    period_key = f"{prefix}_period"
    if period_key not in state:
        detected = find_period_by_block_variance(
            values_sq,
            max_period=max_period,
            input_is_squared=True,
        )
        period = resolve_scale_period(
            values_sq.numel(),
            detected,
            fallback_block_size=fallback_block,
        )
        state[period_key] = period
    else:
        period = int(state[period_key])

    v_blocks = state.get(prefix)
    if v_blocks is None:
        v_blocks = torch.zeros(
            values_sq.numel() // period, device=values_sq.device, dtype=torch.float32
        )
        state[prefix] = v_blocks
    update_block_variance(v_blocks, values_sq, beta2, period)
    return expand_block_variance(v_blocks, values_sq.shape, period)


class Pion(Optimizer):
    """Pure PyTorch Pion optimizer (arXiv:2605.12492) with optional Gefen compression.

    Updates 2D weight matrices along the orthogonal-equivalence orbit
    ``W <- exp(A_out) W exp(A_in)`` using skew-symmetric Lie generators ``A_in``,
    ``A_out`` approximated with truncated Taylor exponentials. All non-matrix,
    1D (biases, norms), embedding, and LM head parameters use decoupled AdamW.

    Momentum modes:
        - ``"lie_lie"``:
          Tracks EMA directly on the skew-symmetric Lie factors ``G_in = W^T G - G^T W``
          and ``G_out = G W^T - W G^T``. When ``compress_state=True``, dequantized
          buffers are re-projected to exact skew-symmetry ``0.5 * (M - M^T)`` so
          quantization noise never leaks into singular-value drift.
        - ``"transported_ambient_ambient"``:
          Tracks EMA on ambient gradients ``M`` (shape ``m x n``) and parallel-transports
          ``M`` along the same orthogonal factor applied to ``W``. Most sensitive to
          4-bit quantization because rounding error compounds through transport.
        - ``"msign"``:
          Tracks ambient gradient EMA, projects to skew generators (with ``0.5`` factor),
          orthogonalizes via pure-PyTorch quintic Newton-Schulz, and integrates via
          truncated matrix exponential. Safest mode for 4-bit quantization because
          projection + Newton-Schulz averages out elementwise rounding noise.

    Second moment:
        Pion does **not** require a second moment (``use_second_momentum=False`` by
        default). RMS generator scaling (or Newton-Schulz ``msign``) stabilizes step
        magnitudes across layers without storing ``v``.

    Optional Gefen state compression (arXiv:2606.13894):
        - ``compress_state=True, compress_bits=8`` (default bit width):
          Stores 2D Pion momentum buffers as ``uint8`` codebook indices with per-block
          ``float32`` absmax scales and exact 1D k-means DP codebooks (~4x smaller than
          fp32). Also uses block-shared variance if ``use_second_momentum=True``.
        - ``compress_state=True, compress_bits=4``:
          Packs two 4-bit indices per ``uint8`` byte (~7.5x-7.8x smaller than fp32)
          with a 16-level exact-DP codebook, tighter block caps (``max_period=128``,
          ``fallback_block=64``), and unbiased stochastic rounding enabled by default
          so small EMA updates ``(1 - beta1) * g`` do not stall.

    Args:
        params: Iterable of parameters, ``(name, param)`` pairs, or param-group dicts
            (supporting an optional ``"use_pion": bool`` key per group).
        lr: Learning rate for Pion groups (and default for AdamW groups).
        betas: ``(beta1, beta2)`` EMA coefficients.
        eps: Numerical epsilon for AdamW and optional second-moment division.
        weight_decay: Decoupled weight decay coefficient.
        momentum: ``"lie_lie"``, ``"transported_ambient_ambient"``, or ``"msign"``
            (aliases accepted).
        use_second_momentum: Whether to maintain a second-moment buffer for Pion
            (ignored in ``"msign"`` mode). Default: ``False``.
        update_side: ``"both"``, ``"alternate"``, ``"in"``, or ``"out"`` (aliases accepted).
        scaling: ``"rms"`` (scales induced tangent update to ``lr * rms``) or ``"none"``.
        rms: Target RMS factor when ``scaling="rms"``. Default: ``0.2``.
        degree: Truncation degree of the matrix exponential Taylor series (``>= 1``).
        msign_lambda: Step-size multiplier for ``"msign"`` mode (``eta = lr * msign_lambda``).
        ns_steps: Number of quintic Newton-Schulz iterations for ``"msign"``.
        ns_coeffs: Triple ``(a, b, c)`` for quintic Newton-Schulz.
        ns_eps: Normalization epsilon inside Newton-Schulz. Default: ``1e-7``.
        ns_use_bf16: Use ``bfloat16`` inside Newton-Schulz on CUDA (CPU stays in input dtype).
        use_fp8: Opt-in hardware-agnostic FP8 Tensor Core acceleration via
            ``torch._scaled_mm`` for skew-generator projection, Newton-Schulz, and
            degree-2 skew matrix exponentials (requires CUDA compute capability
            ``>= (8, 9)`` and matrix dims ``>= 256`` divisible by 16).
            Default: ``False``.
        head_dim: Optional attention head dimension enabling per-head updates on parameters
            tagged by :func:`tag_parameters_for_pion`.
        compress_state: Enable Gefen-inspired compression for 2D Pion state buffers.
            Default: ``False``.
        compress_bits: Quantization bit width when ``compress_state=True`` (``4`` or ``8``).
            Default: ``8``.
        stochastic_rounding: Use unbiased stochastic rounding during quantization.
            Defaults to ``True`` when ``compress_bits == 4``, else ``False``.
        codebook_refresh_interval: Rebuild the exact-DP codebook every ``N`` steps
            (``0`` keeps the initial codebook fixed). Default: ``0``.
        adamw_lr: Optional override learning rate for automatically routed AdamW params.
        adamw_weight_decay: Optional override weight decay for AdamW params.

    ``torch.compile`` usage:
        The hot path avoids host-syncing ``.item()`` calls (except on step 1
        initialization or when ``codebook_refresh_interval > 0``) and stores
        ``state["step"]`` as a 0-D ``int64`` tensor (and ``alt_in`` as a 2-state
        bool for ``update_side="alternate"``) to avoid per-step recompilations.
        Run one eager warmup step to initialize lazy optimizer state, then call
        ``torch.compile(opt.step)``.

    Example:
        >>> tag_parameters_for_pion(model, head_dim=64)
        >>> opt = Pion(
        ...     model.parameters(),
        ...     lr=1e-3,
        ...     momentum="msign",
        ...     update_side="alternate",
        ...     compress_state=True,
        ...     compress_bits=4,
        ... )
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-4,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        *,
        momentum: str = "lie_lie",
        use_second_momentum: bool = False,
        update_side: str = "both",
        scaling: str = "rms",
        rms: float = 0.2,
        degree: int = 2,
        msign_lambda: float = 1.0,
        ns_steps: int = 5,
        ns_mode: str = "quintic",
        ns_coeffs: Optional[NSCoeffs] = None,
        ns_eps: float = 1e-7,
        ns_use_bf16: bool = True,
        use_fp8: bool = False,
        head_dim: Optional[int] = None,
        compress_state: bool = False,
        compress_bits: int = 8,
        stochastic_rounding: Optional[bool] = None,
        codebook_refresh_interval: int = 0,
        adamw_lr: Optional[float] = None,
        adamw_weight_decay: Optional[float] = None,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if degree < 1:
            raise ValueError(f"Invalid Taylor degree: {degree}")
        if scaling not in ("rms", "none"):
            raise ValueError(f"Unsupported scaling mode: {scaling!r}. Expected 'rms' or 'none'.")
        if compress_bits not in (4, 8):
            raise ValueError(f"Unsupported compress_bits: {compress_bits}. Expected 4 or 8.")
        if codebook_refresh_interval < 0:
            raise ValueError(
                f"codebook_refresh_interval must be >= 0, got {codebook_refresh_interval}"
            )
        if ns_mode not in ("quintic", "polar_express"):
            raise ValueError(
                f"Unsupported ns_mode: {ns_mode!r}. Expected 'quintic' or 'polar_express'."
            )
        if ns_coeffs is None:
            resolved_ns_coeffs: NSCoeffs = (
                POLAR_EXPRESS_COEFFS if ns_mode == "polar_express" else DEFAULT_NS_COEFFS
            )
        else:
            resolved_ns_coeffs = ns_coeffs

        resolved_momentum = _resolve_momentum(momentum)
        resolved_side = _resolve_side(update_side)

        defaults: Dict[str, Any] = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
            "use_pion": True,
            "momentum": resolved_momentum,
            "use_second_momentum": use_second_momentum,
            "update_side": resolved_side,
            "scaling": scaling,
            "rms": rms,
            "degree": degree,
            "msign_lambda": msign_lambda,
            "ns_steps": ns_steps,
            "ns_coeffs": resolved_ns_coeffs,
            "ns_eps": ns_eps,
            "ns_use_bf16": ns_use_bf16,
            "use_fp8": use_fp8,
            "head_dim": head_dim,
            "compress_state": compress_state,
            "compress_bits": compress_bits,
            "stochastic_rounding": stochastic_rounding,
            "codebook_refresh_interval": codebook_refresh_interval,
        }

        groups = _normalize_param_groups(
            params,
            lr=lr,
            adamw_lr=adamw_lr,
            weight_decay=weight_decay,
            adamw_weight_decay=adamw_weight_decay,
            betas=betas,
            eps=eps,
            momentum=resolved_momentum,
            use_second_momentum=use_second_momentum,
            update_side=resolved_side,
            scaling=scaling,
            rms=rms,
            degree=degree,
            msign_lambda=msign_lambda,
            ns_steps=ns_steps,
            ns_coeffs=resolved_ns_coeffs,
            ns_eps=ns_eps,
            ns_use_bf16=ns_use_bf16,
            use_fp8=use_fp8,
            head_dim=head_dim,
            compress_state=compress_state,
            compress_bits=compress_bits,
            stochastic_rounding=stochastic_rounding,
            codebook_refresh_interval=codebook_refresh_interval,
        )
        super().__init__(groups, defaults)

        # Shared exact-DP codebook cache keyed by (bits, device) so step 1 computes DP once.
        self._shared_codebooks: Dict[Tuple[int, torch.device], torch.Tensor] = {}
        self._triton_seed: int = 0

        # Normalize aliases and validate per-group compression overrides
        for group in self.param_groups:
            if group.get("use_pion", False):
                group["momentum"] = _resolve_momentum(group.get("momentum", resolved_momentum))
                group["update_side"] = _resolve_side(group.get("update_side", resolved_side))
                if group.get("scaling", "rms") not in ("rms", "none"):
                    raise ValueError(f"Unsupported scaling mode: {group['scaling']!r}.")
                if group.get("compress_bits", compress_bits) not in (4, 8):
                    raise ValueError(
                        f"Unsupported compress_bits: {group['compress_bits']}. Expected 4 or 8."
                    )
                if group.get("codebook_refresh_interval", codebook_refresh_interval) < 0:
                    raise ValueError("codebook_refresh_interval must be >= 0.")

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Load optimizer state while preserving exact saved tensor dtypes.

        Prevents PyTorch from downcasting ``float32`` quantization scales,
        codebooks, and accumulator buffers to ``bfloat16`` parameter dtype (and
        silences PyTorch 2.16's ``preserve_state_dtype_on_load`` ``FutureWarning``).
        """
        preserve_ctx = getattr(torch.optim, "preserve_state_dtype_on_load", None)
        if preserve_ctx is not None:
            with preserve_ctx(True):
                super().load_state_dict(state_dict)
        else:
            # Fallback for PyTorch versions without preserve_state_dtype_on_load
            saved_dtypes: Dict[int, Dict[Any, torch.dtype]] = {}
            saved_state = state_dict.get("state", {})
            for idx, pstate in saved_state.items():
                if isinstance(pstate, dict):
                    saved_dtypes[idx] = {
                        k: v.dtype for k, v in pstate.items() if isinstance(v, torch.Tensor)
                    }

            super().load_state_dict(state_dict)

            param_list = [p for group in self.param_groups for p in group["params"]]
            for idx, dtype_map in saved_dtypes.items():
                if idx < len(param_list):
                    p = param_list[idx]
                    pstate = self.state.get(p)
                    if isinstance(pstate, dict):
                        for k, dt in dtype_map.items():
                            val = pstate.get(k)
                            if isinstance(val, torch.Tensor) and val.dtype != dt:
                                pstate[k] = val.to(dtype=dt)

        # Normalize legacy integer step counts to 0-D int64 tensors on parameter device.
        for group in self.param_groups:
            for p in group["params"]:
                pstate = self.state.get(p)
                if not isinstance(pstate, dict) or "step" not in pstate:
                    continue
                step_val = pstate["step"]
                if not isinstance(step_val, torch.Tensor):
                    pstate["step"] = torch.tensor(step_val, dtype=torch.int64, device=p.device)
                if group.get("use_pion", False) and "alt_in" not in pstate:
                    pstate["alt_in"] = bool(int(pstate["step"].item()) % 2 == 1)

    def _compression_opts(self, group: Dict[str, Any]) -> Tuple[bool, int, bool, int]:
        compress = bool(group.get("compress_state", False))
        bits = int(group.get("compress_bits", 8))
        sr = _resolve_stochastic_rounding(group.get("stochastic_rounding"), bits)
        refresh = int(group.get("codebook_refresh_interval", 0))
        return compress, bits, sr, refresh

    def _next_seed(self) -> int:
        self._triton_seed = (self._triton_seed + 1) & 0x7FFFFFFF
        return self._triton_seed

    def _ensure_compressed_state(
        self,
        state: Dict[str, Any],
        prefix: str,
        ref_tensor: torch.Tensor,
        *,
        bits: int,
        step: int,
        refresh_interval: int,
    ) -> Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, bool]:
        """Ensure period, codebook, packed indices, and scales exist in ``state``."""
        max_period, fallback_block = _compression_caps(bits)
        period_key = f"{prefix}_period"
        cb_key = f"{prefix}_codebook"
        q_key = f"{prefix}_q"
        scale_key = f"{prefix}_scale"

        if period_key not in state:
            detected = find_period_by_block_variance(
                ref_tensor,
                max_period=max_period,
                input_is_squared=False,
            )
            scale_period = resolve_scale_period(
                ref_tensor.numel(),
                detected,
                fallback_block_size=fallback_block,
            )
            state[period_key] = scale_period
        else:
            scale_period = int(state[period_key])

        should_refresh = (cb_key not in state) or (
            refresh_interval > 0 and step % refresh_interval == 0
        )
        if should_refresh:
            cache_key = (bits, ref_tensor.device)
            if cb_key not in state and cache_key in self._shared_codebooks:
                state[cb_key] = self._shared_codebooks[cache_key]
            else:
                norm, _ = normalize_by_block(ref_tensor, scale_period)
                cb = build_codebook(norm, num_levels=1 << bits)
                state[cb_key] = cb
                if cache_key not in self._shared_codebooks:
                    self._shared_codebooks[cache_key] = cb

        is_init = q_key not in state
        if is_init:
            numel = ref_tensor.numel()
            packed_len = (numel + 1) // 2 if bits == 4 else numel
            state[q_key] = torch.empty(packed_len, device=ref_tensor.device, dtype=torch.uint8)
            state[scale_key] = torch.empty(
                numel // scale_period, device=ref_tensor.device, dtype=torch.float32
            )

        return scale_period, state[q_key], state[scale_key], state[cb_key], is_init

    def _update_lie_lie(
        self,
        w: torch.Tensor,
        g: torch.Tensor,
        group: Dict[str, Any],
        state: Dict[str, Any],
        prefix: str,
        side: str,
    ) -> torch.Tensor:
        beta1, beta2 = group["betas"]
        eps = float(group["eps"])
        use_second = bool(group["use_second_momentum"])
        compress, bits, sr, refresh = self._compression_opts(group)
        step = int(state["step"].item()) if refresh > 0 else 0
        degree = int(group["degree"])
        scaling = group["scaling"]
        lr = float(group["lr"])
        rms = float(group["rms"])
        use_fp8 = bool(group.get("use_fp8", False))
        work_dtype = w.dtype

        g_in, g_out = skew_generators(w, g, side="both", scale=1.0, use_fp8=use_fp8)
        assert g_in is not None and g_out is not None

        k_mi = f"{prefix}_lie_m_in"
        k_mo = f"{prefix}_lie_m_out"

        if compress:
            max_period, _ = _compression_caps(bits)
            p_in, q_in, s_in, cb_in, init_in = self._ensure_compressed_state(
                state, k_mi, g_in, bits=bits, step=step, refresh_interval=refresh
            )
            p_out, q_out, s_out, cb_out, init_out = self._ensure_compressed_state(
                state, k_mo, g_out, bits=bits, step=step, refresh_interval=refresh
            )
            if can_use_triton(g_in, p_in, bits, max_period=max_period):
                m_in = torch.empty_like(g_in, dtype=work_dtype)
                fused_ema_quantize_triton(
                    q_in,
                    s_in,
                    cb_in,
                    g_in,
                    beta1,
                    m_in,
                    period=p_in,
                    bits=bits,
                    is_init=init_in,
                    stochastic_rounding=sr,
                    seed=self._next_seed(),
                )
            else:
                m_in = (
                    torch.zeros_like(g_in, dtype=torch.float32)
                    if init_in
                    else _load_buffer(state, k_mi, g_in.shape, w.device, compress=True, bits=bits)
                )
                m_in = m_in.mul(beta1).add_(g_in.float(), alpha=1.0 - beta1)
                _store_buffer(
                    state,
                    k_mi,
                    m_in,
                    compress=True,
                    bits=bits,
                    stochastic_rounding=sr,
                    step=step,
                    refresh_interval=refresh,
                    ref_for_period=g_in,
                    shared_codebooks=self._shared_codebooks,
                )
                m_in = _load_buffer(
                    state,
                    k_mi,
                    g_in.shape,
                    w.device,
                    compress=True,
                    bits=bits,
                    out_dtype=work_dtype,
                )

            if can_use_triton(g_out, p_out, bits, max_period=max_period):
                m_out = torch.empty_like(g_out, dtype=work_dtype)
                fused_ema_quantize_triton(
                    q_out,
                    s_out,
                    cb_out,
                    g_out,
                    beta1,
                    m_out,
                    period=p_out,
                    bits=bits,
                    is_init=init_out,
                    stochastic_rounding=sr,
                    seed=self._next_seed(),
                )
            else:
                m_out = (
                    torch.zeros_like(g_out, dtype=torch.float32)
                    if init_out
                    else _load_buffer(state, k_mo, g_out.shape, w.device, compress=True, bits=bits)
                )
                m_out = m_out.mul(beta1).add_(g_out.float(), alpha=1.0 - beta1)
                _store_buffer(
                    state,
                    k_mo,
                    m_out,
                    compress=True,
                    bits=bits,
                    stochastic_rounding=sr,
                    step=step,
                    refresh_interval=refresh,
                    ref_for_period=g_out,
                    shared_codebooks=self._shared_codebooks,
                )
                m_out = _load_buffer(
                    state,
                    k_mo,
                    g_out.shape,
                    w.device,
                    compress=True,
                    bits=bits,
                    out_dtype=work_dtype,
                )

            # Re-project to exact skew-symmetry so quantization noise cannot drift singular values.
            m_in = 0.5 * (m_in - m_in.t())
            m_out = 0.5 * (m_out - m_out.t())
        else:
            m_in = _load_buffer(state, k_mi, g_in.shape, w.device, compress=False, bits=bits)
            m_out = _load_buffer(state, k_mo, g_out.shape, w.device, compress=False, bits=bits)
            m_in.mul_(beta1).add_(g_in.float(), alpha=1.0 - beta1)
            m_out.mul_(beta1).add_(g_out.float(), alpha=1.0 - beta1)

        A_in = m_in
        A_out = m_out
        if use_second:
            v_in = _update_second_moment(
                state,
                f"{prefix}_lie_v_in",
                g_in.float().square(),
                beta2,
                compress=compress,
                bits=bits,
            )
            v_out = _update_second_moment(
                state,
                f"{prefix}_lie_v_out",
                g_out.float().square(),
                beta2,
                compress=compress,
                bits=bits,
            )
            A_in = (A_in.float() / (v_in.sqrt() + eps)).to(dtype=work_dtype)
            A_out = (A_out.float() / (v_out.sqrt() + eps)).to(dtype=work_dtype)
        else:
            A_in = A_in.to(dtype=work_dtype)
            A_out = A_out.to(dtype=work_dtype)

        A_in = -A_in
        A_out = -A_out

        if scaling == "rms":
            scaled_in, scaled_out = scale_generators_rms(A_in, A_out, w, lr, rms, side)
        else:
            scaled_in, scaled_out = A_in, A_out

        if side in ("both", "in"):
            assert scaled_in is not None
            w = w + matrix_exp_truncated(
                scaled_in, degree, left_mult=w, is_skew=True, use_fp8=use_fp8
            )
        if side in ("both", "out"):
            assert scaled_out is not None
            w = w + matrix_exp_truncated(
                scaled_out, degree, right_mult=w, is_skew=True, use_fp8=use_fp8
            )
        return w

    def _update_transported_ambient(
        self,
        w: torch.Tensor,
        g: torch.Tensor,
        group: Dict[str, Any],
        state: Dict[str, Any],
        prefix: str,
        side: str,
    ) -> torch.Tensor:
        beta1, beta2 = group["betas"]
        eps = float(group["eps"])
        use_second = bool(group["use_second_momentum"])
        compress, bits, sr, refresh = self._compression_opts(group)
        step = int(state["step"].item()) if refresh > 0 else 0
        degree = int(group["degree"])
        scaling = group["scaling"]
        lr = float(group["lr"])
        rms = float(group["rms"])
        use_fp8 = bool(group.get("use_fp8", False))
        work_dtype = w.dtype

        k_m = f"{prefix}_amb_m"
        m = _load_buffer(
            state,
            k_m,
            w.shape,
            w.device,
            compress=compress,
            bits=bits,
            out_dtype=work_dtype if compress else torch.float32,
        )
        m.mul_(beta1).add_(g.to(dtype=m.dtype), alpha=1.0 - beta1)

        tilde_g = m.to(dtype=work_dtype)
        if use_second:
            v = _update_second_moment(
                state, f"{prefix}_amb_v", m.float().square(), beta2, compress=compress, bits=bits
            )
            tilde_g = (m.float() / (v.sqrt() + eps)).to(dtype=work_dtype)

        g_in, g_out = skew_generators(w, tilde_g, side=side, scale=1.0, use_fp8=use_fp8)
        A_in = (-g_in) if g_in is not None else None
        A_out = (-g_out) if g_out is not None else None

        if side == "in" and scaling == "rms" and degree == 2:
            assert A_in is not None
            base_w = w @ A_in
            m_dim, n_dim = w.shape
            alpha = (float(lr) * float(rms) * (m_dim * n_dim) ** 0.5) / (
                base_w.float().norm(p="fro") + 1e-12
            )
            alpha_w = alpha.to(dtype=work_dtype)
            scaled_in = A_in * alpha_w
            p1_w = base_w * alpha_w
            w = w.add_(torch.addmm(p1_w, p1_w, scaled_in, alpha=0.5))
            if m.dtype == work_dtype:
                p1_m = m @ scaled_in
                m_new = m.add_(torch.addmm(p1_m, p1_m, scaled_in, alpha=0.5))
            else:
                E_in = matrix_exp_truncated_identity(scaled_in, degree)
                m_new = m @ E_in
        elif side == "out" and scaling == "rms" and degree == 2:
            assert A_out is not None
            base_w = A_out @ w
            m_dim, n_dim = w.shape
            alpha = (float(lr) * float(rms) * (m_dim * n_dim) ** 0.5) / (
                base_w.float().norm(p="fro") + 1e-12
            )
            alpha_w = alpha.to(dtype=work_dtype)
            scaled_out = A_out * alpha_w
            p1_w = base_w * alpha_w
            w = w.add_(torch.addmm(p1_w, scaled_out, p1_w, alpha=0.5))
            if m.dtype == work_dtype:
                p1_m = scaled_out @ m
                m_new = m.add_(torch.addmm(p1_m, scaled_out, p1_m, alpha=0.5))
            else:
                E_out = matrix_exp_truncated_identity(scaled_out, degree)
                m_new = E_out @ m
        else:
            if scaling == "rms":
                scaled_in, scaled_out = scale_generators_rms(A_in, A_out, w, lr, rms, side)
            else:
                scaled_in, scaled_out = A_in, A_out

            if side == "in":
                assert scaled_in is not None
                E_in = matrix_exp_truncated_identity(scaled_in, degree)
                E_in_w = E_in.to(dtype=work_dtype)
                w = w @ E_in_w
                m_new = m @ (E_in if m.dtype == torch.float32 else E_in_w)
            elif side == "out":
                assert scaled_out is not None
                E_out = matrix_exp_truncated_identity(scaled_out, degree)
                E_out_w = E_out.to(dtype=work_dtype)
                w = E_out_w @ w
                m_new = (E_out if m.dtype == torch.float32 else E_out_w) @ m
            else:
                assert scaled_in is not None and scaled_out is not None
                w = w + matrix_exp_truncated(
                    scaled_in, degree, left_mult=w, is_skew=True, use_fp8=use_fp8
                )
                w = w + matrix_exp_truncated(
                    scaled_out, degree, right_mult=w, is_skew=True, use_fp8=use_fp8
                )
                m_in_s = scaled_in.to(dtype=m.dtype)
                m_out_s = scaled_out.to(dtype=m.dtype)
                m_new = m + matrix_exp_truncated(
                    m_in_s, degree, left_mult=m, is_skew=True, use_fp8=use_fp8
                )
                m_new = m_new + matrix_exp_truncated(
                    m_out_s, degree, right_mult=m_new, is_skew=True, use_fp8=use_fp8
                )

        if compress:
            _store_buffer(
                state,
                k_m,
                m_new,
                compress=True,
                bits=bits,
                stochastic_rounding=sr,
                step=step,
                refresh_interval=refresh,
                ref_for_period=g,
                shared_codebooks=self._shared_codebooks,
                seed=self._next_seed(),
            )
        else:
            m.copy_(m_new)
        return w

    def _update_msign(
        self,
        w: torch.Tensor,
        g: torch.Tensor,
        group: Dict[str, Any],
        state: Dict[str, Any],
        prefix: str,
        side: str,
    ) -> torch.Tensor:
        beta1 = float(group["betas"][0])
        compress, bits, sr, refresh = self._compression_opts(group)
        step = int(state["step"].item()) if refresh > 0 else 0
        degree = int(group["degree"])
        lr = float(group["lr"])
        lam = float(group["msign_lambda"])
        eta = lr * lam
        ns_steps = int(group["ns_steps"])
        ns_coeffs = group["ns_coeffs"]
        ns_eps = float(group["ns_eps"])
        ns_use_bf16 = bool(group["ns_use_bf16"])
        use_fp8 = bool(group.get("use_fp8", False))
        work_dtype = w.dtype

        k_m = f"{prefix}_exp_avg_g"
        if compress:
            max_period, _ = _compression_caps(bits)
            period, indices, scales, codebook, is_init = self._ensure_compressed_state(
                state, k_m, g, bits=bits, step=step, refresh_interval=refresh
            )
            if can_use_triton(g, period, bits, max_period=max_period):
                g_ema = torch.empty_like(g, dtype=work_dtype)
                fused_ema_quantize_triton(
                    indices,
                    scales,
                    codebook,
                    g,
                    beta1,
                    g_ema,
                    period=period,
                    bits=bits,
                    is_init=is_init,
                    stochastic_rounding=sr,
                    seed=self._next_seed(),
                )
            else:
                g_ema = (
                    torch.zeros_like(g, dtype=torch.float32)
                    if is_init
                    else _load_buffer(state, k_m, w.shape, w.device, compress=True, bits=bits)
                )
                g_ema.mul_(beta1).add_(g.float(), alpha=1.0 - beta1)
                _store_buffer(
                    state,
                    k_m,
                    g_ema,
                    compress=True,
                    bits=bits,
                    stochastic_rounding=sr,
                    step=step,
                    refresh_interval=refresh,
                    ref_for_period=g,
                    shared_codebooks=self._shared_codebooks,
                    seed=self._next_seed(),
                )
                g_ema = _load_buffer(
                    state,
                    k_m,
                    w.shape,
                    w.device,
                    compress=True,
                    bits=bits,
                    out_dtype=work_dtype,
                )
        else:
            g_ema = _load_buffer(state, k_m, w.shape, w.device, compress=False, bits=bits)
            g_ema.mul_(beta1).add_(g.float(), alpha=1.0 - beta1)
            g_ema = g_ema.to(dtype=work_dtype)

        if side in ("both", "in"):
            skew_in, _ = skew_generators(w, g_ema, side="in", scale=0.5, use_fp8=use_fp8)
            assert skew_in is not None
            u_in = newton_schulz(
                skew_in,
                steps=ns_steps,
                coeffs=ns_coeffs,
                eps=ns_eps,
                use_bf16=ns_use_bf16,
                is_skew=True,
                use_fp8=use_fp8,
            )
            u_in.mul_(-eta)
            w = w.add_(
                matrix_exp_truncated(u_in, degree, left_mult=w, is_skew=True, use_fp8=use_fp8)
            )

        if side in ("both", "out"):
            _, skew_out = skew_generators(w, g_ema, side="out", scale=0.5, use_fp8=use_fp8)
            assert skew_out is not None
            u_out = newton_schulz(
                skew_out,
                steps=ns_steps,
                coeffs=ns_coeffs,
                eps=ns_eps,
                use_bf16=ns_use_bf16,
                is_skew=True,
                use_fp8=use_fp8,
            )
            u_out.mul_(-eta)
            w = w.add_(
                matrix_exp_truncated(u_out, degree, right_mult=w, is_skew=True, use_fp8=use_fp8)
            )

        return w

    def _update_block(
        self,
        w: torch.Tensor,
        g: torch.Tensor,
        group: Dict[str, Any],
        state: Dict[str, Any],
        prefix: str,
        side: str,
    ) -> torch.Tensor:
        if side == "min":
            side = "in" if w.shape[1] <= w.shape[0] else "out"

        wd = float(group["weight_decay"])
        if wd != 0.0:
            w = w * (1.0 - float(group["lr"]) * wd)

        mode = group["momentum"]
        if mode == "lie_lie":
            return self._update_lie_lie(w, g, group, state, prefix, side)
        if mode == "transported_ambient_ambient":
            return self._update_transported_ambient(w, g, group, state, prefix, side)
        if mode == "msign":
            return self._update_msign(w, g, group, state, prefix, side)
        raise ValueError(f"Unsupported momentum mode: {mode!r}")

    def _step_pion_param(
        self,
        p: torch.Tensor,
        grad: torch.Tensor,
        group: Dict[str, Any],
    ) -> None:
        state = self.state[p]
        if "step" not in state:
            state["step"] = torch.zeros((), dtype=torch.int64, device=p.device)
            state["alt_in"] = False
        state["step"].add_(1)
        state["alt_in"] = not bool(state.get("alt_in", False))

        configured_side = group["update_side"]
        if configured_side == "alternate":
            side = "in" if state["alt_in"] else "out"
        else:
            side = configured_side

        work_dtype = (
            torch.bfloat16
            if (p.dtype == torch.bfloat16 and p.is_cuda and group.get("ns_use_bf16", True))
            else torch.float32
        )
        w_work = p.data if p.dtype == work_dtype else p.data.to(dtype=work_dtype)
        g_work = grad if grad.dtype == work_dtype else grad.to(dtype=work_dtype)

        hd = group.get("head_dim")
        if hd is None:
            hd = getattr(p, "_pion_head_dim", None)
        hd_int = int(hd) if hd is not None and int(hd) > 0 else 0
        use_per_head = (
            hd_int > 0
            and bool(getattr(p, "_pion_per_head", False))
            and (w_work.shape[0] % hd_int == 0)
        )

        if use_per_head:
            num_blocks = w_work.shape[0] // hd_int
            in_dim = w_work.shape[1]
            w_view = w_work.view(num_blocks, hd_int, in_dim)
            g_view = g_work.view(num_blocks, hd_int, in_dim)
            updated_blocks: List[torch.Tensor] = []
            for b in range(num_blocks):
                wb = self._update_block(
                    w_view[b].contiguous(),
                    g_view[b].contiguous(),
                    group,
                    state,
                    f"h{b}",
                    side,
                )
                updated_blocks.append(wb)
            w_new = torch.cat(updated_blocks, dim=0)
        else:
            w_new = self._update_block(w_work, g_work, group, state, "main", side)

        if w_new.data_ptr() != p.data.data_ptr():
            p.data.copy_(w_new if w_new.dtype == p.data.dtype else w_new.to(dtype=p.data.dtype))

    def _step_adamw_param(
        self,
        p: torch.Tensor,
        grad: torch.Tensor,
        group: Dict[str, Any],
    ) -> None:
        state = self.state[p]
        if "step" not in state:
            state["step"] = torch.zeros((), dtype=torch.int64, device=p.device)
            state["exp_avg"] = torch.zeros_like(p.data, dtype=torch.float32)
            state["exp_avg_sq"] = torch.zeros_like(p.data, dtype=torch.float32)
        state["step"].add_(1)

        beta1, beta2 = group["betas"]
        adamw_step(
            p,
            grad,
            state["exp_avg"],
            state["exp_avg_sq"],
            state["step"],
            float(group["lr"]),
            float(beta1),
            float(beta2),
            float(group["eps"]),
            float(group["weight_decay"]),
        )

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], Any]] = None) -> Any:
        """Perform a single optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            use_pion = bool(group.get("use_pion", True))
            for p in group["params"]:
                if p.grad is None:
                    continue
                if use_pion and p.ndim == 2:
                    self._step_pion_param(p, p.grad.data, group)
                else:
                    self._step_adamw_param(p, p.grad.data, group)

        return loss


class PionOrthoExp(Pion):
    """Convenience wrapper defaulting to alternating Newton-Schulz ``msign`` Pion.

    Matches ``megatron-lm/.../pion_msign.py`` without requiring ``emerging_optimizers``:
    maintains only a single first-moment gradient EMA per 2D matrix (no second moment)
    and pairs naturally with ``compress_state=True, compress_bits=4``.
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-4,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        *,
        msign_lambda: float = 1.0,
        ns_steps: int = 5,
        ns_mode: str = "quintic",
        ns_coeffs: Optional[NSCoeffs] = None,
        ns_eps: float = 1e-7,
        ns_use_bf16: bool = True,
        use_fp8: bool = False,
        degree: int = 2,
        head_dim: Optional[int] = None,
        compress_state: bool = False,
        compress_bits: int = 8,
        stochastic_rounding: Optional[bool] = None,
        codebook_refresh_interval: int = 0,
        adamw_lr: Optional[float] = None,
        adamw_weight_decay: Optional[float] = None,
    ) -> None:
        super().__init__(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            momentum="msign",
            use_second_momentum=False,
            update_side="alternate",
            scaling="none",
            degree=degree,
            msign_lambda=msign_lambda,
            ns_steps=ns_steps,
            ns_mode=ns_mode,
            ns_coeffs=ns_coeffs,
            ns_eps=ns_eps,
            ns_use_bf16=ns_use_bf16,
            use_fp8=use_fp8,
            head_dim=head_dim,
            compress_state=compress_state,
            compress_bits=compress_bits,
            stochastic_rounding=stochastic_rounding,
            codebook_refresh_interval=codebook_refresh_interval,
            adamw_lr=adamw_lr,
            adamw_weight_decay=adamw_weight_decay,
        )
