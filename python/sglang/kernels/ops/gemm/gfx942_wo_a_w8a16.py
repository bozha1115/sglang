"""gfx942 decode wo_a for attention TP1 (attn-DP): the BF16 activation times the FP8 wo_a.

The checkpoint's wo_a is FP8 with 32x32 UE8M0 blocks, dequantized to BF16 at load. Re-quantizing
that BF16 weight with per-32x32 power-of-two scales is lossless, and a power-of-two scale times an
FP8 value is exact in BF16, so the kernel forms exactly the products the BF16 einsum does while
reading half the weight bytes. The output is quantized in the epilogue to the UE8M0 group-32 FP8
that wo_b consumes, bitwise equal to sglang_per_token_group_quant_fp8(y, 32, scale_ue8m0=True).
Split-K partials are summed in split order by a second kernel, so results are run-to-run identical.
"""

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype, fp8_max

# Largest per-rank row count the kernel serves. MI325X: it beats the BF16 einsum up to 32 rows and
# ties at 48-64; past 64 even the einsum alone wins, so the BF16 weight is only freed when no batch
# can exceed MAX_TOKENS rows (dequant + einsum costs another ~20-30 us per layer).
MAX_TOKENS = 64
MAX_TOKENS_WITH_BF16 = 32

_GROUP = 32


def requant_wo_a_block32(weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """[N, K] BF16 -> (FP8 [N, K], fp32 power-of-two scales [N / 32, K / 32])."""
    n, k = weight.shape
    w = weight.float().view(n // _GROUP, _GROUP, k // _GROUP, _GROUP)
    amax = w.abs().amax(dim=(1, 3)).clamp(min=1e-30)
    scale = torch.exp2(torch.ceil(torch.log2(amax / torch.finfo(fp8_dtype).max)))
    q = (w / scale[:, None, :, None]).to(fp8_dtype)
    return q.view(n, k).contiguous(), scale.contiguous()


@triton.jit
def _dequant_kernel(Q, S, W, K: tl.constexpr, BLOCK_K: tl.constexpr):
    # one program: 32 rows x BLOCK_K columns
    rows = tl.program_id(0) * 32 + tl.arange(0, 32)
    cols = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    offs = rows[:, None].to(tl.int64) * K + cols[None, :]
    s = tl.load(S + tl.program_id(0) * (K // 32) + cols // 32)
    w = tl.load(Q + offs).to(tl.float32) * s[None, :]
    tl.store(W + offs, w.to(tl.bfloat16))


def dequant_wo_a_block32(weight_q: torch.Tensor, weight_scale: torch.Tensor) -> torch.Tensor:
    """Inverse of requant_wo_a_block32: the exact BF16 wo_a, for the paths this module does not serve."""
    n, k = weight_q.shape
    out = torch.empty((n, k), dtype=torch.bfloat16, device=weight_q.device)
    block_k = 512
    assert k % block_k == 0
    _dequant_kernel[(n // _GROUP, k // block_k)](
        weight_q, weight_scale, out, K=k, BLOCK_K=block_k, num_warps=4
    )
    return out


@triton.jit
def _quant_epilogue(acc, offs_m, offs_n, m_mask, n0, Y, Q, QS, N: tl.constexpr,
                    BN: tl.constexpr, BM: tl.constexpr, WRITE_Y: tl.constexpr,
                    eps, fp8_min, fp8_max):
    # acc is [BN, BM] (output columns x tokens)
    y = acc.to(tl.bfloat16)
    if WRITE_Y:
        tl.store(Y + offs_m[None, :] * N + offs_n[:, None], y, mask=m_mask[None, :])
    yf = tl.reshape(y.to(tl.float32), (BN // 32, 32, BM))
    amax = tl.maximum(tl.max(tl.abs(yf), axis=1), eps)
    sc = tl.exp2(tl.ceil(tl.log2(amax / fp8_max)))
    q = tl.reshape(tl.clamp(yf / sc[:, None, :], fp8_min, fp8_max), (BN, BM))
    tl.store(Q + offs_m[None, :] * N + offs_n[:, None], q.to(Q.dtype.element_ty), mask=m_mask[None, :])
    offs_g = n0 // 32 + tl.arange(0, BN // 32)
    tl.store(QS + offs_m[None, :] * (N // 32) + offs_g[:, None], sc, mask=m_mask[None, :])


@triton.jit
def _wo_a_w8a16_kernel(
    X, W, S, P, Y, Q, QS,
    T, sxt, sxg,
    D: tl.constexpr, R: tl.constexpr, N: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT_K: tl.constexpr,
    WRITE_Y: tl.constexpr, eps, fp8_min, fp8_max,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    n0 = pid_n * BN
    g = n0 // R
    KS: tl.constexpr = D // SPLIT_K
    k0 = pid_k * KS
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = n0 + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    m_mask = offs_m < T
    # the weight is the K-contiguous A operand; the small token tile is the transposed B
    xt_ptrs = X + offs_m[None, :].to(tl.int64) * sxt + g * sxg + k0 + offs_k[:, None]
    w_ptrs = W + offs_n[:, None].to(tl.int64) * D + k0 + offs_k[None, :]
    s_ptrs = (
        S
        + (n0 // 32 + tl.arange(0, BN // 32))[:, None] * (D // 32)
        + k0 // 32
        + tl.arange(0, BK // 32)[None, :]
    )
    acc = tl.zeros((BN, BM), dtype=tl.float32)
    for _ in range(0, KS, BK):
        xt = tl.load(xt_ptrs, mask=m_mask[None, :], other=0.0)
        s = tl.load(s_ptrs)
        w4 = tl.reshape(tl.load(w_ptrs).to(tl.float32), (BN // 32, 32, BK // 32, 32))
        w = tl.reshape(w4 * s[:, None, :, None], (BN, BK)).to(tl.bfloat16)
        acc += tl.dot(w, xt)
        xt_ptrs += BK
        w_ptrs += BK
        s_ptrs += BK // 32
    if SPLIT_K == 1:
        _quant_epilogue(acc, offs_m, offs_n, m_mask, n0, Y, Q, QS, N, BN, BM, WRITE_Y,
                        eps, fp8_min, fp8_max)
    else:
        p_ptrs = P + (pid_k * T + offs_m[None, :]).to(tl.int64) * N + offs_n[:, None]
        tl.store(p_ptrs, acc, mask=m_mask[None, :])


@triton.jit
def _wo_a_reduce_kernel(P, Y, Q, QS, T, N: tl.constexpr, SPLIT_K: tl.constexpr,
                        GPP: tl.constexpr, WRITE_Y: tl.constexpr, eps, fp8_min, fp8_max):
    # GPP consecutive 32-column groups of one token; partials summed in split order
    row = tl.program_id(1)
    gi = tl.program_id(0) * GPP + tl.arange(0, GPP)
    offs = gi[:, None] * 32 + tl.arange(0, 32)[None, :]
    acc = tl.zeros((GPP, 32), dtype=tl.float32)
    for s in range(SPLIT_K):
        acc += tl.load(P + (s * T + row).to(tl.int64) * N + offs)
    y = acc.to(tl.bfloat16)
    if WRITE_Y:
        tl.store(Y + row * N + offs, y)
    yf = y.to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(yf), axis=1), eps)
    sc = tl.exp2(tl.ceil(tl.log2(amax / fp8_max)))
    q = tl.clamp(yf / sc[:, None], fp8_min, fp8_max).to(Q.dtype.element_ty)
    tl.store(Q + row * N + offs, q)
    tl.store(QS + row * (N // 32) + gi, sc)


# Measured on MI325X, cold L2/MALL, G=8 R=1024 D=4096; keyed by the largest T each entry serves.
_CONFIGS = (
    (2, dict(BN=64, SPLIT_K=8, BK=128, num_warps=4, num_stages=1)),
    (8, dict(BN=64, SPLIT_K=16, BK=128, num_warps=4, num_stages=1)),
    (16, dict(BN=64, SPLIT_K=8, BK=128, num_warps=4, num_stages=1)),
    (32, dict(BN=64, SPLIT_K=8, BK=128, num_warps=2, num_stages=1)),
    (48, dict(BN=64, SPLIT_K=8, BK=128, num_warps=4, num_stages=1)),
    (64, dict(BN=64, SPLIT_K=4, BK=128, num_warps=4, num_stages=1)),
)


def _config(num_tokens: int) -> dict:
    for max_t, cfg in _CONFIGS:
        if num_tokens <= max_t:
            return cfg
    return _CONFIGS[-1][1]


def wo_a_w8a16_group_quant(
    x: torch.Tensor,
    weight_q: torch.Tensor,
    weight_scale: torch.Tensor,
    y_out: Optional[torch.Tensor] = None,
    config: Optional[dict] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """x [T, G, D] BF16 (unit inner stride) @ wo_a -> (FP8 [T, G * R], fp32 scale [T, G * R / 32]).

    weight_q / weight_scale come from requant_wo_a_block32 on the [G * R, D] wo_a weight.
    y_out, if given, also receives the BF16 [T, G * R] product; config overrides the tuned one
    (both for tests and tuning).
    """
    num_tokens, groups, dim = x.shape
    n = weight_q.shape[0]
    assert x.stride(2) == 1 and weight_q.shape[1] == dim and n % groups == 0
    cfg = config if config is not None else _config(num_tokens)
    bm = cfg.get("BM") or max(16, triton.next_power_of_2(num_tokens))
    split_k, bn = cfg["SPLIT_K"], cfg["BN"]
    assert (n // groups) % bn == 0 and dim % (split_k * cfg["BK"]) == 0
    q = torch.empty((num_tokens, n), dtype=fp8_dtype, device=x.device)
    qs = torch.empty((num_tokens, n // _GROUP), dtype=torch.float32, device=x.device)
    if num_tokens == 0:
        return q, qs
    partial = (
        torch.empty((split_k, num_tokens, n), dtype=torch.float32, device=x.device)
        if split_k > 1
        else None
    )
    consts = dict(eps=1e-10, fp8_min=-fp8_max, fp8_max=fp8_max, WRITE_Y=y_out is not None)
    _wo_a_w8a16_kernel[(n // bn, split_k, triton.cdiv(num_tokens, bm))](
        x, weight_q, weight_scale, partial, y_out, q, qs,
        num_tokens, x.stride(0), x.stride(1),
        D=dim, R=n // groups, N=n, BM=bm, BN=bn, BK=cfg["BK"], SPLIT_K=split_k,
        num_warps=cfg["num_warps"], num_stages=cfg["num_stages"], **consts,
    )
    if split_k > 1:
        gpp = 8
        _wo_a_reduce_kernel[(n // _GROUP // gpp, num_tokens)](
            partial, y_out, q, qs, num_tokens, N=n, SPLIT_K=split_k, GPP=gpp,
            num_warps=2, num_stages=1, **consts,
        )
    return q, qs
