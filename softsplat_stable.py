#!/usr/bin/env python

import typing
import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False


##########################################################


_TAU = 1e-12
_EPS = 1e-7
_MAX_EXP_ARG = 80.0

softsplat_tenGrid = {}
_stable_tenCoord = {}


##########################################################


def softsplat(
    tenIn: torch.Tensor,
    tenFlow: torch.Tensor,
    tenMetric: typing.Optional[torch.Tensor],
    strMode: str,
) -> torch.Tensor:
    lstMode = strMode.split('-')
    strBase = lstMode[0]
    strEps = lstMode[1] if len(lstMode) > 1 else None

    assert strBase in ['sum', 'avg', 'linear', 'soft']
    assert len(lstMode) <= 2
    if strEps is not None:
        assert strEps in ['addeps', 'zeroeps', 'clipeps']

    if strBase == 'sum':
        assert tenMetric is None and strEps is None
    elif strBase == 'avg':
        assert tenMetric is None
    elif strBase in ['linear', 'soft']:
        assert tenMetric is not None
        assert tenMetric.shape[0] == tenIn.shape[0]
        assert tenMetric.shape[1] == 1
        assert tenMetric.shape[2:] == tenIn.shape[2:]

    assert tenFlow.shape[0] == tenIn.shape[0]
    assert tenFlow.shape[1] == 2
    assert tenFlow.shape[2:] == tenIn.shape[2:]

    if strBase == 'soft':
        # Default 'soft' uses exact hole masking ('zeroeps') so the stabilized
        # softmax remains strictly shift-invariant with zero eps attenuation.
        strSoftEps = 'zeroeps' if strEps is None else strEps
        return _stable_softsplat(tenIn, tenFlow, tenMetric, strSoftEps)

    # Non-softmax modes ('sum', 'avg', 'linear') reuse native bilinear summation splatting.
    if strBase == 'avg':
        tenIn = torch.cat([tenIn, tenIn.new_ones([tenIn.shape[0], 1, tenIn.shape[2], tenIn.shape[3]])], 1)

    elif strBase == 'linear':
        objDtype = (
            torch.float32
            if tenIn.dtype in (torch.float16, torch.bfloat16) or tenMetric.dtype in (torch.float16, torch.bfloat16)
            else torch.promote_types(tenIn.dtype, tenMetric.dtype)
        )
        tenIn = tenIn.to(objDtype)
        tenMetric = tenMetric.to(objDtype)
        tenIn = torch.cat([tenIn * tenMetric, tenMetric], 1)

    tenOut = _summation_splat_func.apply(tenIn, tenFlow)

    if strBase in ['avg', 'linear']:
        tenNormalize = tenOut[:, -1:, :, :]

        if strEps is None or strEps == 'addeps':
            tenNormalize = tenNormalize + _EPS
        elif strEps == 'zeroeps':
            tenNormalize = torch.where(tenNormalize == 0.0, 1.0, tenNormalize)
        elif strEps == 'clipeps':
            tenNormalize = tenNormalize.clip(_EPS, None)

        tenOut = tenOut[:, :-1, :, :] / tenNormalize

    return tenOut


##########################################################


class _summation_splat_func(torch.autograd.Function):
    @staticmethod
    @torch.amp.custom_fwd(device_type='cuda', cast_inputs=torch.float32)
    def forward(ctx, tenIn, tenFlow):
        assert tenFlow.shape[1] == 2

        objDtype = torch.promote_types(tenIn.dtype, tenFlow.dtype)
        if objDtype in (torch.float16, torch.bfloat16):
            objDtype = torch.float32

        tenIn = tenIn.to(objDtype)
        tenFlow = tenFlow.to(objDtype)

        objKey = (tenFlow.shape[2], tenFlow.shape[3], tenFlow.device, tenFlow.dtype)

        if objKey not in softsplat_tenGrid:
            tenHor = torch.linspace(
                start=-1.0 + (1.0 / tenFlow.shape[3]),
                end=1.0 - (1.0 / tenFlow.shape[3]),
                steps=tenFlow.shape[3],
                dtype=tenFlow.dtype,
                device=tenFlow.device,
            ).view(1, 1, -1, 1).repeat(1, tenFlow.shape[2], 1, 1)
            tenVer = torch.linspace(
                start=-1.0 + (1.0 / tenFlow.shape[2]),
                end=1.0 - (1.0 / tenFlow.shape[2]),
                steps=tenFlow.shape[2],
                dtype=tenFlow.dtype,
                device=tenFlow.device,
            ).view(1, -1, 1, 1).repeat(1, 1, tenFlow.shape[3], 1)
            tenBase = torch.cat([tenHor, tenVer], -1)
            tenScale = torch.tensor(
                data=[2.0 / tenFlow.shape[3], 2.0 / tenFlow.shape[2]],
                device=tenFlow.device,
                dtype=tenFlow.dtype,
            ).view(1, 1, 1, 2)

            softsplat_tenGrid[objKey] = (tenBase, tenScale)

        tenBase, tenScale = softsplat_tenGrid[objKey]

        tenGrid = torch.addcmul(tenBase, tenFlow.permute(0, 2, 3, 1), tenScale).nan_to_num_(
            nan=-10.0, posinf=-10.0, neginf=-10.0
        )

        tenOut = torch.ops.aten.grid_sampler_2d_backward(tenIn, tenIn, tenGrid, 0, 0, False, [True, False])[0]

        ctx.save_for_backward(tenIn, tenGrid, tenScale)

        return tenOut

    @staticmethod
    @torch.autograd.function.once_differentiable
    @torch.amp.custom_bwd(device_type='cuda')
    def backward(ctx, tenOutgrad):
        tenIn, tenGrid, tenScale = ctx.saved_tensors

        tenOutgrad = tenOutgrad.to(tenIn.dtype).contiguous()

        tenIngrad = None
        tenFlowgrad = None

        if ctx.needs_input_grad[0]:
            tenIngrad = torch.nn.functional.grid_sample(
                input=tenOutgrad,
                grid=tenGrid,
                mode='bilinear',
                padding_mode='zeros',
                align_corners=False,
            )

        if ctx.needs_input_grad[1]:
            tenFlowgrad = (
                torch.ops.aten.grid_sampler_2d_backward(tenIn, tenOutgrad, tenGrid, 0, 0, False, [False, True])[1]
                * tenScale
            ).permute(0, 3, 1, 2).contiguous()

        return tenIngrad, tenFlowgrad


##########################################################


def _normalize_and_inv_den(
    tenN: torch.Tensor,
    tenD: torch.Tensor,
    strEps: str,
) -> typing.Tuple[torch.Tensor, torch.Tensor, typing.Optional[torch.Tensor]]:
    tenValid = tenD > 0.0
    tenZero = torch.tensor(0.0, device=tenD.device, dtype=tenD.dtype)
    tenOne = torch.tensor(1.0, device=tenD.device, dtype=tenD.dtype)

    if strEps == 'zeroeps':
        tenSafeD = torch.where(tenValid, tenD, tenOne)
        tenInvD = torch.where(tenValid, tenOne / tenSafeD, tenZero)
        tenUseDelta = None

    elif strEps == 'addeps':
        tenEffD = tenD + _EPS
        tenInvD = torch.where(tenValid, tenOne / tenEffD, tenZero)
        tenUseDelta = None

    elif strEps == 'clipeps':
        tenEffD = tenD.clamp(min=_EPS)
        tenInvD = torch.where(tenValid, tenOne / tenEffD, tenZero)
        tenUseDelta = tenD >= _EPS

    else:
        raise ValueError(f'Unsupported eps mode: {strEps}')

    tenOut = tenN * tenInvD
    return tenOut, tenInvD, tenUseDelta


##########################################################


if _HAS_TRITON:
    @triton.jit
    def _softsplat_max_kernel(
        flow_ptr,
        metric_ptr,
        max_ptr,
        N,
        H,
        W,
        TAU: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        pid = tl.program_id(0)
        p_idx = pid * BLOCK_P + tl.arange(0, BLOCK_P)
        HW = H * W
        total = N * HW
        p_mask = p_idx < total

        p_idx64 = p_idx.to(tl.int64)
        hw64 = tl.cast(HW, tl.int64)
        w64 = tl.cast(W, tl.int64)
        n = p_idx64 // hw64
        hw = p_idx64 - n * hw64
        y = (hw // w64).to(tl.int32)
        x = (hw - y.to(tl.int64) * w64).to(tl.int32)

        flow_base = n * (2 * hw64) + hw
        u = tl.load(flow_ptr + flow_base, mask=p_mask, other=0.0)
        v = tl.load(flow_ptr + flow_base + hw64, mask=p_mask, other=0.0)
        z = tl.load(metric_ptr + p_idx64, mask=p_mask, other=0.0)

        fx_raw = x.to(tl.float32) + u
        fy_raw = y.to(tl.float32) + v

        valid_src = (
            p_mask
            & (fx_raw == fx_raw)
            & (tl.abs(fx_raw) < float('inf'))
            & (fy_raw == fy_raw)
            & (tl.abs(fy_raw) < float('inf'))
            & (z == z)
            & (tl.abs(z) < float('inf'))
        )

        fx = tl.where(valid_src, fx_raw, -10.0)
        fy = tl.where(valid_src, fy_raw, -10.0)
        z_safe = tl.where(valid_src, z, 0.0)

        x0 = tl.floor(fx).to(tl.int32)
        y0 = tl.floor(fy).to(tl.int32)
        x1 = x0 + 1
        y1 = y0 + 1

        dx1 = x1.to(tl.float32) - fx
        dx0 = fx - x0.to(tl.float32)
        dy1 = y1.to(tl.float32) - fy
        dy0 = fy - y0.to(tl.float32)

        w00 = dx1 * dy1
        w10 = dx0 * dy1
        w01 = dx1 * dy0
        w11 = dx0 * dy0

        m00 = valid_src & (x0 >= 0) & (x0 < W) & (y0 >= 0) & (y0 < H) & (w00 > 0.0)
        m10 = valid_src & (x1 >= 0) & (x1 < W) & (y0 >= 0) & (y0 < H) & (w10 > 0.0)
        m01 = valid_src & (x0 >= 0) & (x0 < W) & (y1 >= 0) & (y1 < H) & (w01 > 0.0)
        m11 = valid_src & (x1 >= 0) & (x1 < W) & (y1 >= 0) & (y1 < H) & (w11 > 0.0)

        n_off = n * hw64
        idx00 = n_off + y0.to(tl.int64) * w64 + x0.to(tl.int64)
        idx10 = n_off + y0.to(tl.int64) * w64 + x1.to(tl.int64)
        idx01 = n_off + y1.to(tl.int64) * w64 + x0.to(tl.int64)
        idx11 = n_off + y1.to(tl.int64) * w64 + x1.to(tl.int64)

        v00 = z_safe + tl.log(tl.maximum(w00, TAU))
        v10 = z_safe + tl.log(tl.maximum(w10, TAU))
        v01 = z_safe + tl.log(tl.maximum(w01, TAU))
        v11 = z_safe + tl.log(tl.maximum(w11, TAU))

        tl.atomic_max(max_ptr + idx00, v00, mask=m00)
        tl.atomic_max(max_ptr + idx10, v10, mask=m10)
        tl.atomic_max(max_ptr + idx01, v01, mask=m01)
        tl.atomic_max(max_ptr + idx11, v11, mask=m11)

    @triton.jit
    def _softsplat_fwd_kernel(
        in_ptr,
        flow_ptr,
        metric_ptr,
        max_ptr,
        num_ptr,
        den_ptr,
        N,
        C,
        H,
        W,
        MAX_EXP_ARG: tl.constexpr,
        BLOCK_P: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_p = tl.program_id(0)
        pid_c = tl.program_id(1)

        p_idx = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        HW = H * W
        total = N * HW
        p_mask = p_idx < total

        p_idx64 = p_idx.to(tl.int64)
        hw64 = tl.cast(HW, tl.int64)
        c64 = tl.cast(C, tl.int64)
        w64 = tl.cast(W, tl.int64)
        n = p_idx64 // hw64
        hw = p_idx64 - n * hw64
        y = (hw // w64).to(tl.int32)
        x = (hw - y.to(tl.int64) * w64).to(tl.int32)

        flow_base = n * (2 * hw64) + hw
        u = tl.load(flow_ptr + flow_base, mask=p_mask, other=0.0)
        v = tl.load(flow_ptr + flow_base + hw64, mask=p_mask, other=0.0)
        z = tl.load(metric_ptr + p_idx64, mask=p_mask, other=0.0)

        fx_raw = x.to(tl.float32) + u
        fy_raw = y.to(tl.float32) + v

        valid_src = (
            p_mask
            & (fx_raw == fx_raw)
            & (tl.abs(fx_raw) < float('inf'))
            & (fy_raw == fy_raw)
            & (tl.abs(fy_raw) < float('inf'))
            & (z == z)
            & (tl.abs(z) < float('inf'))
        )

        fx = tl.where(valid_src, fx_raw, -10.0)
        fy = tl.where(valid_src, fy_raw, -10.0)
        z_safe = tl.where(valid_src, z, 0.0)

        x0 = tl.floor(fx).to(tl.int32)
        y0 = tl.floor(fy).to(tl.int32)
        x1 = x0 + 1
        y1 = y0 + 1

        dx1 = x1.to(tl.float32) - fx
        dx0 = fx - x0.to(tl.float32)
        dy1 = y1.to(tl.float32) - fy
        dy0 = fy - y0.to(tl.float32)

        w00 = dx1 * dy1
        w10 = dx0 * dy1
        w01 = dx1 * dy0
        w11 = dx0 * dy0

        m00 = valid_src & (x0 >= 0) & (x0 < W) & (y0 >= 0) & (y0 < H) & (w00 > 0.0)
        m10 = valid_src & (x1 >= 0) & (x1 < W) & (y0 >= 0) & (y0 < H) & (w10 > 0.0)
        m01 = valid_src & (x0 >= 0) & (x0 < W) & (y1 >= 0) & (y1 < H) & (w01 > 0.0)
        m11 = valid_src & (x1 >= 0) & (x1 < W) & (y1 >= 0) & (y1 < H) & (w11 > 0.0)

        n_off = n * hw64
        dst_hw00 = y0.to(tl.int64) * w64 + x0.to(tl.int64)
        dst_hw10 = y0.to(tl.int64) * w64 + x1.to(tl.int64)
        dst_hw01 = y1.to(tl.int64) * w64 + x0.to(tl.int64)
        dst_hw11 = y1.to(tl.int64) * w64 + x1.to(tl.int64)

        idx00 = n_off + dst_hw00
        idx10 = n_off + dst_hw10
        idx01 = n_off + dst_hw01
        idx11 = n_off + dst_hw11

        M00 = tl.load(max_ptr + idx00, mask=m00, other=-float('inf'))
        M10 = tl.load(max_ptr + idx10, mask=m10, other=-float('inf'))
        M01 = tl.load(max_ptr + idx01, mask=m01, other=-float('inf'))
        M11 = tl.load(max_ptr + idx11, mask=m11, other=-float('inf'))

        m00 = m00 & (M00 == M00) & (tl.abs(M00) < float('inf'))
        m10 = m10 & (M10 == M10) & (tl.abs(M10) < float('inf'))
        m01 = m01 & (M01 == M01) & (tl.abs(M01) < float('inf'))
        m11 = m11 & (M11 == M11) & (tl.abs(M11) < float('inf'))

        ew00 = tl.where(m00, w00 * tl.exp(tl.minimum(tl.where(m00, z_safe - M00, 0.0), MAX_EXP_ARG)), 0.0)
        ew10 = tl.where(m10, w10 * tl.exp(tl.minimum(tl.where(m10, z_safe - M10, 0.0), MAX_EXP_ARG)), 0.0)
        ew01 = tl.where(m01, w01 * tl.exp(tl.minimum(tl.where(m01, z_safe - M01, 0.0), MAX_EXP_ARG)), 0.0)
        ew11 = tl.where(m11, w11 * tl.exp(tl.minimum(tl.where(m11, z_safe - M11, 0.0), MAX_EXP_ARG)), 0.0)

        if pid_c == 0:
            tl.atomic_add(den_ptr + idx00, ew00, mask=m00)
            tl.atomic_add(den_ptr + idx10, ew10, mask=m10)
            tl.atomic_add(den_ptr + idx01, ew01, mask=m01)
            tl.atomic_add(den_ptr + idx11, ew11, mask=m11)

        c_start = pid_c * BLOCK_C
        c_end = tl.minimum(c_start + BLOCK_C, C)
        n_chw = n * c64 * hw64
        src_base = n_chw + hw
        dst_base00 = n_chw + dst_hw00
        dst_base10 = n_chw + dst_hw10
        dst_base01 = n_chw + dst_hw01
        dst_base11 = n_chw + dst_hw11

        for c in range(c_start, c_end):
            c_off = tl.cast(c, tl.int64) * hw64
            val = tl.load(in_ptr + src_base + c_off, mask=valid_src, other=0.0)
            tl.atomic_add(num_ptr + dst_base00 + c_off, val * ew00, mask=m00)
            tl.atomic_add(num_ptr + dst_base10 + c_off, val * ew10, mask=m10)
            tl.atomic_add(num_ptr + dst_base01 + c_off, val * ew01, mask=m01)
            tl.atomic_add(num_ptr + dst_base11 + c_off, val * ew11, mask=m11)

    @triton.jit
    def _softsplat_bwd_kernel(
        in_ptr,
        flow_ptr,
        metric_ptr,
        outgrad_ptr,
        max_ptr,
        invden_ptr,
        delta_ptr,
        ingrad_ptr,
        flowgrad_ptr,
        metricgrad_ptr,
        N,
        C,
        H,
        W,
        MAX_EXP_ARG: tl.constexpr,
        NEEDS_IN_GRAD: tl.constexpr,
        NEEDS_FLOW_GRAD: tl.constexpr,
        NEEDS_METRIC_GRAD: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        pid = tl.program_id(0)
        p_idx = pid * BLOCK_P + tl.arange(0, BLOCK_P)
        HW = H * W
        total = N * HW
        p_mask = p_idx < total

        p_idx64 = p_idx.to(tl.int64)
        hw64 = tl.cast(HW, tl.int64)
        c64 = tl.cast(C, tl.int64)
        w64 = tl.cast(W, tl.int64)
        n = p_idx64 // hw64
        hw = p_idx64 - n * hw64
        y = (hw // w64).to(tl.int32)
        x = (hw - y.to(tl.int64) * w64).to(tl.int32)

        flow_base = n * (2 * hw64) + hw
        u = tl.load(flow_ptr + flow_base, mask=p_mask, other=0.0)
        v = tl.load(flow_ptr + flow_base + hw64, mask=p_mask, other=0.0)
        z = tl.load(metric_ptr + p_idx64, mask=p_mask, other=0.0)

        fx_raw = x.to(tl.float32) + u
        fy_raw = y.to(tl.float32) + v

        valid_src = (
            p_mask
            & (fx_raw == fx_raw)
            & (tl.abs(fx_raw) < float('inf'))
            & (fy_raw == fy_raw)
            & (tl.abs(fy_raw) < float('inf'))
            & (z == z)
            & (tl.abs(z) < float('inf'))
        )

        fx = tl.where(valid_src, fx_raw, -10.0)
        fy = tl.where(valid_src, fy_raw, -10.0)
        z_safe = tl.where(valid_src, z, 0.0)

        x0 = tl.floor(fx).to(tl.int32)
        y0 = tl.floor(fy).to(tl.int32)
        x1 = x0 + 1
        y1 = y0 + 1

        dx1 = x1.to(tl.float32) - fx
        dx0 = fx - x0.to(tl.float32)
        dy1 = y1.to(tl.float32) - fy
        dy0 = fy - y0.to(tl.float32)

        w00 = dx1 * dy1
        w10 = dx0 * dy1
        w01 = dx1 * dy0
        w11 = dx0 * dy0

        # Skip b(u) == 0 corners in backward too (valid Clarke subgradient 0 at
        # boundary of max(0, 1 - |u|)) to prevent exp(Z[q] - M[p]) cliff overflow.
        m00 = valid_src & (x0 >= 0) & (x0 < W) & (y0 >= 0) & (y0 < H) & (w00 > 0.0)
        m10 = valid_src & (x1 >= 0) & (x1 < W) & (y0 >= 0) & (y0 < H) & (w10 > 0.0)
        m01 = valid_src & (x0 >= 0) & (x0 < W) & (y1 >= 0) & (y1 < H) & (w01 > 0.0)
        m11 = valid_src & (x1 >= 0) & (x1 < W) & (y1 >= 0) & (y1 < H) & (w11 > 0.0)

        n_off = n * hw64
        dst_hw00 = y0.to(tl.int64) * w64 + x0.to(tl.int64)
        dst_hw10 = y0.to(tl.int64) * w64 + x1.to(tl.int64)
        dst_hw01 = y1.to(tl.int64) * w64 + x0.to(tl.int64)
        dst_hw11 = y1.to(tl.int64) * w64 + x1.to(tl.int64)

        idx00 = n_off + dst_hw00
        idx10 = n_off + dst_hw10
        idx01 = n_off + dst_hw01
        idx11 = n_off + dst_hw11

        M00 = tl.load(max_ptr + idx00, mask=m00, other=-float('inf'))
        M10 = tl.load(max_ptr + idx10, mask=m10, other=-float('inf'))
        M01 = tl.load(max_ptr + idx01, mask=m01, other=-float('inf'))
        M11 = tl.load(max_ptr + idx11, mask=m11, other=-float('inf'))

        inv00 = tl.load(invden_ptr + idx00, mask=m00, other=0.0)
        inv10 = tl.load(invden_ptr + idx10, mask=m10, other=0.0)
        inv01 = tl.load(invden_ptr + idx01, mask=m01, other=0.0)
        inv11 = tl.load(invden_ptr + idx11, mask=m11, other=0.0)

        m00 = m00 & (inv00 > 0.0) & (M00 == M00) & (tl.abs(M00) < float('inf'))
        m10 = m10 & (inv10 > 0.0) & (M10 == M10) & (tl.abs(M10) < float('inf'))
        m01 = m01 & (inv01 > 0.0) & (M01 == M01) & (tl.abs(M01) < float('inf'))
        m11 = m11 & (inv11 > 0.0) & (M11 == M11) & (tl.abs(M11) < float('inf'))

        # Keep M[p] and invD[p] = 1/D[p] separate (rather than folding M + log(D))
        # so full fp32 mantissa precision is preserved even when |M[p]| >> 1.
        e00 = tl.where(m00, tl.exp(tl.minimum(tl.where(m00, z_safe - M00, 0.0), MAX_EXP_ARG)) * inv00, 0.0)
        e10 = tl.where(m10, tl.exp(tl.minimum(tl.where(m10, z_safe - M10, 0.0), MAX_EXP_ARG)) * inv10, 0.0)
        e01 = tl.where(m01, tl.exp(tl.minimum(tl.where(m01, z_safe - M01, 0.0), MAX_EXP_ARG)) * inv01, 0.0)
        e11 = tl.where(m11, tl.exp(tl.minimum(tl.where(m11, z_safe - M11, 0.0), MAX_EXP_ARG)) * inv11, 0.0)

        pi00 = w00 * e00
        pi10 = w10 * e10
        pi01 = w01 * e01
        pi11 = w11 * e11

        n_chw = n * c64 * hw64
        src_base = n_chw + hw
        dst_base00 = n_chw + dst_hw00
        dst_base10 = n_chw + dst_hw10
        dst_base01 = n_chw + dst_hw01
        dst_base11 = n_chw + dst_hw11

        dot00 = tl.zeros([BLOCK_P], dtype=tl.float32)
        dot10 = tl.zeros([BLOCK_P], dtype=tl.float32)
        dot01 = tl.zeros([BLOCK_P], dtype=tl.float32)
        dot11 = tl.zeros([BLOCK_P], dtype=tl.float32)

        for c in range(0, C):
            c_off = tl.cast(c, tl.int64) * hw64
            g00 = tl.load(outgrad_ptr + dst_base00 + c_off, mask=m00, other=0.0)
            g10 = tl.load(outgrad_ptr + dst_base10 + c_off, mask=m10, other=0.0)
            g01 = tl.load(outgrad_ptr + dst_base01 + c_off, mask=m01, other=0.0)
            g11 = tl.load(outgrad_ptr + dst_base11 + c_off, mask=m11, other=0.0)

            if NEEDS_IN_GRAD:
                ig = pi00 * g00 + pi10 * g10 + pi01 * g01 + pi11 * g11
                tl.store(ingrad_ptr + src_base + c_off, ig, mask=p_mask)

            if NEEDS_FLOW_GRAD or NEEDS_METRIC_GRAD:
                val = tl.load(in_ptr + src_base + c_off, mask=valid_src, other=0.0)
                dot00 += g00 * val
                dot10 += g10 * val
                dot01 += g01 * val
                dot11 += g11 * val

        if NEEDS_FLOW_GRAD or NEEDS_METRIC_GRAD:
            del00 = tl.load(delta_ptr + idx00, mask=m00, other=0.0)
            del10 = tl.load(delta_ptr + idx10, mask=m10, other=0.0)
            del01 = tl.load(delta_ptr + idx01, mask=m01, other=0.0)
            del11 = tl.load(delta_ptr + idx11, mask=m11, other=0.0)

            d00 = dot00 - del00
            d10 = dot10 - del10
            d01 = dot01 - del01
            d11 = dot11 - del11

            if NEEDS_METRIC_GRAD:
                mg = pi00 * d00 + pi10 * d10 + pi01 * d01 + pi11 * d11
                tl.store(metricgrad_ptr + p_idx64, mg, mask=p_mask)

            if NEEDS_FLOW_GRAD:
                fgx = (
                    e00 * (-dy1) * d00
                    + e10 * dy1 * d10
                    + e01 * (-dy0) * d01
                    + e11 * dy0 * d11
                )
                fgy = (
                    e00 * (-dx1) * d00
                    + e10 * (-dx0) * d10
                    + e01 * dx1 * d01
                    + e11 * dx0 * d11
                )
                tl.store(flowgrad_ptr + flow_base, fgx, mask=p_mask)
                tl.store(flowgrad_ptr + flow_base + hw64, fgy, mask=p_mask)


class _stable_softsplat_triton_func(torch.autograd.Function):
    @staticmethod
    @torch.amp.custom_fwd(device_type='cuda', cast_inputs=torch.float32)
    def forward(ctx, tenIn, tenFlow, tenMetric, strEps):
        tenIn = tenIn.float().contiguous()
        tenFlow = tenFlow.float().contiguous()
        tenMetric = tenMetric.float().contiguous()

        intN, intC, intH, intW = tenIn.shape
        intTotal = intN * intH * intW

        if intTotal == 0 or intC == 0:
            tenOut = torch.empty_like(tenIn)
            ctx.strEps = strEps
            ctx.blnEmpty = True
            ctx.save_for_backward(tenIn, tenFlow, tenMetric)
            return tenOut

        tenM = torch.full((intN, 1, intH, intW), float('-inf'), device=tenIn.device, dtype=torch.float32)
        tenN = torch.zeros_like(tenIn)
        tenD = torch.zeros((intN, 1, intH, intW), device=tenIn.device, dtype=torch.float32)

        intBlockP = 256
        intBlockC = 32
        intGridP = triton.cdiv(intTotal, intBlockP)
        intGridC = triton.cdiv(intC, intBlockC)

        _softsplat_max_kernel[(intGridP,)](
            tenFlow,
            tenMetric,
            tenM,
            intN,
            intH,
            intW,
            TAU=_TAU,
            BLOCK_P=intBlockP,
        )

        _softsplat_fwd_kernel[(intGridP, intGridC)](
            tenIn,
            tenFlow,
            tenMetric,
            tenM,
            tenN,
            tenD,
            intN,
            intC,
            intH,
            intW,
            MAX_EXP_ARG=_MAX_EXP_ARG,
            BLOCK_P=intBlockP,
            BLOCK_C=intBlockC,
        )

        tenOut, tenInvD, tenUseDelta = _normalize_and_inv_den(tenN, tenD, strEps)

        ctx.strEps = strEps
        ctx.blnEmpty = False
        if tenUseDelta is not None:
            ctx.save_for_backward(tenIn, tenFlow, tenMetric, tenM, tenInvD, tenOut, tenUseDelta)
        else:
            ctx.save_for_backward(tenIn, tenFlow, tenMetric, tenM, tenInvD, tenOut)

        return tenOut

    @staticmethod
    @torch.autograd.function.once_differentiable
    @torch.amp.custom_bwd(device_type='cuda')
    def backward(ctx, tenOutgrad):
        blnIn = ctx.needs_input_grad[0]
        blnFlow = ctx.needs_input_grad[1]
        blnMetric = ctx.needs_input_grad[2]

        if ctx.blnEmpty:
            tenIn, tenFlow, tenMetric = ctx.saved_tensors
            return (
                torch.zeros_like(tenIn) if blnIn else None,
                torch.zeros_like(tenFlow) if blnFlow else None,
                torch.zeros_like(tenMetric) if blnMetric else None,
                None,
            )

        if not (blnIn or blnFlow or blnMetric):
            return None, None, None, None

        if ctx.strEps == 'clipeps':
            tenIn, tenFlow, tenMetric, tenM, tenInvD, tenOut, tenUseDelta = ctx.saved_tensors
        else:
            tenIn, tenFlow, tenMetric, tenM, tenInvD, tenOut = ctx.saved_tensors
            tenUseDelta = None

        tenOutgrad = tenOutgrad.float().contiguous()

        intN, intC, intH, intW = tenIn.shape
        intTotal = intN * intH * intW

        if blnFlow or blnMetric:
            tenDelta = (tenOutgrad * tenOut).sum(dim=1, keepdim=True).contiguous()
            if tenUseDelta is not None:
                tenDelta = torch.where(tenUseDelta, tenDelta, 0.0).contiguous()
        else:
            tenDelta = tenInvD  # unused dummy pointer

        tenIngrad = torch.empty_like(tenIn) if blnIn else tenIn
        tenFlowgrad = torch.empty_like(tenFlow) if blnFlow else tenFlow
        tenMetricgrad = torch.empty_like(tenMetric) if blnMetric else tenMetric

        intBlockP = 256
        intGridP = triton.cdiv(intTotal, intBlockP)

        _softsplat_bwd_kernel[(intGridP,)](
            tenIn,
            tenFlow,
            tenMetric,
            tenOutgrad,
            tenM,
            tenInvD,
            tenDelta,
            tenIngrad,
            tenFlowgrad,
            tenMetricgrad,
            intN,
            intC,
            intH,
            intW,
            MAX_EXP_ARG=_MAX_EXP_ARG,
            NEEDS_IN_GRAD=blnIn,
            NEEDS_FLOW_GRAD=blnFlow,
            NEEDS_METRIC_GRAD=blnMetric,
            BLOCK_P=intBlockP,
        )

        return (
            tenIngrad if blnIn else None,
            tenFlowgrad if blnFlow else None,
            tenMetricgrad if blnMetric else None,
            None,
        )


##########################################################


def _get_coords(intH: int, intW: int, objDevice: torch.device, objDtype: torch.dtype):
    objKey = (intH, intW, objDevice, objDtype)
    if objKey not in _stable_tenCoord:
        tenX = torch.arange(intW, device=objDevice, dtype=objDtype).view(1, 1, intW).expand(1, intH, intW)
        tenY = torch.arange(intH, device=objDevice, dtype=objDtype).view(1, intH, 1).expand(1, intH, intW)
        _stable_tenCoord[objKey] = (tenX, tenY)
    return _stable_tenCoord[objKey]


def _compute_bilinear_corners(tenFlow: torch.Tensor, tenMetric: torch.Tensor):
    intN, _, intH, intW = tenFlow.shape
    intHW = intH * intW
    intTotal = intN * intHW
    objDevice = tenFlow.device
    objDtype = tenFlow.dtype

    tenGridX, tenGridY = _get_coords(intH, intW, objDevice, objDtype)
    tenFxRaw = tenGridX + tenFlow[:, 0]
    tenFyRaw = tenGridY + tenFlow[:, 1]
    tenZRaw = tenMetric[:, 0]

    tenValidSrc = torch.isfinite(tenFxRaw) & torch.isfinite(tenFyRaw) & torch.isfinite(tenZRaw)

    tenFx = torch.where(tenValidSrc, tenFxRaw, -10.0)
    tenFy = torch.where(tenValidSrc, tenFyRaw, -10.0)
    tenZ = torch.where(tenValidSrc, tenZRaw, 0.0).reshape(intTotal)

    tenX0 = torch.floor(tenFx).to(torch.int64)
    tenY0 = torch.floor(tenFy).to(torch.int64)
    tenX1 = tenX0 + 1
    tenY1 = tenY0 + 1

    tenDx1 = tenX1.to(objDtype) - tenFx
    tenDx0 = tenFx - tenX0.to(objDtype)
    tenDy1 = tenY1.to(objDtype) - tenFy
    tenDy0 = tenFy - tenY0.to(objDtype)

    tenSelfIdx = torch.arange(intTotal, device=objDevice, dtype=torch.int64)
    tenBatchOff = (torch.arange(intN, device=objDevice, dtype=torch.int64) * intHW).view(intN, 1, 1)

    lstCorners = []
    for tenCx, tenCy, tenW, tenDwx, tenDwy in (
        (tenX0, tenY0, tenDx1 * tenDy1, -tenDy1, -tenDx1),
        (tenX1, tenY0, tenDx0 * tenDy1, tenDy1, -tenDx0),
        (tenX0, tenY1, tenDx1 * tenDy0, -tenDy0, tenDx1),
        (tenX1, tenY1, tenDx0 * tenDy0, tenDy0, tenDx0),
    ):
        tenMask = (
            tenValidSrc
            & (tenCx >= 0)
            & (tenCx < intW)
            & (tenCy >= 0)
            & (tenCy < intH)
            & (tenW > 0.0)
        ).reshape(intTotal)
        tenRawIdx = (tenBatchOff + tenCy * intW + tenCx).reshape(intTotal)
        # Route masked entries to their own unique slot so scatter/index_add has zero contention.
        tenIdx = torch.where(tenMask, tenRawIdx, tenSelfIdx)
        lstCorners.append((
            tenIdx,
            tenMask,
            tenW.reshape(intTotal),
            tenDwx.reshape(intTotal),
            tenDwy.reshape(intTotal),
        ))

    return tenZ, lstCorners


class _stable_softsplat_pytorch_func(torch.autograd.Function):
    @staticmethod
    @torch.amp.custom_fwd(device_type='cuda', cast_inputs=torch.float32)
    def forward(ctx, tenIn, tenFlow, tenMetric, strEps):
        objDtype = torch.promote_types(tenIn.dtype, torch.promote_types(tenFlow.dtype, tenMetric.dtype))
        if objDtype in (torch.float16, torch.bfloat16):
            objDtype = torch.float32

        tenIn = tenIn.to(objDtype)
        tenFlow = tenFlow.to(objDtype)
        tenMetric = tenMetric.to(objDtype)

        intN, intC, intH, intW = tenIn.shape
        intTotal = intN * intH * intW
        objDevice = tenIn.device

        if intTotal == 0 or intC == 0:
            tenOut = torch.empty_like(tenIn)
            ctx.strEps = strEps
            ctx.blnEmpty = True
            ctx.save_for_backward(tenIn, tenFlow, tenMetric)
            return tenOut

        tenZ, lstCorners = _compute_bilinear_corners(tenFlow, tenMetric)

        # Pass 1 (non-differentiable): per-destination max of Z + log(max(b, tau)).
        tenMFlat = torch.full((intTotal,), float('-inf'), device=objDevice, dtype=objDtype)
        for tenIdx, tenMask, tenW, _, _ in lstCorners:
            tenVal = torch.where(tenMask, tenZ + torch.log(tenW.clamp(min=_TAU)), float('-inf'))
            tenMFlat.scatter_reduce_(0, tenIdx, tenVal, reduce='amax', include_self=True)

        # Pass 2: shifted numerator and denominator accumulation.
        tenInFlat = tenIn.permute(0, 2, 3, 1).reshape(intTotal, intC).contiguous()
        tenNFlat = torch.zeros((intTotal, intC), device=objDevice, dtype=objDtype)
        tenDFlat = torch.zeros((intTotal,), device=objDevice, dtype=objDtype)

        for tenIdx, tenMask, tenW, _, _ in lstCorners:
            tenMk = tenMFlat[tenIdx]
            tenValid = tenMask & torch.isfinite(tenMk)
            tenDiff = torch.where(tenValid, (tenZ - tenMk).clamp(max=_MAX_EXP_ARG), 0.0)
            tenEw = torch.where(tenValid, tenW * torch.exp(tenDiff), 0.0)
            tenDFlat.index_add_(0, tenIdx, tenEw)
            tenNFlat.index_add_(0, tenIdx, tenInFlat * tenEw.unsqueeze(1))

        tenN = tenNFlat.view(intN, intH, intW, intC).permute(0, 3, 1, 2).contiguous()
        tenD = tenDFlat.view(intN, 1, intH, intW)
        tenM = tenMFlat.view(intN, 1, intH, intW)

        tenOut, tenInvD, tenUseDelta = _normalize_and_inv_den(tenN, tenD, strEps)

        ctx.strEps = strEps
        ctx.blnEmpty = False
        if tenUseDelta is not None:
            ctx.save_for_backward(tenIn, tenFlow, tenMetric, tenM, tenInvD, tenOut, tenUseDelta)
        else:
            ctx.save_for_backward(tenIn, tenFlow, tenMetric, tenM, tenInvD, tenOut)

        return tenOut

    @staticmethod
    @torch.autograd.function.once_differentiable
    @torch.amp.custom_bwd(device_type='cuda')
    def backward(ctx, tenOutgrad):
        blnIn = ctx.needs_input_grad[0]
        blnFlow = ctx.needs_input_grad[1]
        blnMetric = ctx.needs_input_grad[2]

        if ctx.blnEmpty:
            tenIn, tenFlow, tenMetric = ctx.saved_tensors
            return (
                torch.zeros_like(tenIn) if blnIn else None,
                torch.zeros_like(tenFlow) if blnFlow else None,
                torch.zeros_like(tenMetric) if blnMetric else None,
                None,
            )

        if not (blnIn or blnFlow or blnMetric):
            return None, None, None, None

        if ctx.strEps == 'clipeps':
            tenIn, tenFlow, tenMetric, tenM, tenInvD, tenOut, tenUseDelta = ctx.saved_tensors
        else:
            tenIn, tenFlow, tenMetric, tenM, tenInvD, tenOut = ctx.saved_tensors
            tenUseDelta = None

        objDtype = tenIn.dtype
        objDevice = tenIn.device
        intN, intC, intH, intW = tenIn.shape
        intTotal = intN * intH * intW

        tenOutgrad = tenOutgrad.to(objDtype)
        tenZ, lstCorners = _compute_bilinear_corners(tenFlow, tenMetric)

        tenOutgradFlat = tenOutgrad.permute(0, 2, 3, 1).reshape(intTotal, intC).contiguous()
        tenMFlat = tenM.reshape(intTotal)
        tenInvDFlat = tenInvD.reshape(intTotal)

        if blnFlow or blnMetric:
            tenInFlat = tenIn.permute(0, 2, 3, 1).reshape(intTotal, intC).contiguous()
            tenDelta = (tenOutgrad * tenOut).sum(dim=1, keepdim=True)
            if tenUseDelta is not None:
                tenDelta = torch.where(tenUseDelta, tenDelta, 0.0)
            tenDeltaFlat = tenDelta.reshape(intTotal)
        else:
            tenInFlat = None
            tenDeltaFlat = None

        tenIngradFlat = torch.zeros((intTotal, intC), device=objDevice, dtype=objDtype) if blnIn else None
        tenFgradX = torch.zeros((intTotal,), device=objDevice, dtype=objDtype) if blnFlow else None
        tenFgradY = torch.zeros((intTotal,), device=objDevice, dtype=objDtype) if blnFlow else None
        tenMgrad = torch.zeros((intTotal,), device=objDevice, dtype=objDtype) if blnMetric else None

        for tenIdx, tenMask, tenW, tenDwx, tenDwy in lstCorners:
            tenMk = tenMFlat[tenIdx]
            tenInvDk = tenInvDFlat[tenIdx]
            tenValid = tenMask & (tenInvDk > 0.0) & torch.isfinite(tenMk)
            tenDiff = torch.where(tenValid, (tenZ - tenMk).clamp(max=_MAX_EXP_ARG), 0.0)
            tenE = torch.where(tenValid, torch.exp(tenDiff) * tenInvDk, 0.0)
            tenPi = tenW * tenE

            tenGk = tenOutgradFlat[tenIdx]

            if blnIn:
                tenIngradFlat.addcmul_(tenGk, tenPi.unsqueeze(1))

            if blnFlow or blnMetric:
                tenDk = (tenGk * tenInFlat).sum(dim=1) - tenDeltaFlat[tenIdx]

                if blnMetric:
                    tenMgrad.addcmul_(tenPi, tenDk)

                if blnFlow:
                    tenEdk = tenE * tenDk
                    tenFgradX.addcmul_(tenDwx, tenEdk)
                    tenFgradY.addcmul_(tenDwy, tenEdk)

        tenIngrad = tenIngradFlat.view(intN, intH, intW, intC).permute(0, 3, 1, 2).contiguous() if blnIn else None
        tenFlowgrad = (
            torch.stack([tenFgradX.view(intN, intH, intW), tenFgradY.view(intN, intH, intW)], dim=1).contiguous()
            if blnFlow
            else None
        )
        tenMetricgrad = tenMgrad.view(intN, 1, intH, intW).contiguous() if blnMetric else None

        return tenIngrad, tenFlowgrad, tenMetricgrad, None


##########################################################


def _stable_softsplat(
    tenIn: torch.Tensor,
    tenFlow: torch.Tensor,
    tenMetric: torch.Tensor,
    strEps: str,
) -> torch.Tensor:
    objDtype = torch.promote_types(tenIn.dtype, torch.promote_types(tenFlow.dtype, tenMetric.dtype))
    blnUseTriton = (
        _HAS_TRITON
        and tenIn.is_cuda
        and tenFlow.is_cuda
        and tenMetric.is_cuda
        and objDtype in (torch.float16, torch.bfloat16, torch.float32)
    )
    if blnUseTriton:
        return _stable_softsplat_triton_func.apply(tenIn, tenFlow, tenMetric, strEps)
    return _stable_softsplat_pytorch_func.apply(tenIn, tenFlow, tenMetric, strEps)
