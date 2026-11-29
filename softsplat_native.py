#!/usr/bin/env python

import torch
import typing


##########################################################


softsplat_tenGrid = {}


def softsplat(tenIn:torch.Tensor, tenFlow:torch.Tensor, tenMetric:typing.Optional[torch.Tensor], strMode:str):
    assert(strMode.split('-')[0] in ['sum', 'avg', 'linear', 'soft'])

    if strMode == 'sum': assert(tenMetric is None)
    if strMode.split('-')[0] == 'avg': assert(tenMetric is None)
    if strMode.split('-')[0] == 'linear': assert(tenMetric is not None)
    if strMode.split('-')[0] == 'soft': assert(tenMetric is not None)

    if strMode.split('-')[0] == 'avg':
        tenIn = torch.cat([tenIn, tenIn.new_ones([tenIn.shape[0], 1, tenIn.shape[2], tenIn.shape[3]])], 1)

    elif strMode.split('-')[0] == 'linear':
        tenIn = torch.cat([tenIn * tenMetric, tenMetric], 1)

    elif strMode.split('-')[0] == 'soft':
        tenExp = tenMetric.exp()
        tenIn = torch.cat([tenIn * tenExp, tenExp], 1)

    # end

    tenOut = softsplat_func.apply(tenIn, tenFlow)

    if strMode.split('-')[0] in ['avg', 'linear', 'soft']:
        tenNormalize = tenOut[:, -1:, :, :]

        if len(strMode.split('-')) == 1:
            tenNormalize = tenNormalize + 0.0000001

        elif strMode.split('-')[1] == 'addeps':
            tenNormalize = tenNormalize + 0.0000001

        elif strMode.split('-')[1] == 'zeroeps':
            tenNormalize[tenNormalize == 0.0] = 1.0

        elif strMode.split('-')[1] == 'clipeps':
            tenNormalize = tenNormalize.clip(0.0000001, None)

        # end

        tenOut = tenOut[:, :-1, :, :] / tenNormalize
    # end

    return tenOut
# end


class softsplat_func(torch.autograd.Function):
    @staticmethod
    @torch.amp.custom_fwd(device_type='cuda', cast_inputs=torch.float32)
    def forward(self, tenIn, tenFlow):
        assert(tenFlow.shape[1] == 2)

        tenIn = tenIn.float() # manual cast in case amp is not enabled
        tenFlow = tenFlow.float() # manual cast in case amp is not enabled

        objKey = (tenFlow.shape[2], tenFlow.shape[3], tenFlow.device, tenFlow.dtype)

        if objKey not in softsplat_tenGrid:
            tenHor = torch.linspace(start=-1.0 + (1.0 / tenFlow.shape[3]), end=1.0 - (1.0 / tenFlow.shape[3]), steps=tenFlow.shape[3], dtype=tenFlow.dtype, device=tenFlow.device).view(1, 1, -1, 1).repeat(1, tenFlow.shape[2], 1, 1)
            tenVer = torch.linspace(start=-1.0 + (1.0 / tenFlow.shape[2]), end=1.0 - (1.0 / tenFlow.shape[2]), steps=tenFlow.shape[2], dtype=tenFlow.dtype, device=tenFlow.device).view(1, -1, 1, 1).repeat(1, 1, tenFlow.shape[3], 1)
            tenBase = torch.cat([tenHor, tenVer], -1)
            tenScale = torch.tensor(data=[2.0 / tenFlow.shape[3], 2.0 / tenFlow.shape[2]], device=tenFlow.device, dtype=tenFlow.dtype).view(1, 1, 1, 2)

            softsplat_tenGrid[objKey] = (tenBase, tenScale)
        # end

        tenBase, tenScale = softsplat_tenGrid[objKey]

        tenGrid = torch.addcmul(tenBase, tenFlow.permute(0, 2, 3, 1), tenScale).nan_to_num_(nan=-10.0, posinf=-10.0, neginf=-10.0)

        tenOut = torch.ops.aten.grid_sampler_2d_backward(tenIn, tenIn, tenGrid, 0, 0, False, [True, False])[0]

        self.save_for_backward(tenIn, tenGrid, tenScale)

        return tenOut
    # end

    @staticmethod
    @torch.autograd.function.once_differentiable
    @torch.amp.custom_bwd(device_type='cuda')
    def backward(self, tenOutgrad):
        tenIn, tenGrid, tenScale = self.saved_tensors

        tenOutgrad = tenOutgrad.contiguous()

        tenIngrad = None
        tenFlowgrad = None

        if self.needs_input_grad[0] == True:
            tenIngrad = torch.nn.functional.grid_sample(input=tenOutgrad, grid=tenGrid, mode='bilinear', padding_mode='zeros', align_corners=False)
        # end

        if self.needs_input_grad[1] == True:
            tenFlowgrad = (torch.ops.aten.grid_sampler_2d_backward(tenIn, tenOutgrad, tenGrid, 0, 0, False, [False, True])[1] * tenScale).permute(0, 3, 1, 2).contiguous()
        # end

        return tenIngrad, tenFlowgrad
    # end
# end
