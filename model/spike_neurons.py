import torch
import torch.nn as nn
from spikingjelly.clock_driven import neuron, surrogate

__all__ = ['VoxelDynamicLIF', 'DynamicTauLIFNode']

# ==========================================
# 1. 核心改进：事件感知的 LIF 神经元
# ==========================================
class VoxelDynamicLIF(neuron.LIFNode):

    def __init__(self, tau=2.0, detach_reset=True, cupy_fp32_inference=True,
                 min_window=1, max_window=5):
        super().__init__(tau=tau, detach_reset=detach_reset)
        self.current_event_mask = None
        self.current_timestep = None

    def set_event_context(self, event_mask, timestep):
        """
        event_mask: [B, C, D, H, W]
        """
        if isinstance(event_mask, list):
            self.current_event_mask = torch.stack(event_mask)
        else:
            self.current_event_mask = event_mask
        self.current_timestep = timestep

    def forward(self, x):
        if self.current_event_mask is not None:
            if hasattr(self, 'v') and isinstance(self.v, torch.Tensor):
                mask = self.current_event_mask  # Expect [B, C, D, H, W]

                if mask.dtype == torch.bool:
                    mask = mask.float()

                if self.v.ndim == 5 and mask.ndim == 5:
                    if self.v.shape == mask.shape:
                        self.v = self.v * mask

        return super().forward(x)



class DynamicTauLIFNode(neuron.LIFNode):

    def __init__(self, channels, tau=2.0,  decay_input=True,
                 detach_reset=True, surrogate_function=surrogate.ATan(), cupy_fp32_inference=True):
        super().__init__(tau=tau, decay_input=decay_input, v_threshold=1.0,
                         v_reset=0.0, detach_reset=detach_reset,
                         surrogate_function=surrogate_function)
        self.last_x = None
        self.last_mean_x = None

        self.tau_generator = nn.Conv1d(channels, channels, kernel_size=1)
        self.tau_generator_BN = nn.BatchNorm1d(channels)
        self.tau_generator_LIF = neuron.LIFNode(tau=2.0, detach_reset=True)

    def forward(self, x):
        if x.ndim == 5:
            x_flat = x.flatten(2)
        else:
            x_flat = x
        if self.last_x is None:

            diff = torch.zeros_like(x_flat)
        else:
            # print('x_flat',x_flat.shape)
            # print('self.last_x', self.last_x.shape)
            diff = x_flat - self.last_x

        alpha = self.tau_generator(diff)
        aplpha_BN = self.tau_generator_BN(alpha)
        alpha_finnal = self.tau_generator_LIF(aplpha_BN)
        self.v = self.v * alpha_finnal

        self.last_x = x_flat.detach().clone()

        return super().forward(x)

    def reset(self):
        # 重置父类 LIF 状态 (v, spike)
        super().reset()
        # 重置差分记录
        self.last_x = None
