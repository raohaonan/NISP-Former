"""The checkpoint-compatible NISP-Former and its frame-wise readout."""

import torch
from spikingjelly.clock_driven import functional

from model.nisp_former import EfficientSpikeBasdTransformer
from model.routing import use_indexed_routing


def build_model(device):
    model = EfficientSpikeBasdTransformer(in_channels=1, num_classes=2, embed_dims=64,
                                           num_heads=8, mlp_ratios=4, drop_rate=0.,
                                           drop_path_rate=0.1, T=48, depths=8, sr_ratios=1)
    for module in model.modules():
        if hasattr(module, "cupy_fp32_inference"):
            module.cupy_fp32_inference = False
    return use_indexed_routing(model).to(device)


def frame_average(model, bold, gate):
    if bold.ndim != 5 or bold.shape != gate.shape:
        raise ValueError("BOLD and gate must have matching [B,T,D,H,W] shapes")
    total = 0
    for t in range(bold.shape[1]):
        total = total + model(bold[:, t].unsqueeze(1), event_mask=gate[:, t], current_timestep=t)
    return total / bold.shape[1]


def reset(model):
    functional.reset_net(model)


def load_weights(model, checkpoint):
    # Load only trusted local checkpoints. Older jobs include optimizer and RNG state.
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    weights = payload.get("model", payload.get("state_dict", payload))
    model.load_state_dict({k.removeprefix("module."): v for k, v in weights.items()}, strict=True)
    return payload
