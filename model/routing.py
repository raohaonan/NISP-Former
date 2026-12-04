"""Gather the selected event directly and share the feature-pooling indices."""

import weakref

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.modules.utils import _triple



class IndexedEventPropagation(nn.Module):
    """Exactly evaluate the one-hot 3D routing kernel on finite event inputs."""

    def __init__(self, stride=1, padding=1):
        super().__init__()
        self.stride = _triple(stride)
        self.padding = _triple(padding)
        self._plans = {}

    def __getstate__(self):
        return {**super().__getstate__(), "_plans": {}}

    def _apply(self, fn, recurse=True):
        self._plans.clear()
        return super()._apply(fn, recurse=recurse)

    def _plan(self, weight, dimensions):
        key = id(weight)
        entry = self._plans.get(key)
        version = None if weight.is_inference() else weight._version
        if (version is not None and entry and entry[0]() is weight and entry[1] == version
                and entry[2] == dimensions and entry[3] == weight.dtype and entry[4].device == weight.device):
            return entry[4]

        kd, kh, kw = weight.shape[-3:]
        pd, ph, pw = (n + 2 * p for n, p in zip(dimensions, self.padding, strict=True))
        od, oh, ow = ((n - k) // s + 1 for n, k, s in
                      zip((pd, ph, pw), (kd, kh, kw), self.stride, strict=True))
        with torch.no_grad():
            # torch.argmax preserves the original first flattened tie.
            selection = weight.detach().abs().flatten(1).argmax(dim=1)
            channel = selection // (kd * kh * kw)
            d = (selection // (kh * kw)) % kd
            h = (selection // kw) % kh
            w = selection % kw
            offset = ((channel * pd + d) * ph + h) * pw + w
            starts = (
                torch.arange(od, device=weight.device)[:, None, None] * self.stride[0] * ph * pw
                + torch.arange(oh, device=weight.device)[None, :, None] * self.stride[1] * pw
                + torch.arange(ow, device=weight.device)[None, None, :] * self.stride[2]
            )
            indices = offset[:, None, None, None] + starts[None]
        if version is not None:
            self._plans[key] = (weakref.ref(weight), version, dimensions, weight.dtype, indices)
        return indices

    def forward(self, events, weight):
        if events is None:
            return None
        if events.ndim == 4:
            events = events.unsqueeze(1)
        if events.shape[1] != weight.shape[1]:
            raise ValueError("Event channels must match the routing kernel")
        indices = self._plan(weight, events.shape[-3:])
        d, h, w = self.padding
        padded = F.pad(events, (w, w, h, h, d, d)).flatten(1)
        routed = padded.index_select(1, indices.reshape(-1)).reshape(events.shape[0], *indices.shape)
        dtype = torch.get_autocast_dtype(events.device.type) if torch.is_autocast_enabled(
            events.device.type) else torch.float32
        return routed.to(dtype=dtype)


class IndexedStem(nn.Module):
    """Reuse the initialized stem modules and retain their checkpoint names."""

    def __init__(self, stem):
        super().__init__()
        self.conv_layers = stem.conv_layers
        self.rpe_conv = stem.rpe_conv
        self.rpe_bn = stem.rpe_bn
        self.rpe_lif = stem.rpe_lif
        self.adaptive_propagator = IndexedEventPropagation(
            stem.adaptive_propagator.stride, stem.adaptive_propagator.padding)
        self.training = stem.training
        self.adaptive_propagator.training = stem.adaptive_propagator.training

    def forward(self, x, event_mask=None, current_timestep=None):
        if isinstance(event_mask, list):
            event_mask = torch.stack(event_mask)
        for conv, norm, dropout, lif, pool in self.conv_layers:
            if event_mask is not None:
                event_mask = self.adaptive_propagator(event_mask, conv.weight)
                lif.set_event_context(event_mask, current_timestep)
            x = lif(dropout(norm(conv(x))))
            if event_mask is None:
                x = pool(x)
            else:
                x, indices = F.max_pool3d(x, pool.kernel_size, pool.stride, pool.padding,
                                           pool.dilation, pool.ceil_mode, return_indices=True)
                event_mask = event_mask.flatten(2).gather(2, indices.flatten(2)).view_as(indices)
        residual = x
        if event_mask is not None:
            self.rpe_lif.set_event_context(event_mask, current_timestep)
        x = self.rpe_lif(self.rpe_bn(self.rpe_conv(x))) + residual
        return x, tuple(x.shape[2:]), event_mask


def use_indexed_routing(model):
    """Install the optimized stem on one model instance."""
    if not isinstance(model.patch_embed, IndexedStem):
        model.patch_embed = IndexedStem(model.patch_embed)
    return model
