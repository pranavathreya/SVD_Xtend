"""Inference padding adapted from main commit 94143ae."""

from contextlib import contextmanager
from types import MethodType

import torch
import torch.nn.functional as F


def _wrap_conv_forward(module, inputs, weight, bias):
    left, right, top, bottom = module._reversed_padding_repeated_twice
    if left or right:
        inputs = F.pad(inputs, (left, right, 0, 0), mode="circular")
    if top or bottom:
        inputs = F.pad(inputs, (0, 0, top, bottom))
    return F.conv2d(inputs, weight, bias, module.stride, 0, module.dilation, module.groups)


@contextmanager
def circular_panorama_padding(unet, vae):
    """Wrap horizontally and zero-pad vertically for Conv2d inference."""
    missing = object()
    original = {}
    try:
        for model in (unet, vae):
            for module in model.modules():
                if not isinstance(module, torch.nn.Conv2d) or module in original:
                    continue
                if not any(module._reversed_padding_repeated_twice):
                    continue
                original[module] = vars(module).get("_conv_forward", missing)
                module._conv_forward = MethodType(_wrap_conv_forward, module)
        yield
    finally:
        for module, previous in original.items():
            if previous is missing:
                del module._conv_forward
            else:
                module._conv_forward = previous
