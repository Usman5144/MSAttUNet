# -*- coding: utf-8 -*-
from __future__ import annotations

from .unet_family import (
    build_unet,
    build_resunet,
    build_attunet,
    build_attunet_ms,
    build_ms_attunet,
)

from .unetpp import build_unetpp
from .adaptive_msattunet import build_adaptive_msattunet


def build_model(model_name: str, input_shape: tuple[int, int, int], model_cfg: dict):
    model_name = model_name.lower()

    if model_name == "unet":
        return build_unet(input_shape=input_shape, **model_cfg)

    if model_name == "resunet":
        return build_resunet(input_shape=input_shape, **model_cfg)

    if model_name == "attunet":
        return build_attunet(input_shape=input_shape, **model_cfg)

    if model_name == "attunet_ms":
        return build_attunet_ms(input_shape=input_shape, **model_cfg)

    if model_name == "ms_attunet":
        return build_ms_attunet(input_shape=input_shape, **model_cfg)

    if model_name == "adaptive_msattunet":
        return build_adaptive_msattunet(
            input_shape=input_shape,
            **model_cfg
        )

    if model_name == "unetpp":
        return build_unetpp(input_shape=input_shape, model_cfg=model_cfg)

    raise ValueError(f"Unknown model: {model_name}")