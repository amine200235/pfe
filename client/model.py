from __future__ import annotations

import logging
from collections import OrderedDict
from typing import Dict, List

import torch
from torch import nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

logger = logging.getLogger(__name__)


def build_model(config: Dict) -> nn.Module:
    model_cfg = config["model"]
    num_classes = config["dataset"]["num_classes"]

    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if model_cfg["pretrained"] else None
    model = efficientnet_b0(weights=weights)

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=model_cfg["dropout"], inplace=True),
        nn.Linear(in_features, num_classes),
    )

    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("EfficientNet-B0 built: %d params (%d trainable), %d output classes", n_params, n_trainable, num_classes)
    return model


def get_model_parameters(model: nn.Module) -> List[torch.Tensor]:
    return [tensor.detach().cpu().clone() for tensor in model.state_dict().values()]


def set_model_parameters(model: nn.Module, parameters: List[torch.Tensor]) -> None:
    state_dict_keys = list(model.state_dict().keys())
    if len(state_dict_keys) != len(parameters):
        raise ValueError(f"Parameter count mismatch: model has {len(state_dict_keys)} tensors, received {len(parameters)}.")
    new_state = OrderedDict((key, tensor.to(torch.float32)) for key, tensor in zip(state_dict_keys, parameters))
    model.load_state_dict(new_state, strict=True)