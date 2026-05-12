# -*- coding: utf-8 -*-
# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy


VLM_COMPONENT_OV_CONFIGS_KEY = "VLM_COMPONENT_OV_CONFIGS"
VLM_COMPONENT_NAME_ALIASES = {
    "lm_model": "language_model",
    "language": "language_model",
    "language_model": "language_model",
    "text_embeddings": "text_embeddings_model",
    "text_embeddings_model": "text_embeddings_model",
    "vision": "vision_embeddings",
    "vision_embeddings": "vision_embeddings",
    "vision_embeddings_model": "vision_embeddings",
    "text_embeddings_per_layer": "text_embeddings_per_layer",
    "text_embeddings_per_layer_model": "text_embeddings_per_layer",
}
SUPPORTED_VLM_COMPONENTS = (
    "language_model",
    "text_embeddings_model",
    "vision_embeddings",
    "text_embeddings_per_layer",
)


def normalize_vlm_component_name(component_name):
    normalized_name = VLM_COMPONENT_NAME_ALIASES.get(component_name)
    if normalized_name is None:
        supported = ", ".join(SUPPORTED_VLM_COMPONENTS)
        raise RuntimeError(
            f"Unsupported VLM component `{component_name}` in `{VLM_COMPONENT_OV_CONFIGS_KEY}`. "
            f"Supported components: {supported}"
        )
    return normalized_name


def split_vlm_component_ov_configs(ov_config):
    base_config = deepcopy(ov_config or {})
    raw_component_configs = base_config.pop(VLM_COMPONENT_OV_CONFIGS_KEY, None)
    if raw_component_configs is None:
        return base_config, {}
    if not isinstance(raw_component_configs, dict):
        raise RuntimeError(
            f"`{VLM_COMPONENT_OV_CONFIGS_KEY}` must be a JSON object keyed by component name"
        )

    normalized_component_configs = {}
    for component_name, component_config in raw_component_configs.items():
        if not isinstance(component_config, dict):
            raise RuntimeError(
                f"`{VLM_COMPONENT_OV_CONFIGS_KEY}.{component_name}` must be a JSON object with OV properties"
            )
        normalized_component_configs[normalize_vlm_component_name(component_name)] = deepcopy(component_config)

    return base_config, normalized_component_configs


def resolve_vlm_component_ov_configs(base_ov_config, component_ov_configs):
    resolved_component_configs = {}
    base_ov_config = deepcopy(base_ov_config or {})
    for component_name in SUPPORTED_VLM_COMPONENTS:
        resolved_component_configs[component_name] = {
            **base_ov_config,
            **deepcopy(component_ov_configs.get(component_name, {})),
        }
    return resolved_component_configs
