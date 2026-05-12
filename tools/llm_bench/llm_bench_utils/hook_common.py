# -*- coding: utf-8 -*-
# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# flake8: noqa
import logging as log
import torch
import transformers
from packaging import version

TRANS_MIN_VERSION = '4.40.0'
TRANS_CACHE_POSITION_COMPAT_VERSION = '4.52.0'


def _set_initial_cache_position(model, seq_length, device, model_kwargs):
    if "cache_position" in model_kwargs and model_kwargs["cache_position"] is not None:
        return model_kwargs

    if "inputs_embeds" in model_kwargs and not model.config.is_encoder_decoder:
        inputs_embeds = model_kwargs["inputs_embeds"]
        seq_length, device = inputs_embeds.shape[1], inputs_embeds.device
    elif "decoder_inputs_embeds" in model_kwargs and model.config.is_encoder_decoder:
        decoder_inputs_embeds = model_kwargs["decoder_inputs_embeds"]
        seq_length, device = decoder_inputs_embeds.shape[1], decoder_inputs_embeds.device

    past_length = 0
    if (cache := model_kwargs.get("past_key_values")) is not None:
        if isinstance(cache, tuple):
            past_length = cache[0][0].shape[2]
        elif hasattr(cache, "get_seq_length"):
            past_length = cache.get_seq_length()

    cache_position = torch.ones(seq_length + past_length, dtype=torch.int64, device=device).cumsum(0) - 1
    model_kwargs["cache_position"] = cache_position
    return model_kwargs


def ensure_initial_cache_position_compatibility(ov_model):
    trans_version = version.parse(transformers.__version__)
    if trans_version < version.parse(TRANS_CACHE_POSITION_COMPAT_VERSION):
        return

    if hasattr(ov_model, "_get_initial_cache_position"):
        return

    log.info(
        "Adding benchmark compatibility hook for models without _get_initial_cache_position"
    )

    def _compat_get_initial_cache_position(self, seq_length, device, model_kwargs):
        return _set_initial_cache_position(self, seq_length, device, model_kwargs)

    type(ov_model)._get_initial_cache_position = _compat_get_initial_cache_position


def get_bench_hook(num_beams, ov_model, rag=False):
    min_version = version.parse(TRANS_MIN_VERSION)
    trans_version = version.parse(transformers.__version__)
    search_type = 'beam search' if num_beams > 1 else 'greedy search'
    if rag:
        import llm_bench_utils.hook_forward
        bench_hook = llm_bench_utils.hook_forward.RAGForwardHook()
        bench_hook.new_forward(ov_model)
        return bench_hook

    if trans_version >= min_version:
        import llm_bench_utils.hook_greedy_search
        import llm_bench_utils.hook_beam_search
        if num_beams > 1:
            bench_hook = llm_bench_utils.hook_beam_search.BeamSearchHook()
        else:
            bench_hook = llm_bench_utils.hook_greedy_search.GreedySearchHook()
        ensure_initial_cache_position_compatibility(ov_model)
        bench_hook.new_forward(ov_model)
        if hasattr(ov_model, "get_multimodal_embeddings"):
            bench_hook.new_get_multimodal_embeddings(ov_model)
    else:
        log.warning(f'The minimum version of transformers to get 1st and 2nd tokens latency of {search_type} is: {min_version}')
        bench_hook = None
    return bench_hook
