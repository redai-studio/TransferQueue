# Copyright 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2025 The TransferQueue Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Runtime-cost weighting helpers for cross-DP TransferQueue samplers."""

from __future__ import annotations

import math
from typing import Any, Sequence

RUNTIME_COST_FEATURE_DIM = 6
RUNTIME_COST_FEATURE_SCALES: tuple[float, ...] = (
    1.0,  # constant per-sample/microbatch bias
    1e3,  # total_lengths in k-tokens
    1e6,  # dense_attn_fraction * total_lengths^2 in (k-tokens)^2
    1e6,  # sparse_attn_fraction * total_lengths * sparse_budget in M-ops
    1e3,  # vision_patches in k-patches
    1e3,  # padding_tokens in k-tokens
)


def validate_cost_weights(cost_weights: Sequence[float] | None) -> tuple[float, ...] | None:
    """Validate and normalize a 6-element non-negative runtime cost vector."""
    if cost_weights is None:
        return None
    weights = tuple(float(w) for w in cost_weights)
    if len(weights) != RUNTIME_COST_FEATURE_DIM:
        raise ValueError(f"cost_weights must have length {RUNTIME_COST_FEATURE_DIM}, got {len(weights)}")
    if any(not math.isfinite(w) or w < 0.0 for w in weights):
        raise ValueError("cost_weights entries must be finite and non-negative")
    return weights


def compute_sample_runtime_weight(
    meta: dict[str, Any] | None,
    *,
    cost_weights: Sequence[float] | None = None,
    default_length: int = 1,
    scale_factor: int = 1000,
) -> int:
    """Compute a positive integer balancing weight for one sample.

    Priority order:
    1. Explicit finite positive ``meta["runtime_cost"]`` if supplied by producer.
    2. Predicted cost from ``cost_weights`` and observable metadata features
       (``total_lengths``, optional ``vision_patches``, ``sparse_budget``,
       ``padding_tokens``, ``dense_attn_fraction``, ``sparse_attn_fraction``).
    3. Raw ``meta["total_lengths"]`` (preserving exact legacy seqlen balancing).
    """
    info = meta if isinstance(meta, dict) else {}
    raw_cost = info.get("runtime_cost")
    if raw_cost is not None:
        cost_val = float(raw_cost)
        if math.isfinite(cost_val) and cost_val > 0.0:
            return max(1, int(round(cost_val * scale_factor)))

    total_len = int(info.get("total_lengths", default_length))
    if cost_weights is None:
        return max(1, total_len)

    weights = validate_cost_weights(cost_weights)
    assert weights is not None

    dense_frac = float(info.get("dense_attn_fraction", 1.0))
    sparse_frac = float(info.get("sparse_attn_fraction", 0.0))
    sparse_budget = int(info.get("sparse_budget", 0) or 0)
    vision_patches = int(info.get("vision_patches", 0) or 0)
    padding_tokens = int(info.get("padding_tokens", 0) or 0)

    raw_features = (
        1.0,
        float(total_len),
        float(total_len * total_len) * max(0.0, dense_frac),
        float(total_len * sparse_budget) * max(0.0, sparse_frac),
        float(vision_patches),
        float(padding_tokens),
    )
    scaled_features = (val / scale for val, scale in zip(raw_features, RUNTIME_COST_FEATURE_SCALES, strict=True))
    predicted_ms = math.fsum(f * w for f, w in zip(scaled_features, weights, strict=True))
    if not math.isfinite(predicted_ms) or predicted_ms <= 0.0:
        return max(1, total_len)
    return max(1, int(round(predicted_ms * scale_factor)))
