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

import os
from contextlib import contextmanager

import psutil
import ray
import torch
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from transfer_queue.utils.logging_utils import get_logger

logger = get_logger(__name__)

DEFAULT_TORCH_NUM_THREADS = torch.get_num_threads()


def get_placement_group(num_ray_actors: int, num_cpus_per_actor: int = 1):
    """
    Create a placement group with SPREAD strategy for Ray actors.

    Args:
        num_ray_actors (int): Number of Ray actors to create.
        num_cpus_per_actor (int): Number of CPUs to allocate per actor.

    Returns:
        placement_group: The created placement group.
    """
    bundle = {"CPU": num_cpus_per_actor}
    placement_group = ray.util.placement_group([bundle for _ in range(num_ray_actors)], strategy="SPREAD")
    ray.get(placement_group.ready())
    return placement_group


def get_node_round_robin_scheduling_strategies(
    num_actors: int,
    required_node_resource: str | None = None,
    *,
    reserved_cpus: dict[str, float] | None = None,
) -> list[NodeAffinitySchedulingStrategy]:
    """Create hard-affinity strategies across nodes providing a resource.

    Eligible nodes must be alive and advertise a positive capacity for
    ``required_node_resource``. Actors are assigned to eligible nodes in
    deterministic round-robin order, skipping nodes whose CPU slots are full.
    Each actor requires one CPU, as declared by Controller and SimpleStorage.
    This is a total-capacity check, not a reservation of currently free CPUs.

    Args:
        num_actors: Number of Ray actors to schedule.
        required_node_resource: Ray custom resource required on eligible nodes.
        reserved_cpus: CPUs already assigned to persistent actors, keyed by node ID.

    Returns:
        One hard node-affinity scheduling strategy per actor.

    Raises:
        ValueError: If no eligible nodes exist or CPU capacity is insufficient.
    """
    eligible_nodes = sorted(
        (
            node
            for node in ray.nodes()
            if node.get("Alive", False)
            and (required_node_resource is None or node.get("Resources", {}).get(required_node_resource, 0) > 0)
        ),
        key=lambda node: node["NodeID"],
    )
    if not eligible_nodes:
        if required_node_resource is None:
            raise RuntimeError("No alive Ray nodes found. Is Ray initialized?")
        raise ValueError(
            f"No alive Ray nodes provide custom resource {required_node_resource!r}. "
            "Start an eligible node with a positive resource capacity or unset "
            "the corresponding required_node_resource option."
        )

    if required_node_resource is None and reserved_cpus is None:
        return [
            NodeAffinitySchedulingStrategy(node_id=eligible_nodes[i % len(eligible_nodes)]["NodeID"], soft=False)
            for i in range(num_actors)
        ]

    reservations = reserved_cpus or {}
    cpu_slots = {
        node["NodeID"]: max(0, int(node.get("Resources", {}).get("CPU", 0) - reservations.get(node["NodeID"], 0)))
        for node in eligible_nodes
    }
    if sum(cpu_slots.values()) < num_actors:
        raise ValueError(
            f"Insufficient CPU capacity for {num_actors} actors requiring resource {required_node_resource!r}: "
            f"{sum(cpu_slots.values())} one-CPU slots remain after accounting for existing actors."
        )
    strategies: list[NodeAffinitySchedulingStrategy] = []
    while len(strategies) < num_actors:
        for node_id, slots in cpu_slots.items():
            if slots > 0:
                strategies.append(NodeAffinitySchedulingStrategy(node_id=node_id, soft=False))
                cpu_slots[node_id] -= 1
                if len(strategies) == num_actors:
                    break
    return strategies


@contextmanager
def limit_pytorch_auto_parallel_threads(target_num_threads: int | None = None, info: str = ""):
    """Prevent PyTorch from overdoing the automatic parallelism during tensor aggregation operations."""
    pytorch_current_num_threads = torch.get_num_threads()
    physical_cores = psutil.cpu_count(logical=False)
    pid = os.getpid()
    if target_num_threads is None:
        # auto determine target_num_threads
        if physical_cores >= 16:
            target_num_threads = 16
        else:
            target_num_threads = physical_cores

    if target_num_threads > physical_cores:
        logger.warning(
            f"target_num_threads {target_num_threads} should not exceed total "
            f"physical CPU cores {physical_cores}. Setting to {physical_cores}."
        )
        target_num_threads = physical_cores

    try:
        torch.set_num_threads(target_num_threads)
        logger.debug(
            f"{info} (pid={pid}): torch.get_num_threads() is {pytorch_current_num_threads}, "
            f"setting to {target_num_threads}."
        )
        yield
    finally:
        # Restore the original number of threads
        torch.set_num_threads(DEFAULT_TORCH_NUM_THREADS)
        logger.debug(
            f"{info} (pid={pid}): torch.get_num_threads() is {torch.get_num_threads()}, "
            f"restoring to {DEFAULT_TORCH_NUM_THREADS}."
        )


def ray_namespace() -> str:
    """Ray namespace of the TransferQueue named actors.

    Defaults to ``transfer_queue``, shared by every job on the Ray cluster (see #115). Set
    ``TQ_RAY_NAMESPACE`` in every process of a job to keep concurrent jobs apart.
    """
    return os.environ.get("TQ_RAY_NAMESPACE") or "transfer_queue"


def get_env_bool(env_key: str, default: bool = False) -> bool:
    """Robustly get a boolean from an environment variable."""
    env_value = os.getenv(env_key)

    if env_value is None:
        return default

    env_value_lower = env_value.strip().lower()

    true_values = {"true", "1", "yes", "y", "on"}
    return env_value_lower in true_values


# Thresholds above which a single request earns a log line. Both sit far above the normal range
# of single-digit milliseconds, so tripping either one is itself the finding.
TQ_STORAGE_SLOW_REQUEST_SECONDS = float(os.environ.get("TQ_STORAGE_SLOW_REQUEST_SECONDS", 5.0))
TQ_STORAGE_LARGE_PAYLOAD_MB = float(os.environ.get("TQ_STORAGE_LARGE_PAYLOAD_MB", 256))


def log_heavy_operation(component_id: str, operation: str, elapsed: float, payload_bytes: int, detail: str) -> None:
    """Warn about one slow or unusually large request; stay silent otherwise.

    Args:
        component_id: Storage manager or storage unit reporting the request.
        operation: Operation name, e.g. ``put`` or ``get``.
        elapsed: Wall time spent on the request, in seconds.
        payload_bytes: Serialized size of the payload on the wire.
        detail: Request shape, appended to the message verbatim.
    """
    payload_mb = payload_bytes / 2**20
    if elapsed < TQ_STORAGE_SLOW_REQUEST_SECONDS and payload_mb < TQ_STORAGE_LARGE_PAYLOAD_MB:
        return
    logger.warning(
        f"[{component_id}]: heavy {operation} {detail} serialized_mb={payload_mb:.1f} elapsed={elapsed:.2f}s"
    )
