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

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from transfer_queue.storage.managers.base import StorageManager
from transfer_queue.storage.managers.mooncake_manager import MooncakeStorageManager


@pytest.mark.asyncio
async def test_mooncake_notify_rejects_missing_controller():
    manager = SimpleNamespace(
        controller_info=None,
        storage_manager_id="moon",
        _require_production_ack=MooncakeStorageManager._require_production_ack,
    )
    with pytest.raises(RuntimeError, match="has no controller"):
        await StorageManager.notify_data_update(manager, "p0", [], {})


@pytest.mark.asyncio
@pytest.mark.parametrize("moon", [False, True], ids=["simplestorage", "mooncake"])
@pytest.mark.parametrize(
    "ack, error, message",
    [
        (True, None, ""),
        (False, RuntimeError, "rejected the production-status update"),
        (None, TimeoutError, "No production-status ACK"),
    ],
)
async def test_strict_notification_requires_positive_ack(moon, ack, error, message):
    manager = SimpleNamespace(
        controller_info=SimpleNamespace(id="controller"),
        storage_manager_id="notification-test",
        _notify_loop=asyncio.get_running_loop(),
        _notify_and_wait=AsyncMock(return_value=ack),
        _require_production_ack=MooncakeStorageManager._require_production_ack if moon else False,
    )
    if error is None:
        assert await StorageManager.notify_data_update(manager, "p0", [0], {}, require_ack=not moon)
    else:
        with pytest.raises(error, match=message):
            await StorageManager.notify_data_update(manager, "p0", [0], {}, require_ack=not moon)
