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

import pytest
import zmq.asyncio

from transfer_queue.utils import socket_pool


@pytest.mark.asyncio
@pytest.mark.parametrize("configured", [None, "17"])
async def test_context_socket_limit(monkeypatch, configured):
    monkeypatch.setattr(socket_pool, "_CONTEXTS", {})
    monkeypatch.delenv("ZMQ_MAX_SOCKETS", raising=False)
    with zmq.asyncio.Context() as default_ctx:
        expected = default_ctx.get(zmq.MAX_SOCKETS)
    if configured is not None:
        monkeypatch.setenv("ZMQ_MAX_SOCKETS", configured)
        expected = int(configured)

    with socket_pool._context_for_loop() as ctx:
        assert ctx.get(zmq.MAX_SOCKETS) == expected
        monkeypatch.setenv("ZMQ_MAX_SOCKETS", "23")
        assert socket_pool._context_for_loop() is ctx
        assert ctx.get(zmq.MAX_SOCKETS) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", ["not-an-integer", "0"])
async def test_invalid_socket_limit_allows_retry(monkeypatch, invalid):
    monkeypatch.setattr(socket_pool, "_CONTEXTS", {})
    monkeypatch.setenv("ZMQ_MAX_SOCKETS", invalid)
    with pytest.raises(ValueError, match="Invalid ZMQ_MAX_SOCKETS"):
        socket_pool._context_for_loop()

    monkeypatch.setenv("ZMQ_MAX_SOCKETS", "17")
    with socket_pool._context_for_loop() as ctx:
        assert ctx.get(zmq.MAX_SOCKETS) == 17
