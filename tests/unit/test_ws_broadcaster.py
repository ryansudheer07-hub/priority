"""Tests for the live broadcaster in server/ws.py (no network needed)."""

from __future__ import annotations

import asyncio
import json
import threading
import time

import pytest

from core.vehicles import UnitType, VehicleStatus
from server.ws import ClientTooSlowError, LiveBroadcaster, encode_snapshot
from sim.engine import EngineSnapshot, UnitView


def snapshot(tick: int = 3) -> EngineSnapshot:
    unit = UnitView(7, UnitType.AMBULANCE, VehicleStatus.EN_ROUTE, 11, 12.9, 77.48, 5)
    return EngineSnapshot(
        tick=tick,
        now_s=45.0,
        queue_length=2,
        units=(unit,),
        reported=6,
        dispatched=4,
        arrived=3,
        completed=1,
        reroutes=0,
    )


def test_snapshot_is_encoded_as_compact_json() -> None:
    data = json.loads(encode_snapshot(snapshot()))
    assert data == {
        "tick": 3,
        "now_s": 45.0,
        "queue": 2,
        "counts": {"reported": 6, "dispatched": 4, "arrived": 3, "completed": 1, "reroutes": 0},
        "units": [
            {
                "id": 7,
                "type": "AMBULANCE",
                "status": "EN_ROUTE",
                "lat": 12.9,
                "lon": 77.48,
                "incident": 5,
            }
        ],
    }
    assert " " not in encode_snapshot(snapshot())  # compact: no spaces


def test_messages_published_from_another_thread_arrive_in_order() -> None:
    async def scenario() -> list[str]:
        broadcaster = LiveBroadcaster(queue_size=10, max_dropped=5)
        client = broadcaster.register()
        publisher = threading.Thread(
            target=lambda: [broadcaster.publish(f"m{i}") for i in range(3)]
        )
        publisher.start()
        publisher.join()
        received: list[str] = []
        while len(received) < 3:
            received += await asyncio.wait_for(client.next_messages(), 2.0)
        return received

    assert asyncio.run(scenario()) == ["m0", "m1", "m2"]


def test_slow_client_keeps_only_the_newest_messages() -> None:
    async def scenario() -> tuple[list[str], int]:
        broadcaster = LiveBroadcaster(queue_size=3, max_dropped=10)
        client = broadcaster.register()
        for i in range(5):
            broadcaster.publish(f"m{i}")
        return await client.next_messages(), client.dropped

    assert asyncio.run(scenario()) == (["m2", "m3", "m4"], 2)


def test_client_that_falls_too_far_behind_is_cut_off() -> None:
    async def scenario() -> None:
        broadcaster = LiveBroadcaster(queue_size=2, max_dropped=3)
        client = broadcaster.register()
        for i in range(10):
            broadcaster.publish(f"m{i}")
        with pytest.raises(ClientTooSlowError):
            await client.next_messages()

    asyncio.run(scenario())


def test_publishing_never_waits_for_a_client_that_does_not_read() -> None:
    async def scenario() -> float:
        broadcaster = LiveBroadcaster(queue_size=5, max_dropped=10**9)
        client = broadcaster.register()
        started = time.perf_counter()
        for i in range(20_000):
            broadcaster.publish(f"m{i}")
        elapsed = time.perf_counter() - started
        assert len(await client.next_messages()) == 5  # memory stays bounded
        return elapsed

    assert asyncio.run(scenario()) < 2.0


def test_unregistered_client_gets_nothing_more() -> None:
    async def scenario() -> int:
        broadcaster = LiveBroadcaster(queue_size=5, max_dropped=5)
        client = broadcaster.register()
        assert broadcaster.client_count == 1
        broadcaster.unregister(client)
        broadcaster.publish("late")
        return broadcaster.client_count

    assert asyncio.run(scenario()) == 0


def test_publishing_after_the_clients_loop_closed_is_harmless() -> None:
    broadcaster = LiveBroadcaster(queue_size=5, max_dropped=5)

    async def register() -> None:
        broadcaster.register()

    asyncio.run(register())  # the loop is closed when this returns
    broadcaster.publish("after shutdown")
    assert broadcaster.client_count == 0  # the dead client was removed


@pytest.mark.parametrize(("size", "dropped"), [(0, 5), (5, 0)])
def test_limits_must_be_positive(size: int, dropped: int) -> None:
    with pytest.raises(ValueError, match="positive"):
        LiveBroadcaster(queue_size=size, max_dropped=dropped)
