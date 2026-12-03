"""Live updates over WebSocket: /api/v1/ws/live.

After each tick the clock thread calls ``LiveBroadcaster.publish`` with the new
snapshot as JSON. Every connected client has its own small, bounded queue:

* publishing never waits for a client, so a slow or stuck client can never
  hold up the clock thread;
* when a client's queue is full the oldest message is dropped (the newest
  snapshot matters most);
* a client that has lost too many messages is disconnected.

Threads: ``publish`` runs on the clock thread, while clients are served by the
server's event loop. The client list is protected by ``_lock``; the loop is
woken with ``call_soon_threadsafe``, the safe way to reach asyncio from
another thread.

Authentication: the token is sent in the first message, ``{"token": "..."}``,
never in the URL (URLs end up in logs and browser history).
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from collections import deque

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from core.exceptions import AuthorizationError
from core.users import Permission
from server.auth import InvalidTokenError, decode_access_token, user_for
from sim.engine import EngineSnapshot

logger = logging.getLogger(__name__)

AUTH_TIMEOUT_S = 5.0  # time allowed for the first (token) message
MAX_CLIENT_MESSAGE_BYTES = 4096  # clients only ever send the token message
POLICY_VIOLATION = 1008  # WebSocket close code
TRY_AGAIN_LATER = 1013  # WebSocket close code


class ClientTooSlowError(Exception):
    """The client fell too far behind and will be disconnected."""


def encode_snapshot(snapshot: EngineSnapshot) -> str:
    """Return a compact JSON text for one snapshot (no internal details)."""
    data = {
        "tick": snapshot.tick,
        "now_s": snapshot.now_s,
        "queue": snapshot.queue_length,
        "counts": {
            "reported": snapshot.reported,
            "dispatched": snapshot.dispatched,
            "arrived": snapshot.arrived,
            "completed": snapshot.completed,
            "reroutes": snapshot.reroutes,
        },
        "units": [
            {
                "id": unit.unit_id,
                "type": unit.unit_type.value,
                "status": unit.status.value,
                "lat": unit.lat,
                "lon": unit.lon,
                "incident": unit.incident_id,
            }
            for unit in snapshot.units
        ],
    }
    return json.dumps(data, separators=(",", ":"))


class LiveClient:
    """One connected viewer: a bounded queue of messages waiting to be sent."""

    def __init__(self, loop: asyncio.AbstractEventLoop, queue_size: int, max_dropped: int) -> None:
        """Create an empty queue owned by event loop ``loop``."""
        self._loop = loop
        self._messages: deque[str] = deque(maxlen=queue_size)  # full -> oldest falls out
        self._max_dropped = max_dropped
        self._ready = asyncio.Event()
        self.dropped = 0

    @property
    def too_slow(self) -> bool:
        """True once the client has lost more messages than allowed."""
        return self.dropped > self._max_dropped

    def offer(self, message: str) -> None:
        """Queue a message (any thread; the caller holds the broadcaster lock)."""
        if len(self._messages) == self._messages.maxlen:
            self.dropped += 1
        self._messages.append(message)
        # Raises RuntimeError if the loop is already closed; the broadcaster handles it.
        self._loop.call_soon_threadsafe(self._ready.set)

    async def next_messages(self) -> list[str]:
        """Wait for messages and return all that are queued, oldest first."""
        await self._ready.wait()
        self._ready.clear()
        if self.too_slow:
            raise ClientTooSlowError(f"client dropped {self.dropped} messages")
        messages = []
        while self._messages:  # popleft and append are atomic in CPython's deque
            messages.append(self._messages.popleft())
        return messages


class LiveBroadcaster:
    """Hands every published message to every connected client."""

    def __init__(self, queue_size: int = 10, max_dropped: int = 50) -> None:
        """Set the per-client queue size and how many drops a client may have."""
        if queue_size < 1 or max_dropped < 1:
            raise ValueError("queue_size and max_dropped must be positive")
        self._queue_size = queue_size
        self._max_dropped = max_dropped
        self._clients: set[LiveClient] = set()
        self._lock = threading.Lock()

    @property
    def client_count(self) -> int:
        """Number of connected clients."""
        with self._lock:
            return len(self._clients)

    def register(self) -> LiveClient:
        """Add a client; must be called from the event loop that will serve it."""
        client = LiveClient(asyncio.get_running_loop(), self._queue_size, self._max_dropped)
        with self._lock:
            self._clients.add(client)
        return client

    def unregister(self, client: LiveClient) -> None:
        """Remove a client (it is fine to remove one twice)."""
        with self._lock:
            self._clients.discard(client)

    def publish(self, message: str) -> None:
        """Queue ``message`` for every client. Never blocks (any thread)."""
        with self._lock:
            dead = []
            for client in self._clients:
                try:
                    client.offer(message)
                except RuntimeError:  # its event loop is closed: the server shut down
                    dead.append(client)
            for client in dead:
                self._clients.discard(client)

    def publish_snapshot(self, snapshot: EngineSnapshot) -> None:
        """Encode and publish one engine snapshot."""
        self.publish(encode_snapshot(snapshot))


# ---------------------------------------------------------------- endpoint

router = APIRouter()


@router.websocket("/ws/live")
async def live(websocket: WebSocket) -> None:
    """Send a snapshot after every tick to an authenticated viewer."""
    services = websocket.app.state.services
    await websocket.accept()
    if not await _authenticate(websocket, services.settings.jwt_secret.get_secret_value()):
        return
    broadcaster: LiveBroadcaster = services.broadcaster
    client = broadcaster.register()
    reader = asyncio.create_task(_read_until_closed(websocket))
    try:
        while not reader.done():
            waiter = asyncio.create_task(client.next_messages())
            done, _ = await asyncio.wait({waiter, reader}, return_when=asyncio.FIRST_COMPLETED)
            if waiter not in done:
                waiter.cancel()
                break  # the client left
            for message in waiter.result():
                await websocket.send_text(message)
    except ClientTooSlowError:
        logger.warning("closing a live client that fell too far behind")
        await websocket.close(code=TRY_AGAIN_LATER)
    except WebSocketDisconnect:
        logger.debug("live client left while a message was being sent")
    finally:
        broadcaster.unregister(client)
        reader.cancel()


async def _authenticate(websocket: WebSocket, secret: str) -> bool:
    """Read the first message and check its token; close the socket if it fails."""
    try:
        text = await asyncio.wait_for(websocket.receive_text(), AUTH_TIMEOUT_S)
        if len(text.encode("utf-8")) > MAX_CLIENT_MESSAGE_BYTES:
            raise ValueError("first message too large")
        token = json.loads(text)["token"]
        if not isinstance(token, str):
            raise TypeError("token must be a string")
        user = user_for(decode_access_token(token, secret))
        user.require(Permission.VIEW_UNITS)
    except WebSocketDisconnect:
        return False
    except (
        TimeoutError,  # no first message in time
        ValueError,  # not JSON, or too large
        KeyError,  # no "token" field
        TypeError,  # not an object, or token not a string
        InvalidTokenError,
        AuthorizationError,
    ):
        # Every failure gets the same answer; the reason goes only to the log.
        logger.info("live connection refused: bad or missing token", exc_info=True)
        await websocket.close(code=POLICY_VIOLATION)
        return False
    return True


async def _read_until_closed(websocket: WebSocket) -> None:
    """Drain client messages; close the socket if a client sends too much."""
    try:
        while True:
            text = await websocket.receive_text()
            if len(text.encode("utf-8")) > MAX_CLIENT_MESSAGE_BYTES:
                await websocket.close(code=POLICY_VIOLATION)
                return
    except WebSocketDisconnect:
        return
