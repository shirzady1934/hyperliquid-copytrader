"""Live feed of the target's fills over Hyperliquid's WebSocket.

It only wakes the trading loop early: the loop still reads positions over HTTP and decides
what to do, so a dropped or confused feed can never cause a wrong order, only a slower one
(the normal POLL_SECONDS check keeps running as a backup).
"""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Callable

import websocket

log = logging.getLogger("copytrader.feed")

PING_SECONDS = 30  # Hyperliquid closes connections that are quiet for 60 s
MAX_BACKOFF = 60
STABLE_SECONDS = 60  # a connection that lasted this long resets the reconnect back-off


def ws_url(base_url: str) -> str:
    return base_url.replace("https://", "wss://").replace("http://", "ws://").rstrip("/") + "/ws"


class FillFeed:
    def __init__(self, url: str, address: str, on_fill: Callable[[], None]):
        self.url = url
        self.address = address
        self.on_fill = on_fill
        self.connected = False
        self._stop = threading.Event()
        self._ws: websocket.WebSocket | None = None
        self._thread: threading.Thread | None = None

    def handle(self, raw: str) -> bool:
        """Process one message; True if it was a new fill of the target."""
        try:
            msg = json.loads(raw)
        except ValueError:
            return False
        if msg.get("channel") != "userFills":
            return False
        data = msg.get("data") or {}
        if data.get("isSnapshot"):  # the history sent right after subscribing, not a new trade
            return False
        if data.get("fills"):
            self.on_fill()
            return True
        return False

    def _run(self) -> None:
        backoff, failures = 1.0, 0
        sub = json.dumps({"method": "subscribe", "subscription": {"type": "userFills", "user": self.address}})
        while not self._stop.is_set():
            up_since = None
            try:
                self._ws = websocket.create_connection(self.url, timeout=15)
                self._ws.send(sub)
                self._ws.settimeout(PING_SECONDS)
                self.connected = True
                up_since = time.monotonic()
                log.info("live feed connected: trades of the target reach the bot instantly")
                unanswered = False
                while not self._stop.is_set():
                    try:
                        raw = self._ws.recv()
                    except websocket.WebSocketTimeoutException:
                        if unanswered:  # not even a pong for the last ping: the connection is dead
                            raise ConnectionError(f"no reply for {2 * PING_SECONDS} s") from None
                        self._ws.send(json.dumps({"method": "ping"}))
                        unanswered = True
                        continue
                    if not raw:
                        raise ConnectionError("closed by server")
                    unanswered = False
                    self.handle(raw)
            except Exception as e:
                if self._stop.is_set():
                    break
                if up_since is not None and time.monotonic() - up_since >= STABLE_SECONDS:
                    backoff, failures = 1.0, 0  # it worked for a while: start the back-off from 1 s again
                failures += 1
                if failures in (1, 5) or failures % 50 == 0:
                    log.warning("live feed down (%s: %s); the regular check still runs. Reconnecting in %.0fs", type(e).__name__, e, backoff)
            finally:
                self.connected = False
                if self._ws is not None:
                    try:
                        self._ws.close()
                    except Exception:
                        pass
            self._stop.wait(backoff)
            backoff = min(backoff * 2, MAX_BACKOFF)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True, name="fill-feed")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._ws is not None:
            try:
                self._ws.close()
            except Exception:
                pass
