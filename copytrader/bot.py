"""The copy-trading loop: read the target's positions, scale them to our account, trade the difference."""

from __future__ import annotations

import json
import math
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Protocol

from .config import Config
from .logic import (
    AssetInfo,
    Order,
    Position,
    copy_ratio,
    desired_positions,
    net_perp_flows,
    plan_orders,
    round_price,
    round_size,
    slippage_price,
)

log = logging.getLogger("copytrader")

HTTP_TIMEOUT = 30  # seconds; without it one hung request would freeze the bot forever
ASSET_REFRESH_SECONDS = 3600
AGENT_CHECK_SECONDS = 6 * 3600
AGENT_WARN_DAYS = (14, 7, 3, 1)
HEARTBEAT_SECONDS = 24 * 3600
# In these account modes all USDC sits in one Spot balance, and the Perps "accountValue" is only the part
# used by open positions, so it says nothing about how much money the trader has.
UNIFIED_MODES = frozenset({"unifiedAccount", "portfolioMargin"})
ACCOUNT_MODE_SECONDS = 300
MODE_SWITCH_MOVE = 0.05  # a balance jump this big between two checks may be a mode switch: re-read the mode
MODE_RECHECK_GAP = 30.0  # seconds: at most one such re-read per account in this time (each costs weight 20)
STOP_CONFIRMATIONS = 2  # equity must read below the stop this many cycles in a row
CONFIRM_PAUSE = 1.0  # seconds before re-reading the target when a position we copy seems to be gone
EQUITY_DROP = 0.5  # the target's balance fell below this fraction of the last one: wait for a second reading
SIZE_MOVED = 0.002  # the target's position changed by more than this fraction: they traded it
HOLD_NOTICE_SECONDS = 60.0
BALANCE_MOVED = 0.05  # only a change this big in the target's balance is reported as money put in or taken out
VANISHED_SECONDS = 10.0  # our copy must be gone this long before we believe it
STOP_BEYOND = 0.01  # the stop order on the exchange sits this far past the bot's own stop, as a backup
STOP_LIQ_GAP = 0.03  # ... but always this far before the liquidation price
STOP_PX_TOLERANCE = 0.005
STOP_VERIFY_SECONDS = 300.0
STOP_RETRY_SECONDS = 60.0
TARGET_LOW_CONFIRM = 60.0  # seconds the target must stay under TARGET_MIN_BALANCE_USD before new trades stop
STOP_CONFIRM_GAP = 5.0  # seconds: the live feed can make checks 1 s apart, too close to call two readings
COOLDOWN_START, COOLDOWN_MAX = 60.0, 1800.0
LEDGER_PAGE_ROWS = 500  # the fewest rows a full answer of the ledger can have (time-range answers are capped)
LEDGER_MAX_PAGES = 50
FLOWS_REFRESH_SECONDS = 30  # how often deposits/withdrawals are re-read for the profit figure
FLOWS_JUMP = 0.02  # equity moved this much since that read (a deposit?): read them again soon, hide profit meanwhile
FLOWS_MIN_GAP = 5.0  # seconds between those extra reads
DEPOSIT_SETTLE_SECONDS = 60.0  # a new deposit may show in the balance and in the ledger at different moments: wait at most this long
MIN_STEP_GAP = 1.0  # seconds between checks when the live feed wakes the bot (protects the rate limit)
CLOSE_ROUNDS = 3  # close-all and the stop-loss retry what is still open, doubling the price limit each round
MAX_CLOSE_SLIPPAGE = 0.10
IOC_NO_MATCH = "could not immediately match"  # Hyperliquid's answer to an IOC order that found no price inside its limit


class Venue(Protocol):
    """What the bot needs from the exchange. HyperliquidVenue implements it; tests use a fake."""

    signer_address: str | None
    spot_hold: dict[str, float]  # address -> Spot USDC held by open trades and orders, at the last spot_usdc()

    def assets(self) -> dict[str, AssetInfo]: ...
    def user_state(self, address: str) -> dict[str, Any]: ...
    def spot_usdc(self, address: str) -> float: ...
    def abstraction(self, address: str) -> str: ...
    def agents(self, address: str) -> list[dict[str, Any]]: ...
    def user_role(self, address: str) -> dict[str, Any]: ...
    def mids(self) -> dict[str, float]: ...
    def ledger(self, address: str, start_ms: int) -> list[dict[str, Any]]: ...
    def set_leverage(self, coin: str, leverage: int, is_cross: bool) -> None: ...
    def ioc_order(self, coin: str, is_buy: bool, size: float, limit_px: float, reduce_only: bool) -> float: ...
    def stop_order(self, coin: str, is_buy: bool, size: float, trigger_px: float, limit_px: float) -> int: ...
    def cancel_order(self, coin: str, oid: int) -> None: ...
    def open_order_ids(self, address: str) -> set[int]: ...


class OrderRejected(Exception):
    pass


class Notifier(Protocol):
    def send(self, text: str) -> None: ...


class NullNotifier:
    def send(self, text: str) -> None:
        pass


class HyperliquidVenue:
    """Thin wrapper over the official SDK. Connects lazily, so a network problem at
    startup is retried by the main loop instead of crashing the program."""

    def __init__(self, cfg: Config):
        self._cfg = cfg
        self._info = None
        self._exchange = None
        self._wallet = None
        self.signer_address: str | None = None
        self.spot_hold: dict[str, float] = {}
        if cfg.secret_key and not cfg.dry_run:
            from eth_account import Account

            self._wallet = Account.from_key(cfg.secret_key)
            self.signer_address = self._wallet.address.lower()

    @property
    def info(self):
        if self._info is None:
            from hyperliquid.info import Info

            self._info = Info(self._cfg.base_url, skip_ws=True, timeout=HTTP_TIMEOUT)
        return self._info

    def _need_exchange(self):
        if self._wallet is None:
            raise RuntimeError("trading is disabled (dry run or no key)")
        if self._exchange is None:
            from hyperliquid.exchange import Exchange

            self._exchange = Exchange(self._wallet, self._cfg.base_url, account_address=self._cfg.account_address, timeout=HTTP_TIMEOUT)
        return self._exchange

    def assets(self) -> dict[str, AssetInfo]:
        out = {}
        for a in self.info.meta()["universe"]:
            if a.get("isDelisted"):
                continue
            out[a["name"]] = AssetInfo(a["name"], int(a["szDecimals"]), int(a["maxLeverage"]))
        return out

    def user_state(self, address: str) -> dict[str, Any]:
        return self.info.user_state(address)

    def spot_usdc(self, address: str) -> float:
        for b in self.info.spot_user_state(address).get("balances", []):
            if b.get("coin") == "USDC":
                self.spot_hold[address] = float(b.get("hold", 0))
                return float(b.get("total", 0))
        self.spot_hold[address] = 0.0
        return 0.0

    def abstraction(self, address: str) -> str:
        """Account mode: "unifiedAccount", "portfolioMargin", "default" or "disabled"."""
        r = self.info.post("/info", {"type": "userAbstraction", "user": address})
        if not isinstance(r, str):
            raise RuntimeError(f"unexpected account mode reply: {r!r}")
        return r

    def agents(self, address: str) -> list[dict[str, Any]]:
        return self.info.extra_agents(address) or []

    def user_role(self, address: str) -> dict[str, Any]:
        return self.info.post("/info", {"type": "userRole", "user": address}) or {}

    def mids(self) -> dict[str, float]:
        return {k: float(v) for k, v in self.info.all_mids().items()}

    def ledger(self, address: str, start_ms: int) -> list[dict[str, Any]]:
        """All deposit/withdrawal rows since start_ms. The exchange sends a limited number of rows per answer,
        oldest first: ask again from the last row's time until a short answer comes back."""
        rows: list[dict[str, Any]] = []
        seen: set[tuple] = set()
        start = int(start_ms)
        for _ in range(LEDGER_MAX_PAGES):
            page = self.info.post("/info", {"type": "userNonFundingLedgerUpdates", "user": address, "startTime": start}) or []
            new = [e for e in page if (e.get("time"), e.get("hash"), json.dumps(e.get("delta"), sort_keys=True)) not in seen]
            for e in new:
                seen.add((e.get("time"), e.get("hash"), json.dumps(e.get("delta"), sort_keys=True)))
            rows += new
            if len(page) < LEDGER_PAGE_ROWS or not new:
                return rows
            start = int(max(float(e.get("time", 0)) for e in page))  # same ms again: rows there may be cut off
        raise RuntimeError(f"more than {LEDGER_MAX_PAGES} pages of deposits/withdrawals")

    def _exchange_for(self, coin: str):
        """The SDK's Exchange keeps the coin list from when it was built. For a coin listed since,
        build it again: otherwise every order in that coin fails with a KeyError until a restart."""
        ex = self._need_exchange()
        if coin not in ex.info.name_to_coin:
            self._exchange = None
            ex = self._need_exchange()
            if coin not in ex.info.name_to_coin:
                raise OrderRejected(f"{coin} is not listed on the exchange")
        return ex

    def set_leverage(self, coin: str, leverage: int, is_cross: bool) -> None:
        r = self._exchange_for(coin).update_leverage(leverage, coin, is_cross)
        if not isinstance(r, dict) or r.get("status") != "ok":
            raise OrderRejected(f"could not set {coin} leverage to {leverage}x: {r}")

    def ioc_order(self, coin: str, is_buy: bool, size: float, limit_px: float, reduce_only: bool) -> float:
        r = self._exchange_for(coin).order(coin, is_buy, size, limit_px, {"limit": {"tif": "Ioc"}}, reduce_only=reduce_only)
        if not isinstance(r, dict) or r.get("status") != "ok":
            raise OrderRejected(str(r.get("response", r) if isinstance(r, dict) else r))
        filled = 0.0
        for s in r["response"]["data"]["statuses"]:
            if "error" in s:
                if IOC_NO_MATCH in str(s["error"]).lower():
                    continue  # nothing filled inside the price limit: not a rejection, tried again next cycle
                raise OrderRejected(s["error"])
            if "filled" in s:
                filled += float(s["filled"]["totalSz"])
        return filled

    def stop_order(self, coin: str, is_buy: bool, size: float, trigger_px: float, limit_px: float) -> int:
        """Reduce-only stop-market order that waits on the exchange. Returns its order id."""
        kind = {"trigger": {"triggerPx": trigger_px, "isMarket": True, "tpsl": "sl"}}
        r = self._exchange_for(coin).order(coin, is_buy, size, limit_px, kind, reduce_only=True)
        if not isinstance(r, dict) or r.get("status") != "ok":
            raise OrderRejected(str(r.get("response", r) if isinstance(r, dict) else r))
        s = r["response"]["data"]["statuses"][0]
        if isinstance(s, dict) and "resting" in s:
            return int(s["resting"]["oid"])
        raise OrderRejected(str(s.get("error", s) if isinstance(s, dict) else s))

    def cancel_order(self, coin: str, oid: int) -> None:
        self._exchange_for(coin).cancel(coin, oid)  # "already gone" is an error status, not an exception: fine

    def open_order_ids(self, address: str) -> set[int]:
        return {int(o["oid"]) for o in self.info.frontend_open_orders(address)}


def _short(addr: str) -> str:
    return f"{addr[:6]}…{addr[-4:]}" if len(addr) > 12 else addr


def parse_positions(state: dict[str, Any]) -> dict[str, Position]:
    out = {}
    for ap in state.get("assetPositions", []):
        p = ap["position"]
        size = float(p["szi"])
        if size == 0:
            continue
        lev = p.get("leverage") or {}
        out[p["coin"]] = Position(p["coin"], size, int(lev.get("value", 1)), lev.get("type", "cross") == "cross")
    return out


def account_value(state: dict[str, Any]) -> float:
    return float(state["marginSummary"]["accountValue"])


def position_rows(state: dict[str, Any]) -> list[dict[str, Any]]:
    """Open positions with entry price and unrealized PnL, for status messages."""
    rows = []
    for ap in state.get("assetPositions", []):
        p = ap["position"]
        if float(p["szi"]) == 0:
            continue
        lev = p.get("leverage") or {}
        rows.append(
            {
                "coin": p["coin"],
                "size": float(p["szi"]),
                "entry": float(p.get("entryPx") or 0),
                "value": float(p.get("positionValue") or 0),
                "upnl": float(p.get("unrealizedPnl") or 0),
                "leverage": int(lev.get("value", 1)),
                "mode": lev.get("type", "cross"),
            }
        )
    return rows


@dataclass
class State:
    """Saved between runs so a restart behaves the same as continuing."""

    initialized: bool = False
    owned: set[str] = field(default_factory=set)  # coins whose position this bot manages
    ignored: dict[str, str] = field(default_factory=dict)  # coin -> "long"/"short" held by target at first start
    stopped: bool = False
    paused: bool = False
    start_ms: float = 0.0  # when this account was first copied; profit is counted from here
    start_equity: float = 0.0
    ref: dict[str, float] = field(default_factory=dict)  # coin -> target's size when our copy last matched it
    ref_multiplier: float = 0.0  # COPY_MULTIPLIER the refs belong to
    ref_equity: dict[str, float] = field(default_factory=dict)  # coin -> target's balance when ref was set
    hold: dict[str, float] = field(default_factory=dict)  # coin -> when we began waiting after a balance change
    stops: dict[str, dict[str, float]] = field(default_factory=dict)  # coin -> our stop order on the exchange
    flows_seen: float | None = None  # your net deposits that open copies already account for
    # coin -> [part of the full share we hold (0 to 1), target's size it belongs to]. No entry = full share. Copies
    # keep their size when your deposit or a bigger COPY_MULTIPLIER makes the full share bigger.
    share: dict[str, list[float]] = field(default_factory=dict)
    # After your account mode changed, deposits/withdrawals before `flows_from_ms` count as `flows_offset`
    # (read in the old mode, plus the change in how the balance is measured), and only later rows are read again.
    flows_offset: float = 0.0
    flows_from_ms: float = 0.0  # 0 = no mode change: read everything since start_ms
    target_low: bool = False  # the target fell under TARGET_MIN_BALANCE_USD: no new trades until /resume
    # coin -> [factor, target's size it belongs to]: money the target moved in or out since their last trade of
    # the coin, as new cash / old cash. It cancels that money out of our copy's size. No entry = 1.
    scale: dict[str, list[float]] = field(default_factory=dict)
    scale_cash: float = 0.0  # the target's cash at the last check; 0 = not read yet
    scale_te: float = 0.0  # ... and their whole balance
    told_cash: float = 0.0  # their balance without open profit/loss when we last said money moved

    @classmethod
    def load(cls, path: Path) -> State:
        if not path.exists():
            return cls()
        try:
            d = json.loads(path.read_text())
            if not isinstance(d, dict):
                raise ValueError("not a JSON object")
            return cls(
                bool(d.get("initialized")),
                set(d.get("owned", [])),
                dict(d.get("ignored", {})),
                bool(d.get("stopped")),
                bool(d.get("paused")),
                float(d.get("start_ms") or 0.0),
                float(d.get("start_equity") or 0.0),
                {str(c): float(v) for c, v in dict(d.get("ref") or {}).items()},
                float(d.get("ref_multiplier") or 0.0),
                {str(c): float(v) for c, v in dict(d.get("ref_equity") or {}).items()},
                {str(c): float(v) for c, v in dict(d.get("hold") or {}).items()},
                {str(c): {"oid": int(v["oid"]), "px": float(v["px"]), "size": float(v["size"])} for c, v in dict(d.get("stops") or {}).items()},
                None if d.get("flows_seen") is None else float(d["flows_seen"]),
                {str(c): [float(v[0]), float(v[1])] for c, v in dict(d.get("share") or {}).items()},
                flows_offset=float(d.get("flows_offset") or 0.0),
                flows_from_ms=float(d.get("flows_from_ms") or 0.0),
                target_low=bool(d.get("target_low")),
                scale={str(c): [float(v[0]), float(v[1])] for c, v in dict(d.get("scale") or {}).items()},
                scale_cash=float(d.get("scale_cash") or 0.0),
                scale_te=float(d.get("scale_te") or 0.0),
                told_cash=float(d.get("told_cash") or 0.0),
            )
        except (ValueError, TypeError, KeyError, IndexError) as e:  # bad JSON or UTF-8 (both ValueErrors), or values of the wrong type
            raise SystemExit(f"{path} is damaged ({e}). Check your positions in the app, then delete {path} to start fresh.") from None

    def save(self, path: Path) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        data = {
            "initialized": self.initialized,
            "owned": sorted(self.owned),
            "ignored": self.ignored,
            "stopped": self.stopped,
            "paused": self.paused,
            "start_ms": self.start_ms,
            "start_equity": self.start_equity,
            "ref": self.ref,
            "ref_multiplier": self.ref_multiplier,
            "ref_equity": self.ref_equity,
            "hold": self.hold,
            "stops": self.stops,
            "flows_seen": self.flows_seen,
            "share": self.share,
            "flows_offset": self.flows_offset,
            "flows_from_ms": self.flows_from_ms,
            "target_low": self.target_low,
            "scale": self.scale,
            "scale_cash": self.scale_cash,
            "scale_te": self.scale_te,
            "told_cash": self.told_cash,
        }
        with open(tmp, "w") as f:
            f.write(json.dumps(data, indent=2))
            f.flush()
            os.fsync(f.fileno())  # after a power cut the file must hold the new state or the old one, never nothing
        os.replace(tmp, path)


def _jumped(balance: float, before: float | None) -> bool:
    """The balance moved by more than MODE_SWITCH_MOVE since the last reading."""
    return before is not None and abs(balance - before) > MODE_SWITCH_MOVE * max(abs(before), 1.0)


def _upnl(state: dict[str, Any]) -> float:
    """Unrealized profit (+) or loss (-) of all open positions."""
    return sum(float((ap.get("position") or {}).get("unrealizedPnl") or 0.0) for ap in state.get("assetPositions", []))


def _side(size: float) -> str:
    return "long" if size > 0 else "short"


def _arrow(size: float) -> str:
    return "⬆️" if size > 0 else "⬇️"


def _fmt_date(ms: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(ms / 1000))


class CopyTrader:
    def __init__(self, cfg: Config, venue: Venue, state: State | None = None, notifier: Notifier | None = None, clock: Callable[[], float] = time.time):
        self.cfg = cfg
        self.venue = venue
        self.state = state if state is not None else State.load(cfg.state_file)
        self.notifier: Notifier = notifier or NullNotifier()
        self.clock = clock
        self.assets: dict[str, AssetInfo] = {}
        self._assets_at = 0.0
        self.sim: dict[str, Position] = {}  # dry-run position book
        # Set from the Telegram thread, read by the trading loop. Plain bools are safe to share;
        # only the trading loop writes the state file.
        self.paused = self.state.paused
        self.target_low = self.state.target_low  # cleared by /resume from Telegram
        self.close_all_requested = False
        self.plan_only = False  # --once: run every check, show the orders, send none, save nothing
        # Latest view of both accounts, replaced whole each cycle so readers never see half an update.
        self.snapshot: dict[str, Any] | None = None
        self.agent_valid_until: float | None = None  # ms; None = no expiry (main key) or dry run
        self._agent_checked_at = 0.0
        self._agent_warned: set[int] = set()
        self._prev_target: dict[str, Position] | None = None
        self._flows = 0.0  # money moved in (+) or out (-) since the start, so it is not counted as profit
        self._flows_at = 0.0
        self._flows_equity: float | None = None  # equity at the last good read of the flows; None = not known
        self._flows_known = False  # read at least once since the start
        self._flows_changed_at = -DEPOSIT_SETTLE_SECONDS  # when a re-read last found a new deposit or withdrawal
        self._paused_plan: tuple = ()
        self._below_stop = 0
        self._below_stop_at = 0.0
        self._below_since: float | None = None  # first reading under the stop level in this run of them
        self._below_suddenly = False  # ... and it came in one jump from well above (a late withdrawal row?)
        self._above_stop_equity: float | None = None  # last balance above the stop level
        self._above_stop_upnl = 0.0  # ... and the open trades' profit/loss then
        self._fresh_upnl = 0.0  # open trades' profit/loss at the last reading made for the stop-loss
        self._target_mode = ""  # the target's account mode, re-read now and then
        self._target_mode_at = 0.0
        self._my_mode = ""
        self._my_mode_at = 0.0
        self._my_equity_seen: float | None = None  # last balances read, to notice a jump (a mode switch?)
        self._target_equity_seen: float | None = None
        # Our last balance that did not jump from the one before: the old-mode balance when the mode changes.
        self._my_equity_steady: float | None = None
        self._my_recheck_at = self._target_recheck_at = -MODE_RECHECK_GAP  # last mode re-read caused by a jump
        self._last_target_equity = 0.0  # last reading we trusted
        self._low_target_at: float | None = None
        self._target_low_since: float | None = None
        self._scale_saved_cash = 0.0  # the target's cash in state.json's `scale_cash`
        self._missing: dict[str, float] = {}  # coin -> since when our copy is gone although we did not close it
        self._own_money: float | None = None  # our balance without deposits, at the last check where both agreed
        self._unsettled_at: float | None = None  # since when a deposit may be only half visible
        self._gap_logged: set[str] = set()
        self._news: dict[str, str] = {}  # coin -> what the target did, sent together with what we did
        self._stops_checked_at = 0.0
        self._stop_retry_at: dict[str, float] = {}
        self._cannot_size = False  # log 'cannot size trades' once, not every cycle
        # (coin, reduce_only) -> (until, last delay). Closing has its own pause, so a rejected open never delays a close.
        self._cooldown: dict[tuple[str, bool], tuple[float, float]] = {}
        self._last_problem: dict[str, str] = {}  # coin -> last problem text sent, to avoid repeats
        # Set by the live feed when the target trades: the loop checks right away instead of waiting.
        self.wake = threading.Event()
        self._last_step_at = 0.0

    def notify(self, text: str) -> None:
        prefix = "[DRY RUN] " if self.cfg.dry_run else ""
        try:
            self.notifier.send(prefix + text)
        except Exception:  # a broken notifier must never stop trading
            log.debug("notifier failed", exc_info=True)

    def _tell(self, coin: str, text: str) -> None:
        """Add to the message about the target's trade in this coin, or send on its own when there is none."""
        if coin in self._news:
            self._news[coin] += "\n" + text
        else:
            self.notify(text)

    def _flush_news(self) -> None:
        news, self._news = self._news, {}
        for text in news.values():
            self.notify(text)

    # ---- setup -------------------------------------------------------------

    def tradable(self) -> set[str]:
        # Filters are stored upper-case; coin names like "kPEPE" are mixed case.
        coins = set(self.assets)
        if self.cfg.coins_allow:
            coins = {c for c in coins if c.upper() in self.cfg.coins_allow}
        return {c for c in coins if c.upper() not in self.cfg.coins_block}

    def _refresh_assets(self, force: bool = False) -> None:
        now = self.clock()
        if force or now - self._assets_at > ASSET_REFRESH_SECONDS:
            self.assets = self.venue.assets()
            self._assets_at = now

    def start(self) -> None:
        """Checks before trading. Raises SystemExit(message) for problems the user must fix."""
        cfg = self.cfg
        if self.state.stopped:
            raise SystemExit(
                f"the bot stopped earlier because equity fell below STOP_EQUITY_USD. "
                f"Check your account, then delete {cfg.state_file} to start again."
            )
        self._refresh_assets(force=True)

        if cfg.account_address:
            role = self.venue.user_role(cfg.account_address)
            if role.get("role") == "agent":
                main = str((role.get("data") or {}).get("user", ""))
                raise SystemExit(
                    f"HL_ACCOUNT_ADDRESS {_short(cfg.account_address)} is an API wallet, not your main wallet. "
                    f"Set HL_ACCOUNT_ADDRESS={main} (your main wallet) in .env."
                )
            if cfg.dry_run and self._my_equity(self.venue.user_state(cfg.account_address), self.clock()) <= 0:
                spot = 0.0 if self._my_mode in UNIFIED_MODES else self.venue.spot_usdc(cfg.account_address)
                log.warning(
                    "your Perps balance is $0%s",
                    f"; ${spot:,.2f} USDC is in Spot: in the app use Transfer -> Spot to Perps" if spot > 0 else "",
                )

        if not cfg.dry_run:
            self._check_agent(at_start=True)
            equity = self._my_equity(self.venue.user_state(cfg.account_address), self.clock())
            if equity <= 0:
                spot = self.venue.spot_usdc(cfg.account_address)
                hint = (
                    f" You have ${spot:,.2f} USDC in Spot: in the app use Transfer -> Spot to Perps."
                    if spot > 0
                    else " Deposit USDC on app.hyperliquid.xyz, and check HL_ACCOUNT_ADDRESS is your main wallet address."
                )
                raise SystemExit(f"your Perps balance on {_short(cfg.account_address)} is $0.{hint}")
            self._read_flows(self.clock(), equity)
            level = self.stop_level()
            if level and equity < level:
                if not self.state.owned or self.plan_only:
                    raise SystemExit(
                        f"your equity ${equity:,.2f} is already below the stop-loss ${level:,.2f}. "
                        "Lower STOP_EQUITY_USD / STOP_LOSS_PCT in .env, or delete state.json to count from today's balance."
                    )
                # It fell while the bot was off and the bot holds positions: the stop-loss in the loop closes them.
                log.warning(
                    "equity $%.2f is below the stop-loss $%.2f: the stop-loss will close the bot's positions (%s)",
                    equity, level, ", ".join(sorted(self.state.owned)),
                )
            log.info("account %s equity $%.2f", _short(cfg.account_address), equity)

        if not self.state.initialized:
            target = parse_positions(self.venue.user_state(cfg.target_address))
            if not cfg.copy_existing:
                # A half answer would leave old trades out of the list and copy them: read twice, keep both.
                time.sleep(CONFIRM_PAUSE)
                target = {**parse_positions(self.venue.user_state(cfg.target_address)), **target}
                self.state.ignored = {c: _side(p.size) for c, p in target.items()}
                if self.state.ignored:
                    log.info(
                        "not copying positions the target already holds: %s "
                        "(they are copied once the target closes or flips them and trades again)",
                        ", ".join(f"{c} {s}" for c, s in sorted(self.state.ignored.items())),
                    )
            self.state.initialized = True
            self._save()

    def _check_agent(self, at_start: bool = False) -> None:
        """Make sure the API wallet is authorized for the account, and warn before it expires."""
        cfg = self.cfg
        self._agent_checked_at = self.clock()
        signer = self.venue.signer_address
        if signer is None or signer == cfg.account_address:
            self.agent_valid_until = None  # main wallet key: never expires
            return
        match = [a for a in self.venue.agents(cfg.account_address) if str(a.get("address", "")).lower() == signer]
        now_ms = self.clock() * 1000
        if not match or float(match[0].get("validUntil") or 0) <= now_ms:
            msg = (
                f"API wallet {_short(signer)} is not authorized for account {_short(cfg.account_address)}, or it has expired. "
                "Create a new one on app.hyperliquid.xyz -> More -> API, put its key in HL_SECRET_KEY, and restart. "
                "Also check HL_ACCOUNT_ADDRESS is your main wallet address."
            )
            if at_start:
                raise SystemExit(msg)
            self.agent_valid_until = 0
            self.notify("🔑 **ACTION NEEDED**\n" + msg)
            log.error(msg)
            return
        self.agent_valid_until = float(match[0]["validUntil"])
        days_left = (self.agent_valid_until - now_ms) / 86_400_000
        if at_start:
            log.info("API wallet %s valid until %s (%.0f days)", _short(signer), _fmt_date(self.agent_valid_until), days_left)
        for d in AGENT_WARN_DAYS:
            if days_left <= d and d not in self._agent_warned:
                self._agent_warned.update(x for x in AGENT_WARN_DAYS if x >= days_left)  # all passed ones: one message
                self.notify(
                    f"🔑 **Your API wallet expires in {max(days_left, 0):.1f} days** ({_fmt_date(self.agent_valid_until)})\n"
                    "Without it the bot cannot trade. Create a new one on app.hyperliquid.xyz -> More -> API, put the key in HL_SECRET_KEY in .env, and restart the bot."
                )
                break

    def _save(self) -> None:
        if not self.cfg.dry_run and not self.plan_only:
            self.state.save(self.cfg.state_file)

    # ---- one cycle ---------------------------------------------------------

    def step(self) -> list[Order]:
        cfg = self.cfg
        now = self.clock()
        self._refresh_assets()
        if not cfg.dry_run and now - self._agent_checked_at > AGENT_CHECK_SECONDS:
            self._check_agent()
        if (self.paused, self.target_low) != (self.state.paused, self.state.target_low):  # changed from Telegram: remember it across restarts
            self.state.paused, self.state.target_low = self.paused, self.target_low
            self._save()

        target_state = self.venue.user_state(cfg.target_address)
        mids = self.venue.mids()
        target = parse_positions(target_state)
        before = self._prev_target
        if any(c not in target and (before is None or c in before) for c in self.state.owned | set(self.state.ignored)):
            # Closing is final, and so is releasing an ignored coin (its old trade would be copied):
            # one empty or half answer from the exchange must not trigger either, so ask again.
            time.sleep(CONFIRM_PAUSE)
            target_state = self.venue.user_state(cfg.target_address)
            target = parse_positions(target_state)
        target_equity = self._target_equity(target_state, now)
        if any(c not in self.assets for c in target) and now - self._assets_at > 300:
            self._refresh_assets(force=True)  # the target trades a newly listed coin

        my_state: dict[str, Any] = {"assetPositions": []}
        if cfg.dry_run:
            mine = dict(self.sim)
            real_equity = cfg.capital_usd
            if cfg.account_address:
                real_equity = self._my_equity(self.venue.user_state(cfg.account_address), now) or cfg.capital_usd
        else:
            my_state = self.venue.user_state(cfg.account_address)
            mine = parse_positions(my_state)
            real_equity = self._my_equity(my_state, now)
        if not self.state.start_ms and real_equity > 0:
            self.state.start_ms, self.state.start_equity = now * 1000, real_equity
            self._save()
        if now - self._flows_at > FLOWS_REFRESH_SECONDS or (self._flows_stale(real_equity) and now - self._flows_at >= FLOWS_MIN_GAP):
            self._read_flows(now, real_equity)

        if self.close_all_requested:
            self.close_all_requested = False
            self.paused = self.state.paused = True
            self._save()
            closing = self.state.owned & set(mine)
            self._close_owned(mine, mids, "close-all command")
            self._report_leftovers("Close all")
            # You wanted out: /resume must not buy the same trades back.
            waiting = sorted(c for c in closing if c in target)
            for c in waiting:
                self.state.ignored[c] = _side(target[c].size)
            for c in closing:
                self._forget_sync(c)
            if not cfg.dry_run:
                try:
                    left_state = self.venue.user_state(cfg.account_address)
                    self.state.owned &= set(parse_positions(left_state))
                    self._sync_stops(left_state, mids, real_equity, now)
                except Exception as e:
                    log.warning("after close-all: could not re-read the account (%s)", type(e).__name__)
            self._save()
            note = f"\nIt will not reopen {', '.join(waiting)}. It waits for the trader's next new trade there." if waiting else ""
            self.notify("⏸ **Bot is PAUSED**\nTap ▶️ Resume to copy again." + note)
            return []

        level = self.stop_level()
        if level and not cfg.dry_run and real_equity < level:
            counts = self._below_stop == 0 or now - self._below_stop_at >= STOP_CONFIRM_GAP
            if counts:
                # Closing everything is final: count only a reading made from scratch (account mode included),
                # with deposits and withdrawals read again too (a withdrawal also lowers the balance).
                real_equity = self._fresh_my_equity(now)
                self._read_flows(now, real_equity)
                level = self.stop_level()
            if not level or real_equity >= level:
                log.warning("balance read again is $%.2f, above the stop-loss: skipping this check", real_equity)
                self._below_stop, self._below_since = 0, None
                return []
            if self._below_since is None:
                self._below_since = now
                last, drop = self._above_stop_equity, 0.0
                if last is not None:
                    drop = last - real_equity
                    lost = self._above_stop_upnl - self._fresh_upnl  # what the open trades lost meanwhile
                # Money that left in one jump while the trades did not lose it: a withdrawal not in the ledger yet.
                self._below_suddenly = last is not None and drop > MODE_SWITCH_MOVE * last and drop - lost > drop / 2
            # A deposit or withdrawal can show in the balance and in the ledger at different moments, which
            # moves the balance or the level for a short time: wait for the two to agree before counting.
            moving = now - self._flows_changed_at < DEPOSIT_SETTLE_SECONDS or (
                self._below_suddenly and now - self._below_since < DEPOSIT_SETTLE_SECONDS
            )
            if moving:
                log.warning(
                    "equity $%.2f below the stop-loss $%.2f just after a sudden move or a deposit/withdrawal: "
                    "waiting up to %.0fs for the ledger and the balance to agree", real_equity, level, DEPOSIT_SETTLE_SECONDS,
                )
                return []
            if counts:
                self._below_stop += 1
                self._below_stop_at = now
            if self._below_stop >= STOP_CONFIRMATIONS:
                self._emergency_stop(real_equity, mine, mids)
            log.warning("equity $%.2f below the stop-loss $%.2f; confirming on a check at least %.0fs later", real_equity, level, STOP_CONFIRM_GAP)
            return []
        self._below_stop, self._below_since, self._above_stop_equity = 0, None, real_equity
        self._above_stop_upnl = _upnl(my_state)

        # Release ignored coins once the target has closed or flipped them (a close was read twice, see above).
        for coin, side in list(self.state.ignored.items()):
            p = target.get(coin)
            if p is None or _side(p.size) != side:
                del self.state.ignored[coin]
                log.info("%s: target %s its old position, copying this coin from now on", coin, "closed" if p is None else "flipped")
                self._save()

        unsure = self._check_vanished(target, mine) if not cfg.dry_run else set()

        # A $0 reading must not size trades from COPY_CAPITAL_USD instead of the real balance.
        equity = min(cfg.capital_usd, real_equity) if cfg.capital_usd > 0 else real_equity
        ratio = copy_ratio(equity, target_equity, cfg.multiplier)
        self._follow_target_balance(target, mine, target_equity, target_equity - _upnl(target_state), ratio)
        self._apply_new_multiplier(target, mine, ratio)  # first: your deposit below may clear the refs it reads
        settling = self._apply_own_flows(target, mine, ratio, real_equity, now)
        self._follow_shares(target)

        tradable = self.tradable()
        # Positions the bot did not open (yours) are left alone, even in a coin the target trades.
        yours = {c for c in mine if c not in self.state.owned}
        want: dict[str, float] = {}
        orders: list[Order] = []
        if ratio > 0:
            want = desired_positions(
                self._at_share(target), ratio, mids, equity, cfg.max_total_leverage, cfg.max_coin_notional, tradable, set(self.state.ignored) | yours,
                min_usd=cfg.min_order_usd if cfg.copy_small_at_minimum else 0.0,
                sz_decimals={c: a.sz_decimals for c, a in self.assets.items()},
            )
            managed = (set(want) | self.state.owned) & tradable
            orders = plan_orders(want, mine, managed, mids, self.assets, cfg.min_order_usd, cfg.rebalance_threshold)
            if self._cannot_size:
                self._cannot_size = False
                log.info("equity is back (%.2f): sizing trades again", equity)
        else:
            # Nothing can be sized (an equity reads $0), but copies of coins the target has closed
            # are still closed: that needs no ratio.
            closed = {c for c in self.state.owned & tradable if c not in target or (c in mine and (mine[c].size > 0) != (target[c].size > 0))}
            orders = plan_orders({}, mine, closed, mids, self.assets, cfg.min_order_usd, cfg.rebalance_threshold)
            if not self._cannot_size:
                self._cannot_size = True
                log.warning("cannot size trades: my equity %.2f, target equity %.2f (logged once until it changes)", equity, target_equity)
        orders = [o for o in orders if o.coin not in unsure]
        orders = self._guard_low_target(orders, target_equity, now)
        if not cfg.dry_run:
            orders = self._cap_margin(orders, target, mine, my_state, mids, real_equity)
        orders = self._hold_balance_changes(orders, want, target, mine, mids, equity, target_equity, now)
        if settling:  # after the bookkeeping above, so a delayed add is not taken as copied
            orders = [o for o in orders if o.reason != "increase"]
        orders = self._guard_target_min_balance(orders, target_equity, now)  # also after it, for the same reason
        self._forget_old_trades(target)
        self._report_target_changes(target, mids, ratio, want, tradable, yours)
        for c in sorted((yours & set(target) & tradable) - set(self.state.ignored)):
            text = f"{c}: you hold a position the bot did not open, so it is NOT copying the target's {c} trades. Close yours in the app if you want the bot to copy {c}."
            if self._last_problem.get(c) != "yours":
                log.warning(text)
            self._problem(c, "yours", f"✋ **{c}: not copied**\nYou hold {c} yourself, and the bot did not open it. Close yours in the app if you want the bot to copy {c}.")

        profit = None  # not known while deposits/withdrawals do not explain the balance: a deposit is never shown as profit
        if self.state.start_equity and (not cfg.account_address or not self._flows_stale(real_equity)):
            profit = real_equity - self.state.start_equity - self._flows
        self.snapshot = {
            "time": now,
            "dry_run": cfg.dry_run,
            "paused": self.paused,
            "my_equity": real_equity,
            "my_free": None if cfg.dry_run else self._free(cfg.account_address, self._my_mode, my_state, real_equity),
            "target_free": self._free(cfg.target_address, self._target_mode, target_state, target_equity),
            "start_equity": self.state.start_equity,
            "net_deposits": self._flows,
            "profit": profit,
            "target_equity": target_equity,
            "ratio": ratio,
            "mine": position_rows(my_state)
            if not cfg.dry_run
            else [
                {"coin": p.coin, "size": p.size, "entry": 0.0, "value": abs(p.size) * mids.get(p.coin, 0), "upnl": 0.0, "leverage": p.leverage, "mode": "cross" if p.is_cross else "isolated"}
                for p in mine.values()
            ],
            "target": position_rows(target_state),
            "ignored": dict(self.state.ignored),
            "hold": dict(self.state.hold),
            "share": {c: (self.state.share[c][0] if c in self.state.share else 1.0) * self._scale(c) for c in set(self.state.share) | set(self.state.scale)},
            "stops": {c: s["px"] for c, s in self.state.stops.items()},
            "agent_valid_until": self.agent_valid_until,
            "cooldown": {c: until - now for (c, _ro), (until, _) in self._cooldown.items() if until > now},
        }

        if self.plan_only or self.paused:
            self._flush_news()
        if self.plan_only:
            for o in orders:
                log.info("CHECK ONLY, would send: %s", self._describe(o, mids[o.coin]))
            if not orders:
                log.info("CHECK ONLY: nothing to do right now (your positions already match)")
            return orders
        if self.paused:
            # Sizes move a little on every check with both balances; only a different plan is worth a new message.
            plan = tuple((o.coin, o.is_buy, o.reason) for o in orders)
            if orders and plan != self._paused_plan:
                lines = [f"• {self._plain(o, mids[o.coin])}" for o in orders]
                self.notify("⏸ **PAUSED: these trades were NOT sent**\n" + "\n".join(lines))
            self._paused_plan = plan
            self._sync_stops(my_state, mids, real_equity, now)  # paused or not, open positions stay protected
            return []
        self._paused_plan = ()

        sent = []
        failed: list[Exception] = []
        not_closed: set[str] = set()  # coins whose flip close did not go through this time
        try:
            for o in orders:
                until, _ = self._cooldown.get((o.coin, o.reduce_only), (0.0, 0.0))
                if o.coin in not_closed and not o.reduce_only:
                    continue  # the other side opens only once the old one is closed, or it would just net them
                if until > now:
                    if o.reduce_only:
                        not_closed.add(o.coin)
                    continue  # rejected recently: wait before trying this again
                try:
                    done = self._execute(o, target.get(o.coin), mine.get(o.coin), mids[o.coin])
                except Exception as e:
                    # A timeout or an SDK error in one coin must not hold back the others (closes included).
                    # The order may still have gone through: the next check reads the account again.
                    log.warning("order %s %s failed: %s: %s", o.coin, o.reason, type(e).__name__, e)
                    failed.append(e)
                    done = False
                sent.append(o)
                if not done and o.reduce_only:
                    not_closed.add(o.coin)
                if done:
                    if o.coin in target and o.reason in ("open", "increase", "reduce"):
                        self.state.ref[o.coin] = target[o.coin].size
                        self.state.ref_equity[o.coin] = target_equity
                        self._end_hold(o.coin)
                    else:
                        self._forget_sync(o.coin)
                    self._save()
        finally:  # what the target did must reach you even when our order fails
            self._flush_news()

        # Forget coins we no longer hold and no longer want.
        if not cfg.dry_run and sent:
            my_state = self.venue.user_state(cfg.account_address)
            mine = parse_positions(my_state)
        held = set(self.sim) if cfg.dry_run else set(mine)
        gone = {c for c in self.state.owned if c not in held and c not in want}
        if gone:
            self.state.owned -= gone
            for c in gone:
                self._forget_sync(c)
            self._save()
        self._sync_stops(my_state, mids, real_equity, now)
        if failed:
            raise failed[0]  # the main loop retries with its backoff and reports it
        return sent

    # ---- actions -----------------------------------------------------------

    def _forget_old_trades(self, target: dict[str, Position]) -> None:
        """When the target opens, closes or flips a coin, that is a new trade: an old back-off, or an
        old "already told you", for that coin must not carry over to it."""
        prev = self._prev_target
        if prev is None:
            return
        for c in set(prev) | set(target):
            a, b = prev.get(c), target.get(c)
            if (a is None) != (b is None) or (a is not None and b is not None and (a.size > 0) != (b.size > 0)):
                for key in [k for k in self._cooldown if k[0] == c]:
                    del self._cooldown[key]
                if self._last_problem.get(c) != "yours":
                    self._last_problem.pop(c, None)

    def _free(self, addr: str, mode: str, state: dict[str, Any], equity: float) -> float:
        """Money not held by open trades or waiting orders."""
        hold = self.venue.spot_hold.get(addr, 0.0)  # read with the balance this check
        if mode in UNIFIED_MODES:
            return max(equity - hold, 0.0)  # Spot USDC "hold" covers perp margin and orders
        perps = account_value(state)
        if "withdrawable" in state:  # Hyperliquid's own figure: what margin and resting orders leave
            free = float(state["withdrawable"] or 0)
        else:
            free = perps - float((state.get("marginSummary") or {}).get("totalMarginUsed") or 0)
        spot = equity - perps  # Spot USDC, when it is counted in the balance (TARGET_INCLUDE_SPOT)
        return max(free + (max(spot - hold, 0.0) if spot > 0 else 0.0), 0.0)

    def _target_equity(self, target_state: dict[str, Any], now: float) -> float:
        """All the money the target trades with, whatever their account mode."""
        addr = self.cfg.target_address

        def read(state: dict[str, Any]) -> float:
            if self._target_mode in UNIFIED_MODES:
                return self.venue.spot_usdc(addr)  # already includes positions and their PnL
            equity = account_value(state)
            if self.cfg.target_include_spot:
                # Some traders keep most of their money as USDC in Spot. Counting only Perps would make
                # them look far more leveraged than they are, and make our copies too big.
                equity += self.venue.spot_usdc(addr)
            return equity

        equity = self._mode_checked(
            "target", addr, target_state, now, read, self._target_equity_seen,
        )
        self._target_equity_seen = equity
        return equity

    def _my_equity(self, my_state: dict[str, Any], now: float) -> float:
        """Our own balance, also right if this account is switched to or from unified mode."""
        addr = self.cfg.account_address

        seen = self._my_equity_seen
        equity = self._mode_checked("my", addr, my_state, now, self._my_mode_value, seen)
        if not _jumped(equity, seen):
            self._my_equity_steady = equity
        self._my_equity_seen = equity
        return equity

    def _mode_checked(self, who: str, addr: str, state: dict[str, Any], now: float, read, seen: float | None) -> float:
        """Read a balance with the right account mode. The mode is remembered for ACCOUNT_MODE_SECONDS, but a
        switch moves the money between Perps and Spot at once: with the old mode the balance would read far
        too low (selling copies, even firing the stop-loss) or too high. So a jump in the balance re-reads
        the mode first, at most once per MODE_RECHECK_GAP, and once more on the next check in case the
        first answer came from a node that had not seen the switch yet."""
        mode_at = f"_{who}_mode_at"
        due = not getattr(self, f"_{who}_mode") or now - getattr(self, mode_at) > ACCOUNT_MODE_SECONDS
        equity = None
        if not due:
            equity = read(state)
            recheck_at = f"_{who}_recheck_at"
            if _jumped(equity, seen) and now - getattr(self, recheck_at) >= MODE_RECHECK_GAP:
                setattr(self, recheck_at, now)
                due = True
        changed = False
        if due:
            changed = self._read_mode(who, addr, now)
            if changed:
                # The state above may be from before the switch: read it again, so both numbers are from after.
                state = self.venue.user_state(addr)
                equity = None
            elif equity is not None:
                setattr(self, mode_at, 0.0)  # the same mode after a jump: ask once more on the next check
        if equity is None:
            equity = read(state)
        if changed and who == "my":
            self._my_mode_switched(self._my_equity_steady, equity, now)
        return equity

    def _read_mode(self, who: str, addr: str, now: float) -> bool:
        """Re-read an account mode. True if it changed. If the exchange does not answer, the remembered mode
        is kept and asked again after MODE_RECHECK_GAP; only the very first reading must succeed."""
        old = getattr(self, f"_{who}_mode")
        try:
            mode = self.venue.abstraction(addr)
        except Exception as e:
            if not old:
                raise
            log.warning("could not read the %s account mode (%s); keeping %s", "target's" if who == "target" else "your", type(e).__name__, old)
            setattr(self, f"_{who}_mode_at", now - ACCOUNT_MODE_SECONDS + MODE_RECHECK_GAP)
            return False
        setattr(self, f"_{who}_mode", mode)
        setattr(self, f"_{who}_mode_at", now)
        if mode == old:
            return False
        pm = " In portfolio margin mode the bot counts only USDC, not other Spot coins, so the balance may look wrong." if mode == "portfolioMargin" else ""
        if who == "target":
            log.info("target account mode: %s", mode)
            if old:
                self.notify(f"ℹ️ **The trader's Hyperliquid account mode changed**\n{old} → {mode}. The bot adapts.{pm}")
        elif old:
            self._flows_at = 0.0  # deposits and withdrawals count differently in the new mode: read them again
            log.warning("your account mode changed: %s -> %s", old, mode)
            self.notify(f"ℹ️ **Your Hyperliquid account mode changed**\n{old} → {mode}. The bot adapts. Please check that 💰 Status shows the right balance.{pm}")
        elif pm:
            self.notify(f"⚠️ **Your account is in portfolio margin mode**\n{pm.strip()}")
        return bool(old)

    def _fresh_my_equity(self, now: float) -> float:
        """Our balance read again from scratch (mode, account, Spot): a reading that counts toward the
        stop-loss must not rest on a remembered mode or on numbers from before a switch."""
        addr = self.cfg.account_address
        changed = self._read_mode("my", addr, now)
        self._my_recheck_at = now
        state = self.venue.user_state(addr)
        self._fresh_upnl = _upnl(state)
        equity = self._my_mode_value(state)
        if changed:
            self._my_mode_switched(self._my_equity_steady, equity, now)
        elif not _jumped(equity, self._my_equity_seen):
            self._my_equity_steady = equity
        self._my_equity_seen = equity
        return equity

    def _my_mode_switched(self, before: float | None, after: float, now: float) -> None:
        """Your account mode changed. Deposits and withdrawals are counted differently in the new mode (your own
        Spot<->Perps moves stop or start counting), and the balance is measured differently (only USDC in
        unified mode, only Perps in default mode). Neither is a profit, a loss or new money, so keep what was
        counted so far, add the change in measurement, and read only new ledger rows in the new mode."""
        st = self.state
        if not st.start_ms:
            return
        if before is None or not self._flows_known:
            log.warning("account mode changed before deposits/withdrawals were read: the profit and the %% stop-loss may be off")
            return
        moved = after - before
        st.flows_offset, st.flows_from_ms = self._flows + moved, now * 1000
        self._flows, self._flows_at, self._flows_equity = st.flows_offset, now, after
        self._my_equity_steady = after
        if st.flows_seen is not None:
            st.flows_seen += moved  # not your deposit or withdrawal: open copies keep their size
        log.warning("account mode switch: the balance reads $%.2f instead of $%.2f; deposits counted so far set to $%.2f", after, before, st.flows_offset)
        self._save()

    def _my_mode_value(self, state: dict[str, Any]) -> float:
        return self.venue.spot_usdc(self.cfg.account_address) if self._my_mode in UNIFIED_MODES else account_value(state)

    def _open_leverage(self, coin: str, tpos: Position) -> int:
        return max(1, min(math.ceil(tpos.leverage * max(self.cfg.multiplier, 1.0)), self.cfg.max_coin_leverage, self.assets[coin].max_leverage))

    # ---- guards: cases where doing nothing is safer than trading ---------------

    def _end_hold(self, coin: str) -> None:
        self.state.hold.pop(coin, None)
        self._gap_logged.discard(coin)

    def _forget_sync(self, coin: str) -> None:
        self.state.ref.pop(coin, None)
        self.state.ref_equity.pop(coin, None)
        self.state.share.pop(coin, None)
        self.state.scale.pop(coin, None)
        self._end_hold(coin)

    def _apply_own_flows(
        self, target: dict[str, Position], mine: dict[str, Position], ratio: float, equity: float, now: float,
    ) -> bool:
        """YOUR deposit must not make open copies bigger: that would buy into an old trade late. Remember what part
        of the full share each copy is, and use the new money only for what the target trades from now on.
        Your withdrawal does make copies smaller at once, if they are above their share of what is left.
        Returns True while a deposit may be only half visible: do not make copies bigger yet."""
        st = self.state
        if not (self.cfg.account_address and st.start_ms):
            return False
        stale = self._flows_stale(equity)
        if st.flows_seen is None and not stale:
            st.flows_seen = self._flows
            self._save()
        moved = 0.0 if st.flows_seen is None else self._flows - st.flows_seen
        is_new = abs(moved) > max(1.0, FLOWS_JUMP * abs(equity))
        own = equity - self._flows
        jump = 0.0 if self._own_money is None else own - self._own_money
        # Either the ledger has a deposit the balance does not show yet, or the balance jumped up and the ledger is late.
        half_seen = abs(jump) > abs(moved) / 2 if is_new else jump > BALANCE_MOVED * abs(self._own_money or 0.0)
        if stale or half_seen:
            if self._unsettled_at is None:
                self._unsettled_at = now
            if now - self._unsettled_at < DEPOSIT_SETTLE_SECONDS:
                return True
            if stale:
                return False  # the ledger cannot be read: keep copying
        self._unsettled_at = None
        if not is_new:
            self._own_money = own
            return False
        if ratio <= 0:
            return False  # cannot size now: handle it on a later check
        self._own_money, st.flows_seen = own, self._flows
        self._keep_open_copies(target, mine, ratio, shrink=moved < 0)
        if moved < 0:  # match the smaller balance now, do not wait as for the target's withdrawals
            st.ref.clear()
            st.ref_equity.clear()
            st.hold.clear()
            self._gap_logged.clear()
        self._save()
        log.info("you %s $%.2f; copies kept at part of their full share: %s", "added" if moved > 0 else "took out", abs(moved),
                 {c: round(v[0], 3) for c, v in st.share.items()} or "none")
        if moved > 0 and not self.plan_only:
            self.notify(f"💵 **You added ${moved:,.2f}**\nYour open trades stay the same size. The new money is used for what the trader opens or adds from now on.")
        return False

    def _keep_open_copies(self, target: dict[str, Position], mine: dict[str, Position], ratio: float, shrink: bool) -> None:
        """Open copies keep their size: remember what part of the full share each one is. With `shrink` (you took
        money out, or lowered COPY_MULTIPLIER) a copy above its full share gets no entry, so it is made smaller at once."""
        st = self.state
        for c in st.owned & set(mine) & set(target):
            size, t = mine[c].size, target[c].size
            if (size > 0) != (t > 0):
                continue
            base = st.ref.get(c, t)  # the target's size our copy belongs to: what they added since is new
            if (base > 0) != (t > 0):
                base = t
            part = size / (base * ratio * self._scale(c))  # against the full share at the target's old balance
            if part < 1 or not shrink:
                st.share[c] = [part, base]
            else:
                st.share.pop(c, None)

    def _apply_new_multiplier(self, target: dict[str, Position], mine: dict[str, Position], ratio: float) -> None:
        """A bigger COPY_MULTIPLIER is used for what the target opens or adds from now on: buying more of an
        open trade now would enter it late, at today's price. A smaller one makes open copies smaller at once."""
        st = self.state
        old = st.ref_multiplier
        if not old or old == self.cfg.multiplier or ratio <= 0:
            return  # first start, no change, or nothing can be sized yet: try again on the next check
        self._keep_open_copies(target, mine, ratio, shrink=self.cfg.multiplier < old)
        # A ref says our copy matches the target at that size. Only the copies with a part still do; the others
        # change size now, and a ref left for them would hold that as a balance change for 24 hours.
        st.ref = {c: base for c, (_part, base) in st.share.items()}
        st.ref_equity.clear()
        st.hold.clear()
        st.ref_multiplier = self.cfg.multiplier
        self._save()
        log.info("COPY_MULTIPLIER %.2f -> %.2f; copies kept at part of their full share: %s", old, self.cfg.multiplier,
                 {c: round(v[0], 3) for c, v in self.state.share.items()} or "none")
        if self.plan_only:
            return
        text = f"📏 **Copy size changed: {old:g} → {self.cfg.multiplier:g}**"
        if st.owned & set(mine):
            text += ("\nYour open trades stay the same size. The new size is used for what the trader opens or adds from now on."
                     if self.cfg.multiplier > old else "\nYour open trades are made smaller now, to the new size.")
        self.notify(text)

    def _follow_target_balance(
        self, target: dict[str, Position], mine: dict[str, Position], target_equity: float, target_cash: float, ratio: float,
    ) -> None:
        """Money the target puts in or takes out without a trade must not resize our copies: until they trade a
        coin again, its copy keeps its size, and their next trade there is copied at the new balance, not as a jump.
        Measured on their cash, the balance without open profit or loss: a price move changes their balance and
        ours by the same share, and the ratio of the two already keeps the copy right."""
        st = self.state
        if target_cash <= 0 or target_equity <= 0:
            return  # cannot be read: keep the last one
        prev, prev_te, before = st.scale_cash, st.scale_te, self._prev_target
        if prev <= 0 or prev_te <= 0:
            # First check: today's sizes are where we start, also a copy still waiting from before this version.
            st.scale_cash = st.told_cash = target_cash
            st.scale_te = target_equity
            if ratio > 0:
                for c in st.owned & set(mine) & set(target):
                    t, size = target[c].size, mine[c].size
                    part = st.share[c][0] if c in st.share else 1.0
                    if (t > 0) == (size > 0):
                        st.scale[c] = [size / (t * ratio * part), t]
            self._save()
            return
        if before is not None and {c: p.size for c, p in before.items()} != {c: p.size for c, p in target.items()}:
            # A trade moves its profit or loss from open into cash, so here the money moved is the change of the
            # whole balance: prices hardly move between two checks.
            moved = target_equity - prev_te
            if abs(moved) < EQUITY_DROP * prev_te:
                k = (prev + moved) / prev
                st.told_cash += target_cash - prev - moved  # the trade's profit is not money put in
            else:
                k = target_cash / prev  # a jump this big is money moved, or a bad reading the next check undoes
        else:
            k = target_cash / prev
        st.scale_cash, st.scale_te = target_cash, target_equity
        held = st.owned & set(mine) & set(target)
        # Our copies, and coins we skipped (too small) that are tracked already: a withdrawal must not make those big
        # enough to open late. Right after a restart we do not know what they held before, so only our copies.
        coins = held | ((set(st.scale) | set(st.share)) & set(target)) if before is not None else held
        if before is not None and abs(k - 1) < EQUITY_DROP:
            # Start tracking a skipped coin only on a calm check: one opened while their balance read wrong would
            # get the correction of that reading without ever having had the reading.
            for c in set(target) - set(st.ignored) - set(mine) - set(st.scale) - set(st.share):
                if c in before:
                    st.scale[c] = [1.0, before[c].size]
                    coins.add(c)
        if k == 1:
            return
        for c in coins - set(st.ignored):
            if before is not None and c not in before:
                continue  # opened since the last check: sized at their new balance
            entry = st.scale.get(c) or st.share.get(c)
            if entry:
                base = entry[1]
            else:
                base = before[c].size if before and c in before else st.ref.get(c, target[c].size)
            if base == 0 or (base > 0) != (target[c].size > 0):
                continue
            st.scale[c] = [self._scale(c) * k, base]
        self._report_balance_change(target_cash)
        if abs(target_cash / self._scale_saved_cash - 1) > 0.001 if self._scale_saved_cash else True:
            self._scale_saved_cash = target_cash  # factors and cash are saved together, so a restart stays right
            self._save()

    def _report_balance_change(self, target_cash: float) -> None:
        """Tell when the target put money in or took it out: their balance without open trades' profit or loss
        moved by BALANCE_MOVED since we last told. Price swings alone never send this."""
        st = self.state
        base = st.told_cash
        if base <= 0 or abs(target_cash / base - 1) < BALANCE_MOVED:
            return
        st.told_cash = target_cash
        what = "took money out" if target_cash < base else "added money"
        log.info("the target %s: $%.0f -> $%.0f, without trading; copies keep their size", what, base, target_cash)
        if not self.plan_only:
            self.notify(f"💸 **The trader {what}**\n${base:,.0f} → ${target_cash:,.0f}, without trading.\n\n"
                        "Your open trades stay the same size until the trader trades them again. "
                        "Then only their change is copied.")

    def _scale(self, coin: str) -> float:
        return self.state.scale[coin][0] if coin in self.state.scale else 1.0

    def _follow_shares(self, target: dict[str, Position]) -> None:
        """What the target adds is copied at the full share and their current balance; what they sell makes our
        copy smaller by the same part."""
        st, changed = self.state, False
        for c in set(st.share) | set(st.scale):
            part, base = st.share.get(c) or [1.0, st.scale[c][1]]
            factor = self._scale(c)
            t = target[c].size if c in target else 0.0
            if t == base:
                continue
            changed = True
            if t == 0 or (t > 0) != (base > 0):
                st.share.pop(c, None)  # closed or turned around: the next trade uses the full balance
                st.scale.pop(c, None)
                continue
            if abs(t) > abs(base):
                added = abs(t) - abs(base)
                held = part * factor * abs(base)  # what our copy stands for, in the target's units
                part = (part * abs(base) + added) / abs(t)
                factor = (held + added) / (part * abs(t))
            if c in st.share:
                st.share[c] = [part, t]
            if c in st.scale:
                st.scale[c] = [factor, t]
        if changed:
            self._save()

    def _at_share(self, target: dict[str, Position]) -> dict[str, Position]:
        share = self.state.share
        return {c: replace(p, size=p.size * (share[c][0] if c in share else 1.0) * self._scale(c)) for c, p in target.items()}

    def _check_vanished(self, target: dict[str, Position], mine: dict[str, Position]) -> set[str]:
        """Our copy is gone although the bot did not close it: the stop order on the exchange fired, it was
        liquidated, or you closed it by hand. Buying it back would repeat the loss, so wait for a new trade.
        Returns coins we are not sure about yet (no orders for them)."""
        unsure = set()
        for c, ref in list(self.state.ref.items()):
            t = target.get(c)
            if c in mine or t is None or (t.size > 0) != (ref > 0):
                self._missing.pop(c, None)
                continue
            unsure.add(c)
            if self.clock() - self._missing.setdefault(c, self.clock()) < VANISHED_SECONDS:
                continue  # right after a fill the account can be read a moment too early
            self._missing.pop(c)
            self._forget_sync(c)
            self.state.owned.discard(c)
            self.state.ignored[c] = _side(t.size)
            self._save()
            text = (f"{c}: your copy was closed, but not by the bot (stop order, liquidation, or closed by hand). "
                    f"The target still holds theirs. The bot will NOT reopen it; it waits for the target's next new {c} trade.")
            log.warning(text)
            self.notify(f"⚠️ **Your {c} trade was closed, but not by the bot**\n"
                        "Possible reasons: the stop order, a liquidation, or you closed it in the app.\n\n"
                        f"The trader still holds theirs. The bot will NOT reopen yours. It waits for their next new {c} trade.")
        return unsure

    def _guard_low_target(self, orders: list[Order], target_equity: float, now: float) -> list[Order]:
        """A sudden far lower target balance makes every copy bigger. Believe it only on a second reading."""
        last = self._last_target_equity
        if last > 0 and target_equity < EQUITY_DROP * last:
            if self._low_target_at is None:
                self._low_target_at = now
            if now - self._low_target_at < STOP_CONFIRM_GAP:
                return [o for o in orders if o.reduce_only]
        self._last_target_equity, self._low_target_at = target_equity, None
        return orders

    def _guard_target_min_balance(self, orders: list[Order], target_equity: float, now: float) -> list[Order]:
        """Under TARGET_MIN_BALANCE_USD the target may be gambling with what is left: their closes and sells
        are still copied, but nothing is opened or added. After a minute under it, this lasts until /resume."""
        floor = self.cfg.target_min_balance_usd
        if floor <= 0:
            return orders
        if target_equity >= floor:
            self._target_low_since = None
        else:
            if self._target_low_since is None:
                self._target_low_since = now
            if not self.target_low and now - self._target_low_since >= TARGET_LOW_CONFIRM:
                self.target_low = self.state.target_low = True
                self._save()
                log.warning("target balance %.0f is under TARGET_MIN_BALANCE_USD %.0f: no new trades until /resume", target_equity, floor)
                self.notify(f"🛑 **New trades STOPPED**\nThe trader's balance is ${target_equity:,.0f}, under your limit of ${floor:,.0f}.\n\n"
                            "The bot opens and adds nothing now. It still closes and sells when the trader does, "
                            "and your stop-loss stays active.\n\nTap ▶️ Resume to copy new trades again.")
        if self._new_trades_stopped():
            return [o for o in orders if o.reduce_only]
        return orders

    def _new_trades_stopped(self) -> bool:
        """Latched, or the target's balance is under TARGET_MIN_BALANCE_USD right now and may latch."""
        return self.target_low or self._target_low_since is not None

    def _cap_margin(
        self, orders: list[Order], target: dict[str, Position], mine: dict[str, Position],
        my_state: dict[str, Any], mids: dict[str, float], equity: float,
    ) -> list[Order]:
        """Never put more than MAX_MARGIN_PCT of the balance into positions, whatever leverage the target uses."""
        if self.cfg.max_margin_pct <= 0:
            return orders
        budget = self.cfg.max_margin_pct * equity - float((my_state.get("marginSummary") or {}).get("totalMarginUsed") or 0)
        out: list[Order] = []
        for o in orders:
            px, pos = mids[o.coin], mine.get(o.coin)
            if o.reduce_only:
                if pos is not None:
                    budget += o.size * px / max(pos.leverage, 1)
                out.append(o)
                continue
            lev = self._open_leverage(o.coin, target[o.coin]) if o.reason == "open" or pos is None else max(pos.leverage, 1)
            size = min(o.size, round_size(max(budget, 0.0) * lev / px, self.assets[o.coin].sz_decimals))
            if size < o.size:
                text = f"{o.coin}: the target uses more than your limit allows. Copy kept smaller, so at most {self.cfg.max_margin_pct:.0%} of your balance is in use."
                if self._last_problem.get(o.coin) != "margin-cap":
                    log.info(text)
                self._problem(o.coin, "margin-cap", f"🧢 **{o.coin}: your trade is kept smaller**\nThe trader uses more than your limit allows. At most {self.cfg.max_margin_pct:.0%} of your balance is put into trades.")
            if size * px < self.cfg.min_order_usd:
                continue
            budget -= size * px / lev
            out.append(Order(o.coin, o.is_buy, size, o.reduce_only, o.reason))
        return out

    def _hold_balance_changes(
        self, orders: list[Order], want: dict[str, float], target: dict[str, Position],
        mine: dict[str, Position], mids: dict[str, float], equity: float,
        target_equity: float, now: float,
    ) -> list[Order]:
        """A copy off its share without the target trading (your balance moved, or small changes were skipped)
        waits BALANCE_CHANGE_WAIT_HOURS before it is resized. The target's own trades are copied at once."""
        st = self.state
        saved = (dict(st.ref), dict(st.ref_equity), dict(st.hold), st.ref_multiplier)
        if not st.ref_multiplier:  # first start; a later change is handled by _apply_new_multiplier
            st.ref_multiplier = self.cfg.multiplier
        planned = {o.coin for o in orders}
        for c in set(want) & set(mine) & st.owned - planned:
            if c in target:
                if st.ref.get(c) != target[c].size:
                    st.ref[c], st.ref_equity[c] = target[c].size, target_equity  # in step with the target
                    self._end_hold(c)
                # Not traded: a gap that hovers around the rebalance threshold must not be reported again and again.
                st.hold.pop(c, None)
                st.ref_equity.setdefault(c, target_equity)
        out: list[Order] = []
        exposure = sum(abs(mine[c].size) * mids.get(c, 0.0) for c in mine if c in st.owned)
        # After the orders that are not held: an add of theirs is copied at once, so the cuts that make room for
        # it under MAX_TOTAL_LEVERAGE must not wait, or the account sits above the limit until the next check.
        adding = sum(o.size * mids.get(o.coin, 0.0) for o in orders if not o.reduce_only and o.reason not in ("increase", "reduce"))
        adding += sum(o.size * mids.get(o.coin, 0.0) for o in orders if o.reason == "increase" and o.coin in target
                      and o.coin in st.ref and abs(target[o.coin].size) / abs(st.ref[o.coin]) - 1 > SIZE_MOVED)
        too_big = exposure + adding > self.cfg.max_total_leverage * equity * (1 + self.cfg.rebalance_threshold)
        for o in orders:
            ref, t = st.ref.get(o.coin), target.get(o.coin)
            if self.cfg.hold_hours <= 0 or o.reason not in ("increase", "reduce") or ref is None or t is None:
                out.append(o)
                continue
            moved = abs(t.size) / abs(ref) - 1
            grew = o.reason == "increase"
            if (moved > SIZE_MOVED if grew else moved < -SIZE_MOVED) or (not grew and too_big):
                self._end_hold(o.coin)
                out.append(o)
                continue
            if abs(moved) > SIZE_MOVED:
                st.ref[o.coin] = t.size  # they traded the other way: measure their next trade from here
            since = st.hold.setdefault(o.coin, now)
            if now - since >= self.cfg.hold_hours * 3600:
                out.append(o)
                continue
            if now - since >= HOLD_NOTICE_SECONDS:
                self._report_hold(o.coin, grew)
        if saved != (st.ref, st.ref_equity, st.hold, st.ref_multiplier):
            self._save()
        return out

    def _report_hold(self, coin: str, grew: bool) -> None:
        """Log once that a copy waits. The target's balance moving never starts a wait (see _follow_target_balance):
        it is your balance, or small changes that were skipped, so there is nothing to tell you."""
        if coin not in self._gap_logged:
            self._gap_logged.add(coin)
            log.info("%s: your copy is a little %s than its share (your balance moved, or small changes were skipped). "
                     "Waiting for their next trade, or %g hours", coin, "smaller" if grew else "bigger", self.cfg.hold_hours)

    # ---- stop orders on the exchange (work even if this server is down) ----------

    def _stop_prices(self, my_state: dict[str, Any], mids: dict[str, float], equity: float) -> dict[str, tuple[float, float, bool]]:
        """coin -> (trigger price, size, is_buy) at which all copies together reach just past the stop-loss."""
        level = self.stop_level()
        rows = [ap["position"] for ap in my_state.get("assetPositions", []) if float(ap["position"]["szi"]) != 0]
        rows = [p for p in rows if p["coin"] in self.state.owned and p["coin"] in mids and p["coin"] in self.assets]
        total = sum(abs(float(p["szi"])) * mids[p["coin"]] for p in rows)
        if not level or equity <= level or total <= 0:
            return {}
        move = (equity - level) / total + STOP_BEYOND  # fall (or rise, for a short) in price that gets there
        out = {}
        for p in rows:
            c, size, px = p["coin"], float(p["szi"]), mids[p["coin"]]
            liq = float(p.get("liquidationPx") or 0)
            if size > 0:
                trig = max(px * (1 - move), liq * (1 + STOP_LIQ_GAP))
                ok = 0 < trig < px
            else:
                trig = min(px * (1 + move), liq * (1 - STOP_LIQ_GAP)) if liq > 0 else px * (1 + move)
                ok = trig > px
            if ok:
                out[c] = (round_price(trig, self.assets[c].sz_decimals), abs(size), size < 0)
        return out

    def _sync_stops(self, my_state: dict[str, Any], mids: dict[str, float], equity: float, now: float) -> None:
        """Keep one reduce-only stop order per copy on the exchange. Never raises: trading must go on."""
        if not self.cfg.exchange_stop or self.cfg.dry_run or self.plan_only:
            return
        try:
            stops = self.state.stops
            held = {c for c in parse_positions(my_state) if c in self.state.owned}
            for c in [c for c in stops if c not in held]:
                self.venue.cancel_order(c, int(stops[c]["oid"]))
                del stops[c]
                self._save()
            if not held or self._flows_stale(equity):
                return  # a deposit or withdrawal is not read yet: the level would be wrong
            if stops and now - self._stops_checked_at > STOP_VERIFY_SECONDS:
                live = self.venue.open_order_ids(self.cfg.account_address)
                self._stops_checked_at = now
                for c in [c for c in stops if int(stops[c]["oid"]) not in live]:
                    log.warning("%s: the stop order on the exchange is gone, placing it again", c)
                    del stops[c]
            for c, (px, size, is_buy) in self._stop_prices(my_state, mids, equity).items():
                old = stops.get(c)
                if old and old["size"] == size and abs(old["px"] / px - 1) <= STOP_PX_TOLERANCE:
                    continue
                if now < self._stop_retry_at.get(c, 0.0):
                    continue
                limit = slippage_price(px, is_buy, MAX_CLOSE_SLIPPAGE, self.assets[c].sz_decimals)
                try:
                    oid = self.venue.stop_order(c, is_buy, size, px, limit)
                except OrderRejected as e:
                    self._stop_retry_at[c] = now + STOP_RETRY_SECONDS
                    log.warning("%s: stop order refused: %s", c, e)
                    self._problem("stop:" + c, str(e), f"⚠️ **{c}: the backup stop order could not be placed**\nReason: {e}\nThe bot's own stop-loss still works while the bot is running.")
                    continue
                stops[c] = {"oid": oid, "px": px, "size": size}
                self._last_problem.pop("stop:" + c, None)
                self._save()
                log.info("%s: stop order on the exchange: %s %g if the price reaches %g", c, "BUY" if is_buy else "SELL", size, px)
                if old:
                    self.venue.cancel_order(c, int(old["oid"]))
        except Exception as e:
            log.warning("could not update stop orders (%s: %s); trying again on the next check", type(e).__name__, e)

    def _read_flows(self, now: float, equity: float) -> None:
        """Re-read deposits and withdrawals since the start (for profit and the percentage stop-loss)."""
        cfg = self.cfg
        if not (cfg.account_address and self.state.start_ms):
            return
        try:
            st = self.state
            since = st.flows_from_ms or st.start_ms
            rows = self.venue.ledger(cfg.account_address, int(since))
            flows = st.flows_offset + net_perp_flows(rows, cfg.account_address, since, unified=self._my_mode in UNIFIED_MODES)
            if self._flows_known and abs(flows - self._flows) > 1.0:
                self._flows_changed_at = now
            self._flows, self._flows_known = flows, True
            self._flows_at, self._flows_equity = now, equity
        except Exception as e:  # only profit and the stop level depend on it: never stop trading for this
            self._flows_equity = None  # not known until the next good read: show no profit rather than a wrong one
            log.log(logging.WARNING if not self._flows_known else logging.DEBUG, "could not read deposits/withdrawals: %s", e)

    def stop_level(self) -> float | None:
        """Balance at which the stop-loss fires: STOP_EQUITY_USD, or STOP_LOSS_PCT below the money put in
        (starting balance + deposits - withdrawals), whichever is higher. None = no stop-loss."""
        levels = []
        if self.cfg.stop_equity_usd > 0:
            levels.append(self.cfg.stop_equity_usd)
        # Before the ledger was read once since the start, use the last total the bot saved, never 0:
        # with a past withdrawal, 0 would put the level far too high and close everything.
        flows = self._flows if self._flows_known else self.state.flows_seen
        if self.cfg.stop_loss_pct > 0 and self.state.start_equity > 0 and flows is not None:
            levels.append((self.state.start_equity + flows) * (1 - self.cfg.stop_loss_pct))
        return max(levels) if levels else None

    def _flows_stale(self, equity: float) -> bool:
        """True when the last read of deposits/withdrawals does not explain the balance: never read,
        failed, or equity jumped since (a deposit or withdrawal shows in the balance at once)."""
        last = self._flows_equity
        return last is None or abs(equity - last) > max(1.0, FLOWS_JUMP * abs(last))

    def _report_target_changes(
        self, target: dict[str, Position], mids: dict[str, float], ratio: float,
        want: dict[str, float], tradable: set[str], yours: set[str],
    ) -> None:
        prev, self._prev_target = self._prev_target, target
        if prev is None:
            return
        for coin in sorted(set(prev) | set(target)):
            a, b = prev.get(coin), target.get(coin)
            if a is not None and b is not None and a.size == b.size:
                continue
            px = mids.get(coin, 0.0)
            def usd(size: float) -> str:
                return f"${abs(size) * px:,.0f} ({abs(size):g} {coin})"

            if a is None:
                msg = f"Target OPENED {coin} {_side(b.size)} {abs(b.size):g} (~${abs(b.size) * px:,.0f}, {b.leverage}x)"
                text = f"{_arrow(b.size)} **New trade: {coin} {_side(b.size).upper()}**\n🎯 Trader: opened {usd(b.size)}"
            elif b is None:
                msg = f"Target CLOSED {coin} {_side(a.size)}"
                text = f"🏁 **Trade closed: {coin} {_side(a.size).upper()}**\n🎯 Trader: closed {usd(a.size)}"
            elif (a.size > 0) != (b.size > 0):
                msg = f"Target FLIPPED {coin} to {_side(b.size)} {abs(b.size):g}"
                text = f"🔄 **{coin}: turned around to {_side(b.size).upper()}** {_arrow(b.size)}\n🎯 Trader: now holds {usd(b.size)}"
            else:
                grew = abs(b.size) > abs(a.size)
                msg = f"Target {'ADDED to' if grew else 'REDUCED'} {coin} {_side(b.size)}: {abs(a.size):g} -> {abs(b.size):g}"
                text = (f"{'➕' if grew else '➖'} **{coin} {_side(b.size).upper()}: {'trade made bigger' if grew else 'trade made smaller'}**\n"
                        f"🎯 Trader: ${abs(a.size) * px:,.0f} → ${abs(b.size) * px:,.0f}")
            note = ""
            if coin in self.state.ignored:
                note = "⏸ Not copied: this trade is from before the bot started"
            elif b is not None and (a is None or (a.size > 0) != (b.size > 0) or abs(b.size) > abs(a.size)) and self._new_trades_stopped():
                note = "⏸ Not copied: new trades are stopped, the trader's balance is under your limit"
            elif b is not None and (a is None or (a.size > 0) != (b.size > 0)):
                # New or flipped position: say what our copy is worth, so a skipped copy is not a mystery.
                least = self.cfg.min_order_usd
                if coin not in tradable:
                    note = f"⏸ Not copied: the bot does not trade {coin} (blocked in your settings, or not a main crypto market)"
                elif coin in yours:
                    note = f"⏸ Not copied: you hold {coin} yourself, and the bot leaves your trades alone"
                elif ratio > 0 and px > 0:
                    share = abs(b.size) * ratio * px
                    copy = abs(want.get(coin, 0.0)) * px  # after the caps and the minimum
                    if copy < least and share < least:
                        note = f"⏸ Too small to copy: your share would be ${share:,.2f} (the minimum is ${least:,.0f})"
                    elif copy < least:
                        note = f"⏸ Not copied now: your share is ${share:,.2f}, but your limits leave only ${copy:,.2f} (the minimum is ${least:,.0f})"
                    elif share < least:
                        note = f"ℹ️ Your share would be only ${share:,.2f}, so the bot uses the minimum (${copy:,.2f})"
            log.info(msg + (f" | {note[2:].strip()}" if note else ""))
            self._news[coin] = (self._news[coin] + "\n\n" if coin in self._news else "") + text + (f"\n{note}" if note else "")

    def _describe(self, o: Order, mid: float) -> str:
        side = "BUY" if o.is_buy else "SELL"
        return f"{side} {o.size:g} {o.coin} (~${o.size * mid:,.2f}) [{o.reason}]"

    def _plain(self, o: Order, mid: float) -> str:
        """The order in plain words. Closing a SHORT is a BUY order, which reads wrong, so name the trade."""
        side = ("LONG" if o.is_buy else "SHORT") if not o.reduce_only else ("SHORT" if o.is_buy else "LONG")
        verb = {"open": "opened", "increase": "added to", "reduce": "reduced"}.get(o.reason, "closed")
        return f"{verb} {o.coin} {side}, ${o.size * mid:,.2f} ({o.size:g} {o.coin})"

    def _result(self, o: Order, mid: float) -> str:
        """About what a close or reduce earned or lost, from the entry price at the last check."""
        row = next((r for r in (self.snapshot or {}).get("mine", []) if r["coin"] == o.coin), None)
        if not o.reduce_only or not row or not row["entry"]:
            return ""
        pnl = (mid - row["entry"]) * o.size * (1 if row["size"] > 0 else -1)
        return f"\n💵 Result: about {'+' if pnl >= 0 else '-'}${abs(pnl):,.2f} {'profit' if pnl >= 0 else 'loss'}, before fees"

    def _close_owned(self, mine: dict[str, Position], mids: dict[str, float], reason: str) -> None:
        """Close every position the bot opened. What does not close (no fill inside the price limit,
        a rejection, a network error) is tried again with a wider limit, up to CLOSE_ROUNDS rounds, so
        one bad moment does not leave positions open. The caller reports what is still open."""
        for attempt in range(CLOSE_ROUNDS):
            slippage = min(self.cfg.slippage * 2**attempt, MAX_CLOSE_SLIPPAGE)
            for coin in sorted(self.state.owned & set(mine)):
                p = mine[coin]
                if coin not in mids or coin not in self.assets:
                    continue
                try:
                    self._execute(Order(coin, p.size < 0, abs(p.size), True, reason), None, p, mids[coin], slippage)
                except Exception as e:  # keep closing the other coins
                    log.error("%s: closing %s failed (%s: %s)", reason, coin, type(e).__name__, e)
            if self.cfg.dry_run or attempt == CLOSE_ROUNDS - 1:
                return
            try:
                mine = parse_positions(self.venue.user_state(self.cfg.account_address))
                mids = self.venue.mids()
            except Exception as e:
                log.error("%s: could not re-check positions (%s: %s)", reason, type(e).__name__, e)
                return
            if not self.state.owned & set(mine):
                return

    def _report_leftovers(self, what: str) -> None:
        if self.cfg.dry_run:
            return
        try:
            left = sorted(c for c in parse_positions(self.venue.user_state(self.cfg.account_address)) if c in self.state.owned)
        except Exception as e:
            self.notify(f"⚠️ **{what}: please check the app**\nThe bot could not re-check your trades ({type(e).__name__}).")
            return
        if left:
            self.notify(f"⚠️ **{what}: STILL OPEN: {', '.join(left)}**\nPlease close them in the Hyperliquid app.")
        else:
            self.notify(f"✅ **{what}: all of the bot's trades are closed**")

    def _problem(self, coin: str, key: str, text: str) -> None:
        """Notify about a problem with a coin once per distinct problem (key), not on every retry."""
        if self._last_problem.get(coin) != key:
            self._last_problem[coin] = key
            self.notify(text)

    def _execute(self, o: Order, tpos: Position | None, mpos: Position | None, mid: float, slippage: float | None = None) -> bool:
        """Send one order. True when it filled completely."""
        a = self.assets[o.coin]
        slip = self.cfg.slippage if slippage is None else slippage
        px = slippage_price(mid, o.is_buy, slip, a.sz_decimals)
        desc = f"{'BUY' if o.is_buy else 'SELL'} {o.size:g} {o.coin} (~${o.size * mid:,.2f}) limit {px:g}{' reduce-only' if o.reduce_only else ''} [{o.reason}]"
        plain = self._plain(o, mid)

        if self.cfg.dry_run:
            log.info("DRY RUN %s", desc)
            self._tell(o.coin, f"📝 Practice mode, nothing sent: {plain}")
            cur = self.sim.get(o.coin)
            new = (cur.size if cur else 0.0) + (o.size if o.is_buy else -o.size)
            if abs(new) < 10 ** -(a.sz_decimals + 1):
                self.sim.pop(o.coin, None)
            else:
                lev = tpos.leverage if tpos else 1
                self.sim[o.coin] = Position(o.coin, round(new, a.sz_decimals), lev, tpos.is_cross if tpos else True)
            self.state.owned.add(o.coin)
            return True

        try:
            if not o.reduce_only and o.reason == "open" and tpos is not None:
                # With COPY_MULTIPLIER > 1 our position is bigger relative to equity than the target's,
                # so its leverage must grow with it or the order is rejected for margin.
                lev = self._open_leverage(o.coin, tpos)
                self.venue.set_leverage(o.coin, lev, tpos.is_cross)
            if not o.reduce_only:
                self.state.owned.add(o.coin)
                self._save()
            filled = self.venue.ioc_order(o.coin, o.is_buy, o.size, px, o.reduce_only)
        except OrderRejected as e:
            key = (o.coin, o.reduce_only)
            _, last = self._cooldown.get(key, (0.0, 0.0))
            delay = min(max(last * 2, COOLDOWN_START), COOLDOWN_MAX)
            self._cooldown[key] = (self.clock() + delay, delay)
            reason = str(e)
            hint = ""
            if "does not exist" in reason.lower() or "not authorized" in reason.lower():
                hint = "\nYour API wallet may have expired: create a new one (app.hyperliquid.xyz -> More -> API)."
            elif "margin" in reason.lower():
                hint = "\nNot enough free margin. Lower MAX_TOTAL_LEVERAGE or raise MAX_COIN_LEVERAGE."
            log.error("REJECTED %s: %s (retry in %.0fs)", desc, reason, delay)
            self._problem(o.coin, "rejected:" + reason, f"❌ **{o.coin}: your order was REJECTED**\nOrder: {plain}\nReason: {reason}{hint}\n\nThe bot keeps trying, at most {COOLDOWN_MAX / 60:.0f} minutes apart. You get a new message only if the reason changes.")
            return False

        if filled <= 0:
            log.warning("NOT FILLED %s: no price within %.2f%% of the mid, will retry next cycle", desc, slip * 100)
            self._problem(o.coin, "not-filled", f"⏳ **{o.coin}: your order did not go through yet**\nOrder: {plain}\nNo price within {slip:.1%} of the market. The bot keeps trying.")
            return False
        self._cooldown.pop((o.coin, o.reduce_only), None)
        self._last_problem.pop(o.coin, None)
        if filled < o.size:
            log.info("PARTIAL %s: filled %g, rest next cycle", desc, filled)
            self._tell(o.coin, f"⏳ You: {plain}. Only part is done so far (${filled * mid:,.2f}), the rest follows.")
            return False
        log.info("FILLED %s", desc)
        self._tell(o.coin, f"✅ You: {plain}{self._result(o, mid)}")
        return True

    def _emergency_stop(self, equity: float, mine: dict[str, Position], mids: dict[str, float]) -> None:
        level = self.stop_level() or 0.0
        log.critical("equity %.2f is below the stop-loss %.2f: stopping", equity, level)
        self.notify(
            f"🛑 **STOP-LOSS**\nYour balance ${equity:,.2f} is below ${level:,.2f}.\n"
            + ("The bot closes its trades and stops." if self.cfg.close_on_stop else "The bot stops. Your trades stay open.")
        )
        if self.cfg.close_on_stop:
            self._close_owned(mine, mids, "emergency stop")
            self._report_leftovers("STOP-LOSS")
            try:
                self._sync_stops(self.venue.user_state(self.cfg.account_address), mids, equity, self.clock())
            except Exception as e:
                log.warning("stop-loss: could not tidy up stop orders (%s)", type(e).__name__)
        self.state.stopped = True
        self._save()
        raise SystemExit(2)

    # ---- main loop ---------------------------------------------------------

    def _sleep(self, seconds: float, stop_flag) -> None:
        """Wait up to `seconds`; return early when the live feed reports a trade of the target."""
        end = time.monotonic() + seconds
        while not stop_flag() and time.monotonic() < end:
            if self.wake.wait(0.2):
                self.wake.clear()
                gap = MIN_STEP_GAP - (time.monotonic() - self._last_step_at)
                if gap > 0:
                    time.sleep(gap)
                return

    def heartbeat_text(self) -> str:
        s = self.snapshot
        if s is None:
            return "☀️ **Daily check**\nThe bot is running, no data yet."
        diff = s.get("profit")
        profit = "not known right now" if diff is None else f"{'+' if diff >= 0 else '-'}${abs(diff):,.2f}"
        lines = [
            f"☀️ **Daily check: the bot is {'PAUSED' if self.paused else 'running'}**",
            *(["🛑 New trades stopped: the trader's balance fell under your limit. Tap ▶️ Resume to copy again."] if self.target_low else []),
            f"💰 Balance: ${s['my_equity']:,.2f}",
            f"📈 Profit since start: {profit}",
            f"📊 Open trades: {len(s['mine'])}",
        ]
        if self.agent_valid_until:
            lines.append(f"🔑 API wallet valid until {_fmt_date(self.agent_valid_until)}")
        return "\n".join(lines)

    def run(self, stop_flag) -> None:
        failures = 0
        while not stop_flag():  # startup checks, retried on network errors
            try:
                self.start()
                break
            except SystemExit:
                raise
            except Exception as e:
                failures += 1
                delay = min(5 * 2**failures, 120)
                log.warning("startup failed (%s: %s); retry in %.0fs", type(e).__name__, e, delay)
                if failures == 3:
                    self.notify(f"⚠️ **Cannot reach Hyperliquid**\nThe bot is starting and keeps trying ({type(e).__name__}).")
                self._sleep(delay, stop_flag)
        if stop_flag():
            return

        log.info(
            "copying %s %s | multiplier %.2f | max total leverage %.1fx | poll %ss%s",
            _short(self.cfg.target_address),
            "(DRY RUN, no real orders)" if self.cfg.dry_run else "(LIVE)",
            self.cfg.multiplier,
            self.cfg.max_total_leverage,
            self.cfg.poll_seconds,
            " | PAUSED (send /resume)" if self.paused else "",
        )
        if self.paused:
            self.notify("⏸ **Bot is PAUSED**\nIt was paused before the restart. Tap ▶️ Resume to copy again.")
        elif self.target_low:
            self.notify("🛑 **New trades are STOPPED**\nThe trader's balance fell under your limit before the restart. "
                        "Closes are still copied.\n\nTap ▶️ Resume to copy new trades again.")
        failures = 0
        last_heartbeat = time.monotonic()
        while not stop_flag():
            try:
                self._last_step_at = time.monotonic()
                self.step()
                if failures >= 3:
                    self.notify(f"✅ **Working again**\n{failures} checks had failed before.")
                failures = 0
                delay = self.cfg.poll_seconds
            except SystemExit:
                raise
            except Exception as e:  # network errors, API hiccups: wait and retry
                failures += 1
                delay = min(self.cfg.poll_seconds * 2 ** min(failures, 10), 120)  # capped: 2**1024 overflows a float
                log.warning("cycle failed (%s: %s); retry in %.0fs", type(e).__name__, e, delay)
                if failures == 1 or failures % 10 == 0:
                    log.debug("details", exc_info=True)
                if failures == 3 or failures % 30 == 0:
                    self.notify(f"⚠️ **Connection problem**\n{failures} checks in a row failed. The bot keeps trying, and your stop orders on Hyperliquid stay active.\n\nDetail: {type(e).__name__}: {' '.join(re.sub(r'<[^>]*>', ' ', str(e)).split())[:120]}")
            if time.monotonic() - last_heartbeat > HEARTBEAT_SECONDS:
                last_heartbeat = time.monotonic()
                self.notify(self.heartbeat_text())
            self._sleep(delay, stop_flag)
        if (self.paused, self.target_low) != (self.state.paused, self.state.target_low):  # a /pause or /resume after the last check
            self.state.paused, self.state.target_low = self.paused, self.target_low
            self._save()
        log.info("stopped by user; open positions are left as they are")
