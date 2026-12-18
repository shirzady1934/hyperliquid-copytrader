"""The copy-trading loop: read the target's positions, scale them to our account, trade the difference."""

from __future__ import annotations

import json
import math
import logging
import os
import threading
import time
from dataclasses import dataclass, field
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
    slippage_price,
)

log = logging.getLogger("copytrader")

HTTP_TIMEOUT = 30  # seconds; without it one hung request would freeze the bot forever
ASSET_REFRESH_SECONDS = 3600
AGENT_CHECK_SECONDS = 6 * 3600
AGENT_WARN_DAYS = (14, 7, 3, 1)
HEARTBEAT_SECONDS = 24 * 3600
STOP_CONFIRMATIONS = 2  # equity must read below the stop this many cycles in a row
COOLDOWN_START, COOLDOWN_MAX = 60.0, 1800.0
FLOWS_REFRESH_SECONDS = 30  # how often deposits/withdrawals are re-read for the profit figure
MIN_STEP_GAP = 1.0  # seconds between checks when the live feed wakes the bot (protects the rate limit)


class Venue(Protocol):
    """What the bot needs from the exchange. HyperliquidVenue implements it; tests use a fake."""

    signer_address: str | None

    def assets(self) -> dict[str, AssetInfo]: ...
    def user_state(self, address: str) -> dict[str, Any]: ...
    def spot_usdc(self, address: str) -> float: ...
    def agents(self, address: str) -> list[dict[str, Any]]: ...
    def user_role(self, address: str) -> dict[str, Any]: ...
    def mids(self) -> dict[str, float]: ...
    def ledger(self, address: str, start_ms: int) -> list[dict[str, Any]]: ...
    def set_leverage(self, coin: str, leverage: int, is_cross: bool) -> None: ...
    def ioc_order(self, coin: str, is_buy: bool, size: float, limit_px: float, reduce_only: bool) -> float: ...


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
                return float(b.get("total", 0))
        return 0.0

    def agents(self, address: str) -> list[dict[str, Any]]:
        return self.info.extra_agents(address) or []

    def user_role(self, address: str) -> dict[str, Any]:
        return self.info.post("/info", {"type": "userRole", "user": address}) or {}

    def mids(self) -> dict[str, float]:
        return {k: float(v) for k, v in self.info.all_mids().items()}

    def ledger(self, address: str, start_ms: int) -> list[dict[str, Any]]:
        return self.info.post("/info", {"type": "userNonFundingLedgerUpdates", "user": address, "startTime": int(start_ms)}) or []

    def set_leverage(self, coin: str, leverage: int, is_cross: bool) -> None:
        r = self._need_exchange().update_leverage(leverage, coin, is_cross)
        if not isinstance(r, dict) or r.get("status") != "ok":
            raise OrderRejected(f"could not set {coin} leverage to {leverage}x: {r}")

    def ioc_order(self, coin: str, is_buy: bool, size: float, limit_px: float, reduce_only: bool) -> float:
        r = self._need_exchange().order(coin, is_buy, size, limit_px, {"limit": {"tif": "Ioc"}}, reduce_only=reduce_only)
        if not isinstance(r, dict) or r.get("status") != "ok":
            raise OrderRejected(str(r.get("response", r) if isinstance(r, dict) else r))
        filled = 0.0
        for s in r["response"]["data"]["statuses"]:
            if "error" in s:
                raise OrderRejected(s["error"])
            if "filled" in s:
                filled += float(s["filled"]["totalSz"])
        return filled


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

    @classmethod
    def load(cls, path: Path) -> State:
        if not path.exists():
            return cls()
        try:
            d = json.loads(path.read_text())
        except json.JSONDecodeError as e:
            raise SystemExit(f"{path} is damaged ({e}). Check your positions in the app, then delete {path} to start fresh.") from None
        return cls(
            bool(d.get("initialized")),
            set(d.get("owned", [])),
            dict(d.get("ignored", {})),
            bool(d.get("stopped")),
            bool(d.get("paused")),
            float(d.get("start_ms") or 0.0),
            float(d.get("start_equity") or 0.0),
        )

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
        }
        tmp.write_text(json.dumps(data, indent=2))
        os.replace(tmp, path)


def _side(size: float) -> str:
    return "long" if size > 0 else "short"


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
        self._paused_plan: tuple = ()
        self._below_stop = 0
        self._cannot_size = False  # log 'cannot size trades' once, not every cycle
        self._cooldown: dict[str, tuple[float, float]] = {}  # coin -> (until, last delay)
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
            if cfg.dry_run and account_value(self.venue.user_state(cfg.account_address)) <= 0:
                spot = self.venue.spot_usdc(cfg.account_address)
                log.warning(
                    "your Perps balance is $0%s",
                    f"; ${spot:,.2f} USDC is in Spot: in the app use Transfer -> Spot to Perps" if spot > 0 else "",
                )

        if not cfg.dry_run:
            self._check_agent(at_start=True)
            equity = account_value(self.venue.user_state(cfg.account_address))
            if equity <= 0:
                spot = self.venue.spot_usdc(cfg.account_address)
                hint = (
                    f" You have ${spot:,.2f} USDC in Spot: in the app use Transfer -> Spot to Perps."
                    if spot > 0
                    else " Deposit USDC on app.hyperliquid.xyz, and check HL_ACCOUNT_ADDRESS is your main wallet address."
                )
                raise SystemExit(f"your Perps balance on {_short(cfg.account_address)} is $0.{hint}")
            if cfg.stop_equity_usd > 0 and equity < cfg.stop_equity_usd:
                raise SystemExit(
                    f"your equity ${equity:,.2f} is already below STOP_EQUITY_USD ${cfg.stop_equity_usd:,.2f}. Lower it in .env."
                )
            log.info("account %s equity $%.2f", _short(cfg.account_address), equity)

        if not self.state.initialized:
            target = parse_positions(self.venue.user_state(cfg.target_address))
            if not cfg.copy_existing:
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
            self.notify("ACTION NEEDED: " + msg)
            log.error(msg)
            return
        self.agent_valid_until = float(match[0]["validUntil"])
        days_left = (self.agent_valid_until - now_ms) / 86_400_000
        if at_start:
            log.info("API wallet %s valid until %s (%.0f days)", _short(signer), _fmt_date(self.agent_valid_until), days_left)
        for d in AGENT_WARN_DAYS:
            if days_left <= d and d not in self._agent_warned:
                self._agent_warned.update(x for x in AGENT_WARN_DAYS if x >= d)
                self.notify(
                    f"API wallet expires in {max(days_left, 0):.1f} days ({_fmt_date(self.agent_valid_until)}). "
                    "Create a new one on app.hyperliquid.xyz -> More -> API, put the key in HL_SECRET_KEY in .env, and restart the bot."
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
        if self.paused != self.state.paused:  # changed from Telegram: remember it across restarts
            self.state.paused = self.paused
            self._save()

        target_state = self.venue.user_state(cfg.target_address)
        mids = self.venue.mids()
        target = parse_positions(target_state)
        target_equity = account_value(target_state)
        if cfg.target_include_spot:
            # Some traders keep most of their money as USDC in Spot. Counting only Perps would make
            # them look far more leveraged than they are, and make our copies too big.
            target_equity += self.venue.spot_usdc(cfg.target_address)
        if any(c not in self.assets for c in target) and now - self._assets_at > 300:
            self._refresh_assets(force=True)  # the target trades a newly listed coin

        my_state: dict[str, Any] = {"assetPositions": []}
        if cfg.dry_run:
            mine = dict(self.sim)
            real_equity = cfg.capital_usd
            if cfg.account_address:
                real_equity = account_value(self.venue.user_state(cfg.account_address)) or cfg.capital_usd
        else:
            my_state = self.venue.user_state(cfg.account_address)
            mine = parse_positions(my_state)
            real_equity = account_value(my_state)
        if not self.state.start_ms and real_equity > 0:
            self.state.start_ms, self.state.start_equity = now * 1000, real_equity
            self._save()
        if cfg.account_address and self.state.start_ms and now - self._flows_at > FLOWS_REFRESH_SECONDS:
            try:
                self._flows = net_perp_flows(self.venue.ledger(cfg.account_address, int(self.state.start_ms)), cfg.account_address, self.state.start_ms)
                self._flows_at = now
            except Exception as e:  # only the profit figure depends on it: never stop trading for this
                log.debug("could not read deposits/withdrawals: %s", e)

        if self.close_all_requested:
            self.close_all_requested = False
            self.paused = self.state.paused = True
            self._save()
            self._close_owned(mine, mids, "close-all command")
            self._report_leftovers("close-all")
            self.notify("PAUSED. Send /resume to copy again.")
            return []

        if cfg.stop_equity_usd > 0 and not cfg.dry_run and real_equity < cfg.stop_equity_usd:
            self._below_stop += 1
            if self._below_stop >= STOP_CONFIRMATIONS:
                self._emergency_stop(real_equity, mine, mids)
            log.warning("equity $%.2f below STOP_EQUITY_USD; confirming on the next check", real_equity)
            return []
        self._below_stop = 0

        # Release ignored coins once the target has closed or flipped them.
        for coin, side in list(self.state.ignored.items()):
            p = target.get(coin)
            if p is None or _side(p.size) != side:
                del self.state.ignored[coin]
                log.info("%s: target %s its old position, copying this coin from now on", coin, "closed" if p is None else "flipped")
                self._save()

        equity = min(cfg.capital_usd, real_equity) if cfg.capital_usd > 0 and real_equity > 0 else (cfg.capital_usd or real_equity)
        ratio = copy_ratio(equity, target_equity, cfg.multiplier)
        self._report_target_changes(target, mids, ratio)

        tradable = self.tradable()
        want: dict[str, float] = {}
        orders: list[Order] = []
        if ratio > 0:
            want = desired_positions(
                target, ratio, mids, equity, cfg.max_total_leverage, cfg.max_coin_notional, tradable, set(self.state.ignored),
                min_usd=cfg.min_order_usd if cfg.copy_small_at_minimum else 0.0,
                sz_decimals={c: a.sz_decimals for c, a in self.assets.items()},
            )
            managed = (set(want) | self.state.owned) & tradable
            orders = plan_orders(want, mine, managed, mids, self.assets, cfg.min_order_usd, cfg.rebalance_threshold)
            if self._cannot_size:
                self._cannot_size = False
                log.info("equity is back (%.2f): sizing trades again", equity)
        elif not self._cannot_size:
            self._cannot_size = True
            log.warning("cannot size trades: my equity %.2f, target equity %.2f (logged once until it changes)", equity, target_equity)

        self.snapshot = {
            "time": now,
            "dry_run": cfg.dry_run,
            "paused": self.paused,
            "my_equity": real_equity,
            "start_equity": self.state.start_equity,
            "net_deposits": self._flows,
            "profit": real_equity - self.state.start_equity - self._flows if self.state.start_equity else None,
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
            "agent_valid_until": self.agent_valid_until,
            "cooldown": {c: until - now for c, (until, _) in self._cooldown.items() if until > now},
        }

        if self.plan_only:
            for o in orders:
                log.info("CHECK ONLY, would send: %s", self._describe(o, mids[o.coin]))
            if not orders:
                log.info("CHECK ONLY: nothing to do right now (your positions already match)")
            return orders
        if self.paused:
            plan = tuple((o.coin, o.is_buy, o.size) for o in orders)
            if orders and plan != self._paused_plan:
                lines = [self._describe(o, mids[o.coin]) for o in orders]
                self.notify("PAUSED, so these orders were NOT sent:\n" + "\n".join(lines))
            self._paused_plan = plan
            return []
        self._paused_plan = ()

        sent = []
        for o in orders:
            until, _ = self._cooldown.get(o.coin, (0.0, 0.0))
            if until > now:
                continue  # rejected recently: wait before trying this coin again
            self._execute(o, target.get(o.coin), mine.get(o.coin), mids[o.coin])
            sent.append(o)

        # Forget coins we no longer hold and no longer want.
        if not cfg.dry_run and sent:
            mine = parse_positions(self.venue.user_state(cfg.account_address))
        held = set(self.sim) if cfg.dry_run else set(mine)
        gone = {c for c in self.state.owned if c not in held and c not in want}
        if gone:
            self.state.owned -= gone
            self._save()
        return sent

    # ---- actions -----------------------------------------------------------

    def _report_target_changes(self, target: dict[str, Position], mids: dict[str, float], ratio: float) -> None:
        prev, self._prev_target = self._prev_target, target
        if prev is None:
            return
        for coin in sorted(set(prev) | set(target)):
            a, b = prev.get(coin), target.get(coin)
            if a is not None and b is not None and a.size == b.size:
                continue
            px = mids.get(coin, 0.0)
            if a is None:
                msg = f"Target OPENED {coin} {_side(b.size)} {abs(b.size):g} (~${abs(b.size) * px:,.0f}, {b.leverage}x)"
            elif b is None:
                msg = f"Target CLOSED {coin} {_side(a.size)}"
            elif (a.size > 0) != (b.size > 0):
                msg = f"Target FLIPPED {coin} to {_side(b.size)} {abs(b.size):g}"
            else:
                verb = "ADDED to" if abs(b.size) > abs(a.size) else "REDUCED"
                msg = f"Target {verb} {coin} {_side(b.size)}: {abs(a.size):g} -> {abs(b.size):g}"
            if coin in self.state.ignored:
                msg += " (old position, not copied)"
            elif b is not None and ratio > 0 and px > 0 and (a is None or (a.size > 0) != (b.size > 0)):
                # New or flipped position: say what our copy is worth, so a skipped copy is not a mystery.
                share = abs(b.size) * ratio * px
                if share < self.cfg.min_order_usd and self.cfg.copy_small_at_minimum:
                    msg += f"\nYour share would be ~${share:,.2f}: copying at the minimum order instead (~${self.cfg.min_order_usd:,.0f})"
                elif share < self.cfg.min_order_usd:
                    msg += f"\nToo small to copy: your share would be ~${share:,.2f} (minimum order ${self.cfg.min_order_usd:,.0f})"
                else:
                    msg += f"\nYour copy: ~${share:,.2f} (before the leverage cap)"
            log.info(msg)
            self.notify(msg)

    def _describe(self, o: Order, mid: float) -> str:
        side = "BUY" if o.is_buy else "SELL"
        return f"{side} {o.size:g} {o.coin} (~${o.size * mid:,.2f}) [{o.reason}]"

    def _close_owned(self, mine: dict[str, Position], mids: dict[str, float], reason: str) -> None:
        for coin in sorted(self.state.owned & set(mine)):
            p = mine[coin]
            if coin in mids and coin in self.assets:
                self._execute(Order(coin, p.size < 0, abs(p.size), True, reason), None, p, mids[coin])

    def _report_leftovers(self, what: str) -> None:
        if self.cfg.dry_run:
            return
        try:
            left = sorted(c for c in parse_positions(self.venue.user_state(self.cfg.account_address)) if c in self.state.owned)
        except Exception as e:
            self.notify(f"{what}: could not re-check positions ({type(e).__name__}). CHECK THE APP.")
            return
        if left:
            self.notify(f"{what}: these positions are STILL OPEN, close them in the app: {', '.join(left)}")
        else:
            self.notify(f"{what}: all of the bot's positions are closed.")

    def _problem(self, coin: str, key: str, text: str) -> None:
        """Notify about a problem with a coin once per distinct problem (key), not on every retry."""
        if self._last_problem.get(coin) != key:
            self._last_problem[coin] = key
            self.notify(text)

    def _execute(self, o: Order, tpos: Position | None, mpos: Position | None, mid: float) -> None:
        a = self.assets[o.coin]
        px = slippage_price(mid, o.is_buy, self.cfg.slippage, a.sz_decimals)
        desc = f"{'BUY' if o.is_buy else 'SELL'} {o.size:g} {o.coin} (~${o.size * mid:,.2f}) limit {px:g}{' reduce-only' if o.reduce_only else ''} [{o.reason}]"
        short = self._describe(o, mid)

        if self.cfg.dry_run:
            log.info("DRY RUN %s", desc)
            self.notify(f"Would {short}")
            cur = self.sim.get(o.coin)
            new = (cur.size if cur else 0.0) + (o.size if o.is_buy else -o.size)
            if abs(new) < 10 ** -(a.sz_decimals + 1):
                self.sim.pop(o.coin, None)
            else:
                lev = tpos.leverage if tpos else 1
                self.sim[o.coin] = Position(o.coin, round(new, a.sz_decimals), lev, tpos.is_cross if tpos else True)
            self.state.owned.add(o.coin)
            return

        try:
            if not o.reduce_only and o.reason == "open" and tpos is not None:
                # With COPY_MULTIPLIER > 1 our position is bigger relative to equity than the target's,
                # so its leverage must grow with it or the order is rejected for margin.
                lev = max(1, min(math.ceil(tpos.leverage * max(self.cfg.multiplier, 1.0)), self.cfg.max_coin_leverage, a.max_leverage))
                self.venue.set_leverage(o.coin, lev, tpos.is_cross)
            if not o.reduce_only:
                self.state.owned.add(o.coin)
                self._save()
            filled = self.venue.ioc_order(o.coin, o.is_buy, o.size, px, o.reduce_only)
        except OrderRejected as e:
            _, last = self._cooldown.get(o.coin, (0.0, 0.0))
            delay = min(max(last * 2, COOLDOWN_START), COOLDOWN_MAX)
            self._cooldown[o.coin] = (self.clock() + delay, delay)
            reason = str(e)
            hint = ""
            if "does not exist" in reason.lower() or "not authorized" in reason.lower():
                hint = "\nYour API wallet may have expired: create a new one (app.hyperliquid.xyz -> More -> API)."
            elif "margin" in reason.lower():
                hint = "\nNot enough free margin. Lower MAX_TOTAL_LEVERAGE or raise MAX_COIN_LEVERAGE."
            log.error("REJECTED %s: %s (retry in %.0fs)", desc, reason, delay)
            self._problem(o.coin, "rejected:" + reason, f"REJECTED: {short}\nReason: {reason}{hint}\nRetrying with growing pauses (up to {COOLDOWN_MAX / 60:.0f} min); you are told again only if the reason changes.")
            return

        if filled <= 0:
            log.warning("NOT FILLED %s: price moved more than SLIPPAGE=%.2f%%, will retry next cycle", desc, self.cfg.slippage * 100)
            self._problem(o.coin, "not-filled", f"NOT FILLED: {short}. Price moved more than {self.cfg.slippage:.1%}; retrying every cycle.")
            return
        self._cooldown.pop(o.coin, None)
        self._last_problem.pop(o.coin, None)
        if filled < o.size:
            log.info("PARTIAL %s: filled %g, rest next cycle", desc, filled)
            self.notify(f"PARTLY FILLED: {short}, got {filled:g}. Rest next cycle.")
        else:
            log.info("FILLED %s", desc)
            self.notify(f"FILLED: {short}")

    def _emergency_stop(self, equity: float, mine: dict[str, Position], mids: dict[str, float]) -> None:
        log.critical("equity %.2f is below STOP_EQUITY_USD %.2f: stopping", equity, self.cfg.stop_equity_usd)
        self.notify(
            f"STOP-LOSS: account equity ${equity:,.2f} is below ${self.cfg.stop_equity_usd:,.2f}. "
            + ("Closing the bot's positions and stopping." if self.cfg.close_on_stop else "Stopping; positions left open.")
        )
        if self.cfg.close_on_stop:
            self._close_owned(mine, mids, "emergency stop")
            self._report_leftovers("STOP-LOSS")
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
            return "Daily check: bot is running, no data yet."
        diff = s.get("profit") or 0.0
        lines = [
            f"Daily check: bot is {'PAUSED' if self.paused else 'running'}.",
            f"Equity ${s['my_equity']:,.2f} (profit since start {'+' if diff >= 0 else '-'}${abs(diff):,.2f}, deposits not counted), {len(s['mine'])} open position(s).",
        ]
        if self.agent_valid_until:
            lines.append(f"API wallet valid until {_fmt_date(self.agent_valid_until)}.")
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
                    self.notify(f"PROBLEM: cannot reach Hyperliquid at startup ({type(e).__name__}). Still retrying.")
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
            self.notify("Note: the bot is PAUSED (from before the restart). Send /resume to copy again.")
        failures = 0
        last_heartbeat = time.monotonic()
        while not stop_flag():
            try:
                self._last_step_at = time.monotonic()
                self.step()
                if failures >= 3:
                    self.notify(f"Working again after {failures} failed checks.")
                failures = 0
                delay = self.cfg.poll_seconds
            except SystemExit:
                raise
            except Exception as e:  # network errors, API hiccups: wait and retry
                failures += 1
                delay = min(self.cfg.poll_seconds * 2**failures, 120)
                log.warning("cycle failed (%s: %s); retry in %.0fs", type(e).__name__, e, delay)
                if failures == 1 or failures % 10 == 0:
                    log.debug("details", exc_info=True)
                if failures == 3 or failures % 30 == 0:
                    self.notify(f"PROBLEM: {failures} checks in a row failed ({type(e).__name__}: {str(e)[:200]}). Still retrying.")
            if time.monotonic() - last_heartbeat > HEARTBEAT_SECONDS:
                last_heartbeat = time.monotonic()
                self.notify(self.heartbeat_text())
            self._sleep(delay, stop_flag)
        log.info("stopped by user; open positions are left as they are")
