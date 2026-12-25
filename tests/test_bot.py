from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from copytrader.bot import CopyTrader, OrderRejected, State
from copytrader.config import Config, ConfigError, load_config
from copytrader.logic import (
    AssetInfo,
    Position,
    desired_positions,
    plan_orders,
    round_price,
    round_size,
)

ME = "0x" + "1" * 40
TARGET = "0x" + "2" * 40
NOW = 1_800_000_000.0

ASSETS = {
    "BTC": AssetInfo("BTC", 5, 40),
    "ETH": AssetInfo("ETH", 4, 25),
    "SOL": AssetInfo("SOL", 2, 20),
}


@pytest.fixture(autouse=True)
def _no_confirm_pause(monkeypatch):
    monkeypatch.setattr("copytrader.bot.CONFIRM_PAUSE", 0.0)


def make_cfg(tmp_path: Path, **kw) -> Config:
    base = Config(
        secret_key="0x" + "a" * 64,
        account_address=ME,
        target_address=TARGET,
        testnet=True,
        dry_run=False,
        multiplier=1.0,
        capital_usd=0.0,
        max_total_leverage=3.0,
        max_coin_leverage=5,
        max_coin_notional=0.0,
        min_order_usd=11.0,
        rebalance_threshold=0.10,
        slippage=0.01,
        poll_seconds=10,
        copy_existing=True,
        stop_equity_usd=0.0,
        close_on_stop=True,
        coins_allow=frozenset(),
        coins_block=frozenset(),
        state_file=tmp_path / "state.json",
        log_file=tmp_path / "log.txt",
    )
    return dataclasses.replace(base, **kw)


def pos_json(coin, size, lev=2, cross=False):
    return {"position": {"coin": coin, "szi": str(size), "leverage": {"type": "cross" if cross else "isolated", "value": lev}}}


START_EQUITY = {ME: 6_000.0, TARGET: 1_000_000.0}


class FakeVenue:
    """In-memory exchange: orders fill instantly at the mid unless told otherwise."""

    signer_address = "0x" + "3" * 40  # the API wallet

    def __init__(self):
        self.agent_list = [{"name": "copybot", "address": self.signer_address, "validUntil": (NOW + 100 * 86400) * 1000}]
        self.spot = 0.0
        self.spot_hold = {}
        self.mid = {"BTC": 50_000.0, "ETH": 3_000.0, "SOL": 150.0}
        self.equity = {ME: 6_000.0, TARGET: 1_000_000.0}
        self.withdrawn = {ME: 0.0, TARGET: 0.0}  # money taken out: lowers equity without being a trading loss
        self.pos = {ME: {}, TARGET: {}}
        self.orders = []
        self.stop_log = []
        self.live_stops = {}
        self.leverage_calls = []
        self.fill_fraction = 1.0
        self.reject = None

    def assets(self):
        return dict(ASSETS)

    def agents(self, address):
        assert address == ME
        return self.agent_list

    def spot_usdc(self, address):
        return self.target_spot if address == TARGET else self.spot

    mode = "default"  # the target's
    my_mode = "default"
    target_spot = 0.0
    target_upnl = 0.0  # the target's open trades' profit or loss
    mode_calls = 0
    mode_error = None  # an exception for abstraction() to raise
    stale_modes: list = []  # answers from a node that has not seen a switch yet, given before the real one

    def abstraction(self, address):
        self.mode_calls += 1
        if self.mode_error:
            raise self.mode_error
        if self.stale_modes:
            return self.stale_modes.pop(0)
        return self.mode if address == TARGET else self.my_mode

    def stop_order(self, coin, is_buy, size, trigger_px, limit_px):
        oid = len(self.stop_log) + 1
        self.stop_log.append((coin, is_buy, size, trigger_px))
        self.live_stops[oid] = (coin, is_buy, size, trigger_px)
        return oid

    def cancel_order(self, coin, oid):
        self.live_stops.pop(oid, None)

    def open_order_ids(self, address):
        return set(self.live_stops)

    role = {"role": "user"}

    def user_role(self, address):
        return self.role

    def user_state(self, address):
        rows = [pos_json(c, s) for c, s in self.pos[address].items() if s != 0]
        if rows:  # our every change of equity is the trades' profit or loss, except what was taken out
            pnl = self.equity[address] - START_EQUITY[address] + self.withdrawn[address] if address == ME else self.target_upnl
            rows[0]["position"]["unrealizedPnl"] = str(pnl)
        return {"marginSummary": {"accountValue": str(self.equity[address])}, "assetPositions": rows}

    def mids(self):
        return dict(self.mid)

    ledger_rows: list = []

    def ledger(self, address, start_ms):
        return [e for e in self.ledger_rows if e["time"] >= start_ms]

    def set_leverage(self, coin, leverage, is_cross):
        self.leverage_calls.append((coin, leverage, is_cross))

    def ioc_order(self, coin, is_buy, size, limit_px, reduce_only):
        if self.reject:
            raise OrderRejected(self.reject)
        if is_buy:
            assert limit_px >= self.mid[coin]
        else:
            assert limit_px <= self.mid[coin]
        cur = self.pos[ME].get(coin, 0.0)
        filled = round(size * self.fill_fraction, ASSETS[coin].sz_decimals if coin in ASSETS else 0)
        new = cur + (filled if is_buy else -filled)
        if reduce_only:
            assert abs(new) <= abs(cur) + 1e-12 and (new == 0 or (new > 0) == (cur > 0)), "reduce-only would grow or flip"
        self.pos[ME][coin] = round(new, 8)
        if self.pos[ME][coin] == 0:
            del self.pos[ME][coin]
        self.orders.append((coin, is_buy, size, reduce_only))
        return filled


# ---------------- logic ----------------


def test_round_size_rounds_down():
    assert round_size(0.123456789, 5) == 0.12345
    assert round_size(1.99, 0) == 1.0
    assert round_size(0.000004, 5) == 0.0
    assert round_size(-1, 3) == 0.0


@pytest.mark.parametrize(
    "px,szd,expected",
    [(44512.37, 5, 44512.0), (3012.345, 4, 3012.3), (151.237, 2, 151.24), (0.123456, 0, 0.12346), (0.0012345678, 0, 0.001235), (123456.7, 5, 123457.0), (1.234567, 4, 1.23)],
)
def test_round_price(px, szd, expected):
    assert round_price(px, szd) == pytest.approx(expected)


def test_desired_caps_total_leverage():
    target = {"BTC": Position("BTC", 100, 10, True)}  # $5M on a $1M account
    want = desired_positions(target, 0.006, {"BTC": 50_000}, 6_000, 3.0, 0, {"BTC"}, set())
    assert abs(want["BTC"]) * 50_000 == pytest.approx(18_000)


def test_desired_caps_per_coin_and_skips_untradable():
    target = {"BTC": Position("BTC", -1, 2, True), "xyz:NVDA": Position("xyz:NVDA", 5, 2, True)}
    want = desired_positions(target, 1.0, {"BTC": 50_000, "xyz:NVDA": 100}, 1e9, 3, 1_000, {"BTC"}, set())
    assert want == {"BTC": pytest.approx(-0.02)}


def test_plan_open_reduce_close_flip_and_threshold():
    mids = {"BTC": 50_000, "ETH": 3_000, "SOL": 150}
    mine = {
        "ETH": Position("ETH", 1.0, 2, True),
        "SOL": Position("SOL", -10, 2, True),
        "BTC": Position("BTC", 0.1, 2, True),
    }
    want = {"ETH": 0.5, "SOL": 10, "BTC": 0.105}
    orders = {(o.coin, o.reason): o for o in plan_orders(want, mine, set(want), mids, ASSETS, 11, 0.10)}
    assert orders[("ETH", "reduce")].is_buy is False and orders[("ETH", "reduce")].reduce_only and orders[("ETH", "reduce")].size == 0.5
    assert orders[("SOL", "target flipped side")].is_buy and orders[("SOL", "target flipped side")].size == 10
    assert orders[("SOL", "open")].is_buy and not orders[("SOL", "open")].reduce_only
    assert not any(c == "BTC" for c, _ in orders)  # 5% drift is under the 10% threshold

    closes = plan_orders({}, mine, {"ETH"}, mids, ASSETS, 11, 0.1)
    assert [(o.coin, o.is_buy, o.reduce_only) for o in closes] == [("ETH", False, True)]


def test_plan_skips_orders_below_minimum():
    assert plan_orders({"SOL": 0.05}, {}, {"SOL"}, {"SOL": 150}, ASSETS, 11, 0.1) == []


# ---------------- bot ----------------


def test_copies_open_scaled_and_sets_leverage(tmp_path):
    v = FakeVenue()
    v.pos[TARGET] = {"BTC": 20.0}  # $1M notional on $1M equity -> 1x
    bot = CopyTrader(make_cfg(tmp_path), v)
    bot.start()
    bot.step()
    assert v.pos[ME]["BTC"] == pytest.approx(0.12)  # 6000/1e6 * 20
    assert v.leverage_calls == [("BTC", 2, False)]
    # nothing more to do on the next cycle
    bot.step()
    assert len(v.orders) == 1


def test_follows_close_and_flip(tmp_path):
    v = FakeVenue()
    v.pos[TARGET] = {"ETH": 100.0}
    bot = CopyTrader(make_cfg(tmp_path), v)
    bot.start()
    bot.step()
    assert v.pos[ME]["ETH"] == pytest.approx(0.6)
    v.pos[TARGET] = {"ETH": -100.0}
    bot.step()
    assert v.pos[ME]["ETH"] == pytest.approx(-0.6)
    v.pos[TARGET] = {}
    bot.step()
    assert "ETH" not in v.pos[ME]
    assert bot.state.owned == set()


def test_ignores_existing_target_positions_until_closed(tmp_path):
    v = FakeVenue()
    v.pos[TARGET] = {"BTC": 20.0}
    bot = CopyTrader(make_cfg(tmp_path, copy_existing=False), v)
    bot.start()
    bot.step()
    assert v.orders == []
    v.pos[TARGET] = {}
    bot.step()
    v.pos[TARGET] = {"BTC": 10.0}
    bot.step()
    assert v.pos[ME]["BTC"] == pytest.approx(0.06)


def test_never_touches_positions_it_did_not_open(tmp_path):
    v = FakeVenue()
    v.pos[ME] = {"SOL": 5.0}  # opened by hand
    bot = CopyTrader(make_cfg(tmp_path), v)
    bot.start()
    bot.step()
    assert v.pos[ME] == {"SOL": 5.0} and v.orders == []


def test_partial_fill_completes_next_cycle(tmp_path):
    v = FakeVenue()
    v.pos[TARGET] = {"BTC": 20.0}
    v.fill_fraction = 0.5
    bot = CopyTrader(make_cfg(tmp_path), v)
    bot.start()
    bot.step()
    assert v.pos[ME]["BTC"] == pytest.approx(0.06)
    v.fill_fraction = 1.0
    bot.step()
    assert v.pos[ME]["BTC"] == pytest.approx(0.12)


def test_rejection_is_logged_not_raised(tmp_path, caplog):
    v = FakeVenue()
    v.pos[TARGET] = {"BTC": 20.0}
    v.reject = "Insufficient margin"
    bot = CopyTrader(make_cfg(tmp_path), v)
    bot.start()
    bot.step()
    assert "Insufficient margin" in caplog.text


def test_emergency_stop_closes_and_persists(tmp_path, monkeypatch):
    monkeypatch.setattr("copytrader.bot.STOP_CONFIRM_GAP", 0.0)  # readings come ms apart here
    v = FakeVenue()
    v.pos[TARGET] = {"BTC": 20.0}
    cfg = make_cfg(tmp_path, stop_equity_usd=4_000)
    bot = CopyTrader(cfg, v)
    bot.start()
    bot.step()
    v.equity[ME] = 3_500
    bot.step()  # first low reading: only confirms, closes nothing
    assert v.pos[ME] != {}
    with pytest.raises(SystemExit):
        bot.step()
    assert v.pos[ME] == {}
    assert State.load(cfg.state_file).stopped
    with pytest.raises(SystemExit):
        CopyTrader(cfg, v).start()


def test_state_survives_restart(tmp_path):
    v = FakeVenue()
    v.pos[TARGET] = {"BTC": 20.0}
    cfg = make_cfg(tmp_path, copy_existing=False)
    CopyTrader(cfg, v).start()
    v.pos[TARGET] = {"BTC": 20.0, "ETH": 100.0}
    bot = CopyTrader(cfg, v)  # restart: BTC must still be ignored, ETH is new
    bot.start()
    bot.step()
    assert "BTC" not in v.pos[ME] and v.pos[ME]["ETH"] == pytest.approx(0.6)


def test_dry_run_places_no_orders(tmp_path):
    v = FakeVenue()
    v.pos[TARGET] = {"BTC": 20.0}
    bot = CopyTrader(make_cfg(tmp_path, dry_run=True, secret_key=""), v)
    bot.start()
    bot.step()
    bot.step()
    assert v.orders == [] and bot.sim["BTC"].size == pytest.approx(0.12)
    assert not (tmp_path / "state.json").exists()


def test_capital_limits_size(tmp_path):
    v = FakeVenue()
    v.pos[TARGET] = {"BTC": 20.0}
    bot = CopyTrader(make_cfg(tmp_path, capital_usd=3_000), v)
    bot.start()
    bot.step()
    assert v.pos[ME]["BTC"] == pytest.approx(0.06)


# ---------------- config ----------------


def test_config_validation(tmp_path, monkeypatch):
    monkeypatch.setattr("os.environ", {})  # isolate from the real environment
    env = tmp_path / ".env"
    env.write_text(f"TARGET_ADDRESS={TARGET}\nHL_ACCOUNT_ADDRESS={ME}\nDRY_RUN=false\n")
    env.chmod(0o600)
    with pytest.raises(ConfigError, match="HL_SECRET_KEY"):
        load_config(env)
    monkeypatch.setenv("HL_SECRET_KEY", "a" * 64)
    cfg, warnings = load_config(env)
    assert cfg.secret_key == "0x" + "a" * 64 and not cfg.dry_run and warnings == []
    monkeypatch.setenv("MAX_TOTAL_LEVERAGE", "abc")
    with pytest.raises(ConfigError, match="number"):
        load_config(env)
    monkeypatch.setenv("MAX_TOTAL_LEVERAGE", "2")
    env.chmod(0o644)
    _, warnings = load_config(env)
    assert any("chmod 600" in w for w in warnings)


def test_coin_filters_are_case_insensitive(tmp_path):
    v = FakeVenue()
    bot = CopyTrader(make_cfg(tmp_path, coins_allow=frozenset({"BTC", "ETH"}), coins_block=frozenset({"ETH"})), v)
    bot.assets = {**ASSETS, "kPEPE": AssetInfo("kPEPE", 0, 10)}
    assert bot.tradable() == {"BTC"}
    bot2 = CopyTrader(make_cfg(tmp_path, coins_allow=frozenset({"KPEPE"})), v)
    bot2.assets = {**ASSETS, "kPEPE": AssetInfo("kPEPE", 0, 10)}
    assert bot2.tradable() == {"kPEPE"}


# ---------------- review fixes ----------------


class Inbox:
    def __init__(self):
        self.msgs = []

    def send(self, text):
        self.msgs.append(text)


def live_bot(tmp_path, v, clock=lambda: NOW, **kw):
    inbox = Inbox()
    return CopyTrader(make_cfg(tmp_path, **kw), v, notifier=inbox, clock=clock), inbox


def test_refuses_to_start_without_authorized_api_wallet(tmp_path):
    v = FakeVenue()
    v.agent_list = []
    bot, _ = live_bot(tmp_path, v)
    with pytest.raises(SystemExit, match="not authorized"):
        bot.start()


def test_refuses_expired_api_wallet(tmp_path):
    v = FakeVenue()
    v.agent_list[0]["validUntil"] = (NOW - 60) * 1000
    bot, _ = live_bot(tmp_path, v)
    with pytest.raises(SystemExit, match="expired"):
        bot.start()


def test_warns_before_api_wallet_expires_once_per_threshold(tmp_path):
    v = FakeVenue()
    t = [NOW]
    bot, inbox = live_bot(tmp_path, v, clock=lambda: t[0])
    v.agent_list[0]["validUntil"] = (NOW + 20 * 86400) * 1000
    bot.start()
    assert not any("expires" in m for m in inbox.msgs)
    t[0] = NOW + 7 * 86400  # 13 days left
    bot.step()
    t[0] += 7 * 3600
    bot.step()  # still 13 days: no second warning
    assert sum("expires in" in m for m in inbox.msgs) == 1
    t[0] = NOW + 17.5 * 86400  # 2.5 days left: crosses 7 and 3 at once -> one message
    bot.step()
    assert sum("expires in" in m for m in inbox.msgs) == 2
    t[0] = NOW + 21 * 86400  # expired while running
    bot.step()
    assert any("ACTION NEEDED" in m for m in inbox.msgs)


def test_main_key_needs_no_agent(tmp_path):
    v = FakeVenue()
    v.signer_address = ME
    v.agent_list = []
    bot, _ = live_bot(tmp_path, v)
    bot.start()
    assert bot.agent_valid_until is None


def test_zero_perps_balance_points_to_spot(tmp_path):
    v = FakeVenue()
    v.equity[ME] = 0.0
    v.spot = 490.0
    bot, _ = live_bot(tmp_path, v)
    with pytest.raises(SystemExit, match="Spot to Perps"):
        bot.start()


def test_refuses_start_below_stop_level(tmp_path):
    v = FakeVenue()
    v.equity[ME] = 300
    bot, _ = live_bot(tmp_path, v, stop_equity_usd=375)
    with pytest.raises(SystemExit, match="already below"):
        bot.start()


def test_single_bad_equity_reading_does_not_trigger_stop(tmp_path):
    v = FakeVenue()
    v.pos[TARGET] = {"BTC": 20.0}
    bot, _ = live_bot(tmp_path, v, stop_equity_usd=4_000)
    bot.start()
    bot.step()
    v.equity[ME] = 0.0  # glitch
    bot.step()
    v.equity[ME] = 6_000.0
    bot.step()
    assert v.pos[ME]["BTC"] == pytest.approx(0.12)


def test_rejection_backs_off_and_notifies_once(tmp_path):
    v = FakeVenue()
    v.pos[TARGET] = {"BTC": 20.0}
    v.reject = "Insufficient margin to place order."
    t = [NOW]
    bot, inbox = live_bot(tmp_path, v, clock=lambda: t[0])
    bot.start()
    calls = []
    real = v.ioc_order
    v.ioc_order = lambda *a: (calls.append(a), real(*a))[1]
    for _ in range(5):
        bot.step()
        t[0] += 10
    assert len(calls) == 1  # 60 s cool-down, not one try per cycle
    t[0] += 60
    bot.step()
    assert len(calls) == 2
    assert sum("REJECTED" in m for m in inbox.msgs) == 1
    v.reject = None
    t[0] += 3600
    bot.step()
    assert v.pos[ME]["BTC"] == pytest.approx(0.12)


def test_pause_survives_restart(tmp_path):
    v = FakeVenue()
    bot, _ = live_bot(tmp_path, v)
    bot.start()
    bot.paused = True  # as /pause does from the Telegram thread
    bot.step()
    v.pos[TARGET] = {"BTC": 20.0}
    bot2, inbox = live_bot(tmp_path, v)
    bot2.start()
    bot2.step()
    assert v.orders == [] and any("NOT sent" in m for m in inbox.msgs)


def test_close_all_closes_and_pauses(tmp_path):
    v = FakeVenue()
    v.pos[TARGET] = {"BTC": 20.0, "ETH": 100.0}
    bot, inbox = live_bot(tmp_path, v)
    bot.start()
    bot.step()
    assert set(v.pos[ME]) == {"BTC", "ETH"}
    bot.close_all_requested = True
    bot.step()
    assert v.pos[ME] == {} and bot.paused
    assert any("all of the bot's trades are closed" in m for m in inbox.msgs)
    bot.step()
    assert v.pos[ME] == {}


def test_new_listing_is_picked_up(tmp_path):
    v = FakeVenue()
    t = [NOW]
    bot, _ = live_bot(tmp_path, v, clock=lambda: t[0])
    bot.start()
    new_assets = {**ASSETS, "NEWCOIN": AssetInfo("NEWCOIN", 0, 5)}
    v.assets = lambda: dict(new_assets)
    v.mid["NEWCOIN"] = 2.0
    v.pos[TARGET] = {"NEWCOIN": 1_000_000.0}
    t[0] += 301
    bot.step()
    assert v.pos[ME]["NEWCOIN"] == pytest.approx(6_000)


def test_damaged_state_file_gives_clear_message(tmp_path):
    (tmp_path / "state.json").write_text("{not json")
    with pytest.raises(SystemExit, match="damaged"):
        State.load(tmp_path / "state.json")


def test_target_change_messages(tmp_path):
    v = FakeVenue()
    bot, inbox = live_bot(tmp_path, v)
    bot.start()
    bot.step()
    v.pos[TARGET] = {"ETH": 100.0}
    bot.step()
    v.pos[TARGET] = {"ETH": -50.0}
    bot.step()
    v.pos[TARGET] = {}
    bot.step()
    text = "\n".join(inbox.msgs)
    assert "New trade: ETH LONG" in text and "ETH: turned around to SHORT" in text and "Trade closed: ETH SHORT" in text


# ---------------- telegram ----------------


def test_telegram_commands(tmp_path):
    from copytrader.telegram import make_handler

    v = FakeVenue()
    v.pos[TARGET] = {"BTC": 20.0}
    bot, _ = live_bot(tmp_path, v)
    h = make_handler(bot)
    assert "Starting up" in h("/status")
    bot.start()
    bot.step()
    st = h("/status")
    assert "RUNNING" in st and "LIVE" in st and "API wallet valid until" in st
    pos = h("/positions")
    assert "**BTC LONG** (earns when the price goes up)" in pos and "(20 BTC)" in pos
    assert "PAUSED" in h("/pause") and bot.paused
    assert "Already paused" in h("/pause")
    assert "RESUMED" in h("/resume@mybot") and not bot.paused
    text, buttons = h("/closeall")
    assert "/closeall confirm" in text and not bot.close_all_requested
    assert buttons["inline_keyboard"][0][0]["callback_data"].startswith("closeall:")
    # keyboard buttons work like the commands
    assert "Balance" in h("💰 Status") and "YOUR TRADES" in h("📊 Positions")
    assert "PAUSED" in h("⏸ Pause") and bot.paused and "RESUMED" in h("▶️ Resume")
    assert isinstance(h("🛑 Close all"), tuple) and not bot.close_all_requested
    h("/closeall confirm")
    assert bot.close_all_requested
    assert "Unknown" in h("/foo")


def test_telegram_never_leaks_token(monkeypatch):
    import requests

    from copytrader.telegram import Telegram, TelegramError

    token = "123456:" + "A" * 35
    tg = Telegram(token, "1")

    def boom(url, **kw):
        raise requests.ConnectionError(f"failed to reach {url}")

    monkeypatch.setattr(tg._session, "post", boom)
    with pytest.raises(TelegramError) as e:
        tg.check()
    assert token not in str(e.value) and "<token>" in str(e.value)


def test_check_only_never_trades_or_saves(tmp_path):
    v = FakeVenue()
    v.pos[TARGET] = {"BTC": 20.0}
    bot, _ = live_bot(tmp_path, v)
    bot.plan_only = True
    bot.start()
    orders = bot.step()
    assert len(orders) == 1 and v.orders == [] and v.leverage_calls == []
    assert not (tmp_path / "state.json").exists()


def test_detects_api_wallet_used_as_account(tmp_path):
    v = FakeVenue()
    v.role = {"role": "agent", "data": {"user": "0x" + "9" * 40}}
    bot, _ = live_bot(tmp_path, v)
    with pytest.raises(SystemExit, match="HL_ACCOUNT_ADDRESS=0x9999"):
        bot.start()


def test_address_in_key_field_is_explained(tmp_path, monkeypatch):
    monkeypatch.setattr("os.environ", {})
    env = tmp_path / ".env"
    env.write_text(f"TARGET_ADDRESS={TARGET}\nHL_ACCOUNT_ADDRESS={ME}\nDRY_RUN=false\nHL_SECRET_KEY={ME}\n")
    env.chmod(0o600)
    with pytest.raises(ConfigError, match="ADDRESS"):
        load_config(env)


# ---------------- review fixes ----------------


def test_leverage_grows_with_multiplier(tmp_path):
    v = FakeVenue()
    v.pos[TARGET] = {"BTC": 20.0}  # target uses 2x on BTC
    bot = CopyTrader(make_cfg(tmp_path, multiplier=2.0), v)
    bot.start()
    bot.step()
    assert v.leverage_calls == [("BTC", 4, False)]  # 2x target leverage x 2 multiplier, under the 5x cap


def test_target_open_message_explains_skipped_copy(tmp_path):
    v = FakeVenue()
    v.equity[ME] = 45.0
    bot, inbox = live_bot(tmp_path, v)
    bot.start()
    bot.step()
    v.pos[TARGET] = {"BTC": 0.2}  # $10,000 on a $1M account: our share is $0.45
    bot.step()
    text = "\n".join(inbox.msgs)
    assert "New trade: BTC LONG" in text and "Too small to copy" in text and "$0.45" in text
    assert v.orders == []
    v.pos[TARGET] = {"BTC": 0.2, "ETH": 100.0}  # $300,000: our share is $13.50
    bot.step()
    assert "You: opened ETH LONG, $13.50" in "\n".join(inbox.msgs)


def test_cannot_size_is_logged_once(tmp_path, caplog):
    v = FakeVenue()
    bot = CopyTrader(make_cfg(tmp_path), v)
    bot.start()
    v.equity[ME] = 0.0
    for _ in range(3):
        bot.step()
    assert sum("cannot size trades" in r.message for r in caplog.records) == 1


def test_telegram_buttons_and_close_all_confirmation(monkeypatch):
    from copytrader import telegram as tgm

    tg = tgm.Telegram("123:" + "x" * 35, "42")
    calls = []
    monkeypatch.setattr(tg, "_call", lambda method, http_timeout=None, **p: calls.append((method, p)) or True)
    got = []

    def handle(text):
        got.append(text)
        return "ok"

    now = int(tgm.time.time())
    tg._on_button(handle, {"id": "1", "data": f"closeall:{now}", "message": {"message_id": 7, "chat": {"id": 999}}})
    assert got == []  # someone else's chat
    tg._on_button(handle, {"id": "2", "data": f"closeall:{now - 1000}", "message": {"message_id": 7, "chat": {"id": 42}}})
    assert got == []  # expired button
    tg._on_button(handle, {"id": "3", "data": f"closeall:{now}", "message": {"message_id": 7, "chat": {"id": 42}}})
    assert got == ["/closeall confirm"]
    assert ("editMessageReplyMarkup", {"chat_id": "42", "message_id": 7, "reply_markup": {"inline_keyboard": []}}) in calls
    sent = []
    while not tg._outbox.empty():
        sent.append(tg._outbox.get_nowait())
    assert "expired" in sent[0][0] and sent[1] == ("ok", tgm.MAIN_KEYBOARD)  # every message carries the keyboard


# ---------------- copy every trade (COPY_SMALL_AT_MINIMUM) ----------------


def test_small_share_is_raised_to_the_minimum():
    target = {"BTC": Position("BTC", 0.2, 2, True), "ETH": Position("ETH", -100.0, 2, True)}
    mids = {"BTC": 50_000.0, "ETH": 3_000.0}
    ratio = 490 / 1_000_000  # BTC share $4.90, ETH share $147
    off = desired_positions(target, ratio, mids, 490, 2.0, 0, {"BTC", "ETH"}, set())
    on = desired_positions(target, ratio, mids, 490, 2.0, 0, {"BTC", "ETH"}, set(), min_usd=11, sz_decimals={"BTC": 5, "ETH": 4})
    assert abs(off["BTC"]) * 50_000 == pytest.approx(4.90)
    assert 11 <= on["BTC"] * 50_000 <= 11.5  # raised to just above the minimum, still long
    assert on["ETH"] == off["ETH"]  # big enough already: unchanged
    orders = plan_orders(on, {}, {"BTC", "ETH"}, mids, ASSETS, 11, 0.10)
    assert {o.coin for o in orders} == {"BTC", "ETH"}


def test_raising_to_minimum_respects_cap_and_coarse_steps():
    target = {"BTC": Position("BTC", 0.2, 2, True), "SOL": Position("SOL", 1.0, 2, True)}
    mids = {"BTC": 50_000.0, "SOL": 150.0}
    # cap: $10 equity x 1 = $10 total, a $11 minimum does not fit
    want = desired_positions(target, 1e-4, mids, 10, 1.0, 0, {"BTC", "SOL"}, set(), min_usd=11, sz_decimals={"BTC": 5, "SOL": 0})
    assert abs(want["BTC"]) * 50_000 < 11
    # SOL with whole-coin steps: minimum would be $150, far above $11, so it is not raised
    want = desired_positions(target, 1e-4, mids, 1e6, 2.0, 0, {"BTC", "SOL"}, set(), min_usd=11, sz_decimals={"BTC": 5, "SOL": 0})
    assert abs(want["SOL"]) * 150 < 11 and want["BTC"] * 50_000 >= 11


def test_bot_copies_every_trade_and_holds_the_minimum(tmp_path):
    v = FakeVenue()
    v.equity[ME] = 490.0
    bot, inbox = live_bot(tmp_path, v, copy_small_at_minimum=True)
    bot.start()
    bot.step()
    v.pos[TARGET] = {"BTC": 0.2}  # $10,000: share $4.90
    bot.step()
    assert len(v.orders) == 1 and 11 <= v.pos[ME]["BTC"] * 50_000 <= 11.5
    assert "so the bot uses the minimum" in "\n".join(inbox.msgs)
    v.pos[TARGET] = {"BTC": 0.15}  # target reduces: we stay at the minimum, no churn
    bot.step()
    assert len(v.orders) == 1
    v.pos[TARGET] = {}  # target closes: we close
    bot.step()
    assert "BTC" not in v.pos[ME]


def test_target_spot_usdc_counts_when_enabled(tmp_path):
    v = FakeVenue()
    v.spot_by = {TARGET: 9_000_000.0}
    v.spot_usdc = lambda address: v.spot_by.get(address, 0.0)
    v.pos[TARGET] = {"BTC": 20.0}  # $1M position, $1M perps + $9M spot
    on = CopyTrader(make_cfg(tmp_path, target_include_spot=True), v)
    on.start(); on.step()
    assert v.pos[ME]["BTC"] == pytest.approx(0.012, rel=1e-3)  # 6000 / 10M * 20
    v2 = FakeVenue(); v2.pos[TARGET] = {"BTC": 20.0}
    off = CopyTrader(make_cfg(tmp_path / "x", target_include_spot=False), v2)
    (tmp_path / "x").mkdir(); off.start(); off.step()
    assert v2.pos[ME]["BTC"] == pytest.approx(0.12, rel=1e-3)


# ---------------- live feed ----------------


def test_feed_wakes_only_on_new_fills():
    from copytrader.feed import FillFeed, ws_url

    assert ws_url("https://api.hyperliquid.xyz") == "wss://api.hyperliquid.xyz/ws"
    woke = []
    f = FillFeed("wss://x/ws", TARGET, lambda: woke.append(1))
    assert not f.handle('{"channel":"userFills","data":{"isSnapshot":true,"user":"x","fills":[{"coin":"BTC"}]}}')
    assert not f.handle('{"channel":"pong"}') and not f.handle("not json")
    assert f.handle('{"channel":"userFills","data":{"user":"x","fills":[{"coin":"BTC"}]}}')
    assert woke == [1]


def test_wake_cuts_the_wait_short(tmp_path):
    import threading
    import time as _t

    bot = CopyTrader(make_cfg(tmp_path), FakeVenue())
    threading.Timer(0.3, bot.wake.set).start()
    t = _t.monotonic()
    bot._sleep(10, lambda: False)
    assert _t.monotonic() - t < 2  # woke up instead of sleeping 10 s
    assert not bot.wake.is_set()



# ---------------- profit ignores deposits and withdrawals ----------------

OTHER = "0x" + "9" * 40


def _send(t, src, dst, amt, src_dex="", dst_dex=""):
    return {"time": t, "delta": {"type": "send", "user": src, "destination": dst, "sourceDex": src_dex, "destinationDex": dst_dex,
                                  "token": "USDC", "amount": str(amt), "usdcValue": str(amt), "fee": "0.0", "feeToken": ""}}


def test_net_perp_flows_matches_real_ledger_shapes():
    from copytrader.logic import net_perp_flows

    led = [
        _send(1, OTHER, ME, 45.29),                     # from another wallet into Perps
        _send(2, ME, ME, 45.29, dst_dex="spot"),        # Perps -> Spot
        _send(3, ME, ME, 45.29, src_dex="spot"),        # Spot -> Perps
        _send(4, OTHER, ME, 590.10),                    # deposit
        {"time": 5, "delta": {"type": "withdraw", "usdc": "100.0", "fee": "1.0"}},
        {"time": 6, "delta": {"type": "accountClassTransfer", "usdc": "20.0", "toPerp": True}},
    ]
    assert net_perp_flows(led, ME, 0) == pytest.approx(45.29 + 590.10 - 101 + 20)
    assert net_perp_flows(led, ME, 4) == pytest.approx(590.10 - 101 + 20)  # only after the start


def test_deposit_is_not_shown_as_profit(tmp_path):
    from copytrader.telegram import make_handler

    v = FakeVenue()
    v.equity[ME] = 484.91
    t = [NOW]
    bot, _ = live_bot(tmp_path, v, clock=lambda: t[0])
    bot.start(); bot.step()
    assert bot.snapshot["profit"] == pytest.approx(0)
    v.ledger_rows = [_send(NOW * 1000 + 5_000, OTHER, ME, 590.10)]
    v.equity[ME] = 484.91 + 590.10 + 3.0  # deposit plus $3 of real profit
    t[0] = NOW + 60
    bot.step()
    assert bot.snapshot["profit"] == pytest.approx(3.0)
    status = make_handler(bot)("/status")
    assert "Profit since start: **+$3.00**" in status and "Money you added: $590.10" in status
    # the start point survives a restart
    again = CopyTrader(make_cfg(tmp_path), v, clock=lambda: t[0])
    assert again.state.start_equity == pytest.approx(484.91) and again.state.start_ms == NOW * 1000


# ---------------- review fixes (max-effort review) ----------------


def test_venue_rebuilds_exchange_for_new_listing_and_ioc_no_match_is_not_a_rejection(tmp_path, monkeypatch):
    import types

    from copytrader.bot import HyperliquidVenue

    listed, built = {"BTC"}, []
    reply = {"status": "ok", "response": {"data": {"statuses": [{"error": "Order could not immediately match against any resting orders. asset=0"}]}}}

    class FakeExchange:  # like the SDK: the coin list is fixed when it is built
        def __init__(self, wallet, base_url, account_address=None, timeout=None):
            self.info = types.SimpleNamespace(name_to_coin={c: c for c in listed})
            built.append(self)

        def update_leverage(self, leverage, coin, is_cross):
            self.info.name_to_coin[coin]  # KeyError for a coin it does not know, as in the SDK
            return {"status": "ok"}

        def order(self, coin, is_buy, sz, px, order_type, reduce_only=False):
            self.info.name_to_coin[coin]
            return reply

    monkeypatch.setattr("hyperliquid.exchange.Exchange", FakeExchange)
    venue = HyperliquidVenue(make_cfg(tmp_path))
    assert venue.ioc_order("BTC", True, 0.001, 50_500, False) == 0.0  # no price inside the limit: not filled
    listed.add("NEWCOIN")  # listed after the first order
    venue.set_leverage("NEWCOIN", 3, True)
    assert len(built) == 2
    with pytest.raises(OrderRejected, match="not listed"):
        venue.ioc_order("NOPE", True, 1.0, 1.0, False)
    reply = {"status": "ok", "response": {"data": {"statuses": [{"error": "Insufficient margin to place order."}]}}}
    with pytest.raises(OrderRejected, match="margin"):
        venue.ioc_order("BTC", True, 0.001, 50_500, False)


def test_rejected_increase_does_not_delay_the_close(tmp_path):
    v = FakeVenue()
    t = [NOW]
    bot, _ = live_bot(tmp_path, v, clock=lambda: t[0])
    bot.start()
    bot.step()
    v.pos[TARGET] = {"BTC": 20.0}
    t[0] += 10
    bot.step()
    real = v.ioc_order

    def no_margin(coin, is_buy, size, px, reduce_only):
        if not reduce_only:
            raise OrderRejected("Insufficient margin to place order.")
        return real(coin, is_buy, size, px, reduce_only)

    v.ioc_order = no_margin
    v.pos[TARGET] = {"BTC": 40.0}
    t[0] += 10
    bot.step()  # the increase is rejected: buying more BTC pauses for 60 s
    v.pos[TARGET] = {}
    t[0] += 10
    bot.step()  # the close must not wait for that pause
    assert "BTC" not in v.pos[ME]


def test_old_back_off_does_not_carry_over_to_a_new_trade(tmp_path):
    v = FakeVenue()
    v.reject = "Insufficient margin to place order."
    t = [NOW]
    bot, inbox = live_bot(tmp_path, v, clock=lambda: t[0])
    bot.start()
    bot.step()
    v.pos[TARGET] = {"BTC": 20.0}
    for _ in range(4):  # rejected again and again: the pause grows
        t[0] += 2_000
        bot.step()
    v.pos[TARGET] = {}
    t[0] += 10
    bot.step()
    v.pos[TARGET] = {"BTC": 20.0}  # days later: a new trade
    t[0] += 86_400
    bot.step()
    assert bot._cooldown[("BTC", False)][1] == 60  # starts from the first pause again
    assert sum("REJECTED" in m for m in inbox.msgs) == 2  # and the user hears about it again


def test_close_all_keeps_going_after_a_network_error(tmp_path):
    import requests

    v = FakeVenue()
    v.pos[TARGET] = {"BTC": 20.0, "ETH": 100.0}
    bot, inbox = live_bot(tmp_path, v)
    bot.start()
    bot.step()
    real, fails = v.ioc_order, {"BTC": 1}

    def flaky(coin, *a):
        if fails.get(coin):
            fails[coin] -= 1
            raise requests.ReadTimeout("slow")
        return real(coin, *a)

    v.ioc_order = flaky
    bot.close_all_requested = True
    bot.step()
    assert v.pos[ME] == {} and bot.paused
    assert any("all of the bot's trades are closed" in m for m in inbox.msgs)


def test_stop_loss_retries_an_unfilled_close_with_a_wider_limit(tmp_path, monkeypatch):
    monkeypatch.setattr("copytrader.bot.STOP_CONFIRM_GAP", 0.0)  # readings come ms apart here
    v = FakeVenue()
    v.pos[TARGET] = {"BTC": 20.0}
    cfg = make_cfg(tmp_path, stop_equity_usd=4_000)
    bot = CopyTrader(cfg, v)
    bot.start()
    bot.step()
    v.equity[ME] = 3_500
    prices, real = [], v.ioc_order

    def thin_book(coin, is_buy, size, px, reduce_only):
        prices.append(px)
        return 0.0 if len(prices) == 1 else real(coin, is_buy, size, px, reduce_only)

    v.ioc_order = thin_book
    bot.step()
    with pytest.raises(SystemExit):
        bot.step()
    assert v.pos[ME] == {} and prices == [49_500.0, 49_000.0]  # 1% below the mid, then 2%


def test_copies_are_closed_when_the_target_balance_reads_zero(tmp_path):
    v = FakeVenue()
    bot, _ = live_bot(tmp_path, v)
    bot.start()
    bot.step()
    v.pos[TARGET] = {"BTC": 20.0}
    bot.step()
    v.pos[TARGET], v.equity[TARGET] = {}, 0.0  # liquidated, or closed and moved the money to Spot
    bot.step()
    assert "BTC" not in v.pos[ME]


def test_zero_balance_reading_does_not_size_from_capital(tmp_path):
    v = FakeVenue()
    v.equity[ME] = 300.0
    v.pos[TARGET] = {"BTC": 20.0}
    bot, _ = live_bot(tmp_path, v, capital_usd=500.0)
    bot.start()
    bot.step()
    held = v.pos[ME]["BTC"]
    v.equity[ME] = 0.0
    bot.step()
    assert v.pos[ME]["BTC"] == held


def test_restart_below_stop_closes_the_bots_positions(tmp_path, monkeypatch):
    monkeypatch.setattr("copytrader.bot.STOP_CONFIRM_GAP", 0.0)  # readings come ms apart here
    v = FakeVenue()
    v.pos[TARGET] = {"BTC": 20.0}
    cfg = make_cfg(tmp_path, stop_equity_usd=4_000)
    first = CopyTrader(cfg, v)
    first.start()
    first.step()
    v.equity[ME] = 3_500  # fell while the bot was off
    again = CopyTrader(cfg, v)
    again.start()  # holds positions: no refusal, the stop-loss takes over
    again.step()
    with pytest.raises(SystemExit):
        again.step()
    assert v.pos[ME] == {} and State.load(cfg.state_file).stopped


def test_leaves_your_own_position_alone_when_the_target_trades_it(tmp_path):
    v = FakeVenue()
    v.pos[ME] = {"SOL": 5.0}  # opened by hand
    bot, inbox = live_bot(tmp_path, v)
    bot.start()
    bot.step()
    v.pos[TARGET] = {"SOL": 1_000.0, "ETH": 100.0}
    bot.step()
    bot.step()
    assert v.pos[ME]["SOL"] == 5.0 and v.pos[ME]["ETH"] == pytest.approx(0.6)
    assert sum("the bot did not open it" in m for m in inbox.msgs) == 1
    v.pos[TARGET] = {"ETH": 100.0}
    bot.step()
    assert v.pos[ME]["SOL"] == 5.0


def test_share_just_above_the_minimum_is_still_copied():
    target = {"ETH": Position("ETH", 1.0, 2, True)}
    mids = {"ETH": 3_000.0}
    ratio = 11.002 / 3_000  # $11.002, rounds down to $10.80 at ETH's 0.0001 step
    want = desired_positions(target, ratio, mids, 1_000, 2.0, 0, {"ETH"}, set(), min_usd=11, sz_decimals={"ETH": 4})
    orders = plan_orders(want, {}, {"ETH"}, mids, ASSETS, 11, 0.10)
    assert len(orders) == 1 and orders[0].size * 3_000 >= 11


def test_raising_to_the_minimum_respects_the_coin_cap():
    target = {"ETH": Position("ETH", 1.0, 2, True)}
    want = desired_positions(target, 5 / 3_000, {"ETH": 3_000.0}, 1_000, 2.0, 8.0, {"ETH"}, set(), min_usd=11, sz_decimals={"ETH": 4})
    assert abs(want["ETH"]) * 3_000 <= 8.0


def test_paused_notice_is_not_repeated_for_small_size_changes(tmp_path):
    v = FakeVenue()
    bot, inbox = live_bot(tmp_path, v)
    bot.start()
    bot.step()
    bot.paused = True
    v.pos[TARGET] = {"BTC": 20.0}
    for i in range(5):
        v.equity[TARGET] = 1_000_000.0 * (1 + 0.001 * i)  # the order size changes a little every check
        bot.step()
    assert sum("NOT sent" in m for m in inbox.msgs) == 1


def test_pause_is_saved_when_the_bot_stops_before_the_next_check(tmp_path):
    v = FakeVenue()
    bot, _ = live_bot(tmp_path, v)
    bot.start()
    bot.start = lambda: None
    steps, real_step = [], bot.step

    def step():
        steps.append(1)
        real_step()
        bot.paused = True  # /pause arrives right after a check

    bot.step = step
    bot._sleep = lambda seconds, stop_flag: None
    bot.run(lambda: len(steps) >= 1)
    assert State.load(tmp_path / "state.json").paused


def test_long_outage_does_not_crash_the_loop(tmp_path):
    bot = CopyTrader(make_cfg(tmp_path, poll_seconds=10.0), FakeVenue())
    failures = [0]

    def broken():
        failures[0] += 1
        raise ConnectionError("down")

    bot.step = broken
    bot._sleep = lambda seconds, stop_flag: None
    bot.run(lambda: failures[0] >= 1_100)  # 2**1024 used to overflow a float here
    assert failures[0] == 1_100


def test_profit_is_hidden_until_deposits_are_known(tmp_path):
    v = FakeVenue()
    v.equity[ME] = 484.91
    t = [NOW]
    bot, _ = live_bot(tmp_path, v, clock=lambda: t[0])

    def ledger_down(address, start_ms):
        raise ConnectionError("ledger down")

    v.ledger = ledger_down
    bot.start()
    bot.step()
    assert bot.snapshot["profit"] is None  # not known: shown as unknown, not as a number
    del v.ledger
    t[0] += 10
    bot.step()
    assert bot.snapshot["profit"] == pytest.approx(0)
    v.ledger_rows = [_send(t[0] * 1000 + 500, OTHER, ME, 590.10)]
    v.equity[ME] = 484.91 + 590.10
    t[0] += 2
    bot.step()
    assert bot.snapshot["profit"] is None  # balance jumped, deposits not re-read yet: no wrong profit
    t[0] += 4
    bot.step()
    assert bot.snapshot["profit"] == pytest.approx(0)  # re-read right after the jump, not 30 s later


def test_expiry_warning_is_sent_once_when_several_thresholds_have_passed(tmp_path):
    v = FakeVenue()
    t = [NOW]
    bot, inbox = live_bot(tmp_path, v, clock=lambda: t[0])
    v.agent_list[0]["validUntil"] = (NOW + 0.9 * 86400) * 1000
    bot.start()
    for _ in range(3):
        t[0] += 6 * 3600 + 1
        bot.step()
    assert sum("expires in" in m for m in inbox.msgs) == 1


def test_target_open_message_says_when_a_coin_is_not_copied(tmp_path):
    v = FakeVenue()
    bot, inbox = live_bot(tmp_path, v, coins_block=frozenset({"BTC"}))
    bot.start()
    bot.step()
    v.pos[TARGET] = {"BTC": 20.0}
    bot.step()
    text = "\n".join(inbox.msgs)
    assert "New trade: BTC" in text and "Not copied" in text and "You:" not in text


@pytest.mark.parametrize("content", [b"null", b"[]", b'{"owned": 5}', b"\xff\xfe{"])
def test_state_file_of_the_wrong_shape_is_reported_as_damaged(tmp_path, content):
    (tmp_path / "state.json").write_bytes(content)
    with pytest.raises(SystemExit, match="damaged"):
        State.load(tmp_path / "state.json")


def test_telegram_ignores_commands_sent_while_the_bot_was_off(monkeypatch):
    from copytrader import telegram as tgm

    tg = tgm.Telegram("123:" + "x" * 35, "42")
    now = tgm.time.time()
    polls = []

    def call(method, http_timeout=None, **p):
        if method != "getUpdates":
            return True
        polls.append(p.get("offset"))
        if p.get("offset") == -1:
            raise tgm.TelegramError("Telegram unreachable at start")
        tg._stop.set()
        return [
            {"update_id": 1, "message": {"chat": {"id": 42}, "date": int(now) - 3_600, "text": "/closeall confirm"}},
            {"update_id": 2, "message": {"chat": {"id": 42}, "date": int(now), "text": "/status"}},
        ]

    monkeypatch.setattr(tg, "_call", call)
    got = []
    tg._poller(lambda text: got.append(text) or "ok")
    assert got == ["/status"]
    queued = [tg._outbox.get_nowait()[0] for _ in range(tg._outbox.qsize())]
    assert any("sent while the bot was off" in m and "/closeall confirm" in m for m in queued)


def test_telegram_setup_skips_messages_from_before_it_started(monkeypatch, capsys):
    from copytrader import telegram as tgm

    now = tgm.time.time()

    def call(self, method, http_timeout=None, **p):
        if method == "getMe":
            return {"username": "mybot"}
        if p.get("offset") == -1:
            raise tgm.TelegramError("skip failed")
        return [
            {"update_id": 1, "message": {"chat": {"id": 999}, "date": int(now) - 3_600, "text": "/start", "from": {"first_name": "Stranger"}}},
            {"update_id": 2, "message": {"chat": {"id": 42}, "date": int(now), "text": "hi", "from": {"first_name": "Me", "username": "me"}}},
        ]

    monkeypatch.setattr(tgm.Telegram, "_call", call)
    assert tgm.find_chat_id("123:" + "x" * 35) == 42
    assert "@me" in capsys.readouterr().out


def test_telegram_message_is_sent_even_if_the_bot_never_started(monkeypatch):
    from copytrader.telegram import Telegram

    tg = Telegram("123:" + "x" * 35, "42")
    calls = []
    monkeypatch.setattr(tg, "_call", lambda method, http_timeout=None, **p: calls.append((method, p.get("text"))) or True)
    tg.send("Bot could not start: state.json is damaged")
    tg.stop()
    assert calls == [("sendMessage", "Bot could not start: state.json is damaged")]


def test_telegram_proxy_is_given_on_every_request(monkeypatch):
    from copytrader.telegram import Telegram

    proxy = "socks5://127.0.0.1:1080"
    tg = Telegram("123:" + "x" * 35, "1", proxy=proxy)
    seen = {}

    class Reply:
        def json(self):
            return {"ok": True, "result": {"username": "mybot"}}

    def post(url, **kw):
        seen.update(kw)
        return Reply()

    monkeypatch.setattr(tg._session, "post", post)
    assert tg.check() == "mybot" and seen["proxies"] == {"https": proxy, "http": proxy}


def test_feed_reconnects_when_pings_go_unanswered_and_backs_off(monkeypatch):
    from copytrader import feed

    class QuietSocket:
        def __init__(self):
            self.sent = []

        def send(self, text):
            self.sent.append(text)

        def settimeout(self, seconds):
            pass

        def recv(self):
            raise feed.websocket.WebSocketTimeoutException("quiet")

        def close(self):
            pass

    f = feed.FillFeed("wss://x/ws", TARGET, lambda: None)
    sockets, waits = [], []

    def connect(url, timeout):
        if len(sockets) == 2:
            f._stop.set()
            raise ConnectionError("done")
        sockets.append(QuietSocket())
        return sockets[-1]

    monkeypatch.setattr(feed.websocket, "create_connection", connect)
    monkeypatch.setattr(f._stop, "wait", lambda seconds: waits.append(seconds) or f._stop.is_set())
    f._run()
    assert len(sockets) == 2 and sockets[0].sent[1:] == ['{"method": "ping"}']  # one ping, then reconnect
    assert waits[:2] == [1.0, 2.0]  # short-lived connections do not reset the back-off


def test_env_file_last_line_wins_and_quoted_values_may_have_comments(tmp_path, monkeypatch):
    monkeypatch.setattr("os.environ", {})
    env = tmp_path / ".env"
    env.write_text(
        f"TARGET_ADDRESS={TARGET}\nHL_ACCOUNT_ADDRESS={ME}\nHL_SECRET_KEY={'a' * 64}\nDRY_RUN=false\n"
        'STATE_FILE="my state.json" # keep\nTELEGRAM_CHAT_ID=۰۴۲\nLOG_FILE=\nDRY_RUN=true\n'
    )
    env.chmod(0o600)
    cfg, warnings = load_config(env)
    assert cfg.dry_run  # the line added at the bottom wins
    assert cfg.state_file == Path("my state.json") and cfg.log_file == Path("copytrader.log")
    assert cfg.telegram_chat_id == "42"
    assert any("DRY_RUN is set more than once" in w for w in warnings) and not any("a" * 64 in w for w in warnings)


@pytest.mark.parametrize("line,name", [("STOP_EQUITY_USD=nan", "STOP_EQUITY_USD"), ("MAX_TOTAL_LEVERAGE=nan", "MAX_TOTAL_LEVERAGE"), ("MIN_ORDER_USD=inf", "MIN_ORDER_USD"), ("HL_NETWORK=test", "HL_NETWORK")])
def test_settings_that_would_silently_misbehave_are_refused(tmp_path, monkeypatch, line, name):
    monkeypatch.setattr("os.environ", {})
    env = tmp_path / ".env"
    env.write_text(f"TARGET_ADDRESS={TARGET}\nHL_ACCOUNT_ADDRESS={ME}\n{line}\n")
    env.chmod(0o600)
    with pytest.raises(ConfigError, match=name):
        load_config(env)



# ---------------- percentage stop-loss ----------------


def test_percentage_stop_follows_deposits_and_needs_two_spaced_readings(tmp_path):
    v = FakeVenue()
    v.equity[ME] = 1000.0
    v.pos[TARGET] = {"BTC": 20.0}
    t = [NOW]
    bot, inbox = live_bot(tmp_path, v, clock=lambda: t[0], stop_loss_pct=0.25, stop_equity_usd=0.0)
    bot.start(); bot.step()
    assert bot.stop_level() == pytest.approx(750)
    v.ledger_rows = [_send(NOW * 1000 + 1_000, OTHER, ME, 500.0)]  # deposit: level moves up
    v.equity[ME] = 1500.0; t[0] += 60; bot.step()
    assert bot.stop_level() == pytest.approx(1125)
    v.equity[ME] = 1100.0  # a real loss below the new level
    t[0] += 60; bot.step()           # first reading
    t[0] += 1; bot.step()            # 1 s later (live feed): not counted as the second
    assert not bot.state.stopped
    t[0] += 5
    with pytest.raises(SystemExit):
        bot.step()                   # second reading, 6 s after the first
    assert bot.state.stopped and "STOP-LOSS" in "\n".join(inbox.msgs) and "$1,125.00" in "\n".join(inbox.msgs)


def test_withdrawal_does_not_trigger_the_percentage_stop(tmp_path):
    v = FakeVenue()
    v.equity[ME] = 1075.0
    t = [NOW]
    bot, _ = live_bot(tmp_path, v, clock=lambda: t[0], stop_loss_pct=0.25, stop_equity_usd=0.0)
    bot.start(); bot.step()
    v.ledger_rows = [{"time": NOW * 1000 + 1_000, "delta": {"type": "withdraw", "usdc": "699.0", "fee": "1.0"}}]
    v.equity[ME] = 375.0  # balance falls because money was taken out, not lost
    for _ in range(4):
        t[0] += 10; bot.step()
    assert not bot.state.stopped and bot.stop_level() == pytest.approx(375 * 0.75)


def test_status_shows_the_percentage_stop(tmp_path):
    from copytrader.telegram import make_handler

    v = FakeVenue(); v.equity[ME] = 1075.0
    bot, _ = live_bot(tmp_path, v, stop_loss_pct=0.25, stop_equity_usd=0.0)
    bot.start(); bot.step()
    assert "Stop-loss at: $806.25 (after losing 25% of what you put in)" in make_handler(bot)("/status")


# ---------------- unified accounts ----------------


def _unified(v, total, btc, lev=2):
    """Unified account: accountValue is only the margin inside the position, USDC total is everything."""
    v.mode = "unifiedAccount"
    v.spot_usdc = lambda address: total if address == TARGET else 0.0
    v.pos[TARGET] = {"BTC": btc} if btc else {}
    v.equity[TARGET] = btc * v.mid["BTC"] / lev


def test_unified_target_partial_sell_is_copied(tmp_path):
    v = FakeVenue()
    bot = CopyTrader(make_cfg(tmp_path, max_total_leverage=2.0), v)
    _unified(v, 1_000_000.0, 40.0)  # all in: $2M of BTC at 2x
    bot.start(); bot.step()
    assert v.pos[ME]["BTC"] == pytest.approx(0.24, rel=1e-3)
    _unified(v, 1_000_000.0, 22.4)  # sells 44%
    bot.step()
    assert v.pos[ME]["BTC"] == pytest.approx(0.24 * 0.56, rel=1e-3)
    _unified(v, 1_000_000.0, 0)
    bot.step()
    assert "BTC" not in v.pos[ME]


def test_unified_target_small_trade_stays_small(tmp_path):
    v = FakeVenue()
    bot = CopyTrader(make_cfg(tmp_path, target_include_spot=True), v)  # must not count Spot twice
    _unified(v, 1_000_000.0, 2.0)  # $100k position on $1M
    bot.start(); bot.step()
    assert v.pos[ME]["BTC"] * 50_000 == pytest.approx(600, rel=1e-2)  # 10% of our 6000


# ---------------- scary cases ----------------


class Clock:
    def __init__(self): self.t = NOW
    def __call__(self): return self.t


def _guarded(tmp_path, v, **kw):
    c = Clock()
    base = dict(max_total_leverage=2.0, hold_hours=24.0, max_margin_pct=0.70, exchange_stop=True, stop_loss_pct=0.25, multiplier=0.5)
    bot, inbox = live_bot(tmp_path, v, clock=c, **{**base, **kw})
    return bot, inbox, c


def _run(bot, c, seconds=10):
    c.t += seconds
    return bot.step()


def _all_in(tmp_path, **kw):
    """Target all in: $2M of BTC on $1M. We hold half of that share: $6,000 of BTC = 0.12."""
    v = FakeVenue(); _unified(v, 1_000_000.0, 40.0)
    bot, inbox, c = _guarded(tmp_path, v, **kw)
    bot.start(); _run(bot, c); _run(bot, c)
    assert v.pos[ME]["BTC"] == pytest.approx(0.12, rel=1e-3)
    v.orders.clear()
    return v, bot, inbox, c


def test_target_deposit_does_not_make_us_sell(tmp_path):
    v, bot, inbox, c = _all_in(tmp_path)  # 0.12 BTC of their 40 on $1M
    _unified(v, 2_000_000.0, 40.0)  # deposits $1M, does not trade
    for _ in range(30): _run(bot, c, 3600)  # also not after 24 hours
    assert v.orders == []
    assert sum("added money" in m for m in inbox.msgs) == 1  # told once
    _unified(v, 2_000_000.0, 50.0); _run(bot, c)  # adds 10 BTC: only that is copied, at the new balance
    assert v.pos[ME]["BTC"] == pytest.approx(0.12 + 10 * 0.5 * 6_000 / 2_000_000, rel=1e-2)
    _unified(v, 2_000_000.0, 25.0); _run(bot, c)  # sells half: so do we
    assert v.pos[ME]["BTC"] == pytest.approx((0.12 + 0.015) / 2, rel=1e-2)


def test_target_sell_and_close_after_a_deposit_are_copied_at_once(tmp_path):
    v, bot, _, c = _all_in(tmp_path)
    _unified(v, 2_000_000.0, 40.0); _run(bot, c, 3600)
    _unified(v, 2_000_000.0, 36.0); _run(bot, c)  # sells 10%
    assert v.pos[ME]["BTC"] == pytest.approx(0.108, rel=1e-2)
    _unified(v, 2_000_000.0, 0); _run(bot, c)
    assert "BTC" not in v.pos[ME]


def test_target_withdrawal_does_not_make_us_buy(tmp_path):
    v = FakeVenue(); _unified(v, 2_000_000.0, 40.0)
    bot, inbox, c = _guarded(tmp_path, v)
    bot.start(); _run(bot, c); _run(bot, c); v.orders.clear()
    have = v.pos[ME]["BTC"]
    _unified(v, 1_200_000.0, 40.0)  # takes $800k out, does not trade
    for _ in range(50): _run(bot, c, 60)
    assert v.orders == [] and v.pos[ME]["BTC"] == have
    assert sum("took money out" in m for m in inbox.msgs) == 1


def test_small_balance_swings_send_no_message_and_no_order(tmp_path):
    v, bot, inbox, c = _all_in(tmp_path)
    for _ in range(5):
        _unified(v, 970_000.0, 40.0)
        for _ in range(10): _run(bot, c, 30)
        _unified(v, 1_000_000.0, 40.0)
        for _ in range(10): _run(bot, c, 30)
    assert v.orders == [] and not any("money" in m for m in inbox.msgs)


def test_price_swings_of_the_target_are_not_reported_as_money_moved(tmp_path):
    v, bot, inbox, c = _all_in(tmp_path)
    for pnl in (-150_000.0, 50_000.0, -150_000.0):  # their trades lose and win: balance moves, cash does not
        v.target_upnl = pnl; _unified(v, 1_000_000.0 + pnl, 40.0)
        for _ in range(10): _run(bot, c, 30)
    assert v.orders == [] and not any("money" in m for m in inbox.msgs)
    v.target_upnl = 0.0; _unified(v, 600_000.0, 40.0)  # takes $400k out
    for _ in range(10): _run(bot, c, 30)
    assert v.orders == [] and sum("took money out" in m for m in inbox.msgs) == 1
    assert "$1,000,000 → $600,000" in inbox.msgs[-1]


def test_kept_size_survives_a_restart_and_a_balance_change_while_off(tmp_path):
    v, bot, _, c = _all_in(tmp_path)
    _unified(v, 2_000_000.0, 40.0); _run(bot, c)  # deposits $1M
    _unified(v, 500_000.0, 40.0)  # while the bot is off: takes $1.5M out
    again = CopyTrader(bot.cfg, v, clock=c)
    again.start()
    for _ in range(30): c.t += 3600; again.step()
    assert v.orders == [] and v.pos[ME]["BTC"] == pytest.approx(0.12, rel=1e-3)
    _unified(v, 500_000.0, 45.0); again.step()  # adds 5 BTC: copied at the $500k balance
    assert v.pos[ME]["BTC"] == pytest.approx(0.12 + 5 * 0.5 * 6_000 / 500_000, rel=1e-2)


def _deposit(v, c, amount, balance):
    """Put money in (or take it out): it shows in the ledger and in the balance."""
    row = _send(c.t * 1000 + 1_000, OTHER, ME, amount) if amount > 0 else _send(c.t * 1000 + 1_000, ME, OTHER, -amount)
    v.ledger_rows = [*v.ledger_rows, row]; v.equity[ME] = balance


def test_your_deposit_does_not_grow_an_open_copy(tmp_path):
    v, bot, inbox, c = _all_in(tmp_path)
    _deposit(v, c, 6_000.0, 12_000.0)
    for _ in range(30): _run(bot, c, 3600)  # also not after the 24 hours
    assert v.orders == [] and v.pos[ME]["BTC"] == pytest.approx(0.12, rel=1e-3)
    assert sum("You added $6,000.00" in m for m in inbox.msgs) == 1


def test_after_your_deposit_only_what_the_target_adds_uses_the_new_money(tmp_path):
    v, bot, _, c = _all_in(tmp_path)
    _deposit(v, c, 6_000.0, 12_000.0); _run(bot, c); _run(bot, c)
    _unified(v, 1_000_000.0, 50.0); _run(bot, c); _run(bot, c)  # +10 BTC; full share of 10 BTC is now 0.06
    assert v.pos[ME]["BTC"] == pytest.approx(0.18, rel=1e-2)
    _unified(v, 1_000_000.0, 25.0); _run(bot, c); _run(bot, c)  # sells half: so do we
    assert v.pos[ME]["BTC"] == pytest.approx(0.09, rel=1e-2)
    _unified(v, 1_000_000.0, 0); _run(bot, c); _run(bot, c)
    assert "BTC" not in v.pos[ME] and bot.state.share == {}
    _unified(v, 1_000_000.0, 40.0); _run(bot, c)  # the next trade uses all the money
    assert v.pos[ME]["BTC"] == pytest.approx(0.24, rel=1e-2)


def test_a_flip_after_your_deposit_uses_the_full_balance(tmp_path):
    v, bot, _, c = _all_in(tmp_path)
    _deposit(v, c, 6_000.0, 12_000.0); _run(bot, c); _run(bot, c)
    v.pos[TARGET] = {"BTC": -40.0}; _run(bot, c); _run(bot, c)
    assert v.pos[ME]["BTC"] == pytest.approx(-0.24, rel=1e-2)


def test_deposit_while_the_bot_is_off_and_restart_after_it(tmp_path):
    v, bot, _, c = _all_in(tmp_path)
    _deposit(v, c, 6_000.0, 12_000.0); c.t += 600
    for _ in range(2):
        bot = CopyTrader(bot.cfg, v, clock=c); bot.start()
        for _ in range(30): _run(bot, c, 3600)
        assert v.orders == [] and bot.state.share["BTC"][0] == pytest.approx(0.5, rel=1e-2)


def test_taking_the_deposit_out_again_changes_nothing(tmp_path):
    v, bot, _, c = _all_in(tmp_path)
    _deposit(v, c, 6_000.0, 12_000.0); _run(bot, c); _run(bot, c)
    _deposit(v, c, -3_000.0, 9_000.0); _run(bot, c); _run(bot, c)
    _deposit(v, c, -3_000.0, 6_000.0)
    for _ in range(30): _run(bot, c, 3600)
    assert v.orders == []
    _deposit(v, c, -3_000.0, 3_000.0); _run(bot, c); _run(bot, c)  # now above our share: smaller at once
    assert v.pos[ME]["BTC"] == pytest.approx(0.06, rel=1e-2)


@pytest.mark.parametrize("ledger_first", [True, False])
def test_deposit_that_shows_in_two_steps_does_not_grow_the_copy(tmp_path, ledger_first):
    v, bot, _, c = _all_in(tmp_path)
    row = _send(c.t * 1000 + 1_000, OTHER, ME, 6_000.0)
    if ledger_first: v.ledger_rows = [row]
    else: v.equity[ME] = 12_000.0
    _run(bot, c, 31)
    _unified(v, 1_000_000.0, 50.0); _run(bot, c, 2)  # the target adds at the worst moment
    assert v.orders == []
    v.ledger_rows = [row]; v.equity[ME] = 12_000.0
    for _ in range(30): _run(bot, c, 3600)
    assert v.pos[ME]["BTC"] == pytest.approx(0.18, rel=1e-2)


def test_many_small_deposits_add_up(tmp_path):
    v, bot, _, c = _all_in(tmp_path)
    for i in range(1, 31):
        _deposit(v, c, 100.0, 6_000.0 + 100.0 * i)
        for _ in range(3): _run(bot, c, 1800)
    for _ in range(30): _run(bot, c, 3600)
    assert v.orders == []


def test_unreadable_ledger_delays_adds_only_for_a_minute(tmp_path):
    v, bot, _, c = _all_in(tmp_path)
    def broken(*a): raise ConnectionError("down")
    v.ledger = broken; v.equity[ME] = 6_300.0
    _unified(v, 1_000_000.0, 60.0); _run(bot, c, 31)
    assert v.orders == []
    for _ in range(8): _run(bot, c)
    assert v.pos[ME]["BTC"] == pytest.approx(0.06 * 6.3 / 6 * 3, rel=2e-2)


def test_new_copy_size_applies_at_once(tmp_path):
    v, bot, _, c = _all_in(tmp_path)
    half = CopyTrader(dataclasses.replace(bot.cfg, multiplier=0.25), v, clock=c)
    half.start(); _run(half, c)
    assert v.pos[ME]["BTC"] == pytest.approx(0.06, rel=1e-2)


def test_one_empty_answer_does_not_close_a_real_one_does(tmp_path):
    v, bot, _, c = _all_in(tmp_path)
    real, n = v.user_state, {"left": 1}
    def flaky(address):
        s = real(address)
        if address == TARGET and n["left"]:
            n["left"] -= 1; s["assetPositions"] = []
        return s
    v.user_state = flaky
    _run(bot, c)
    assert n["left"] == 0 and v.orders == []
    _unified(v, 1_000_000.0, 0); _run(bot, c)
    assert "BTC" not in v.pos[ME]


def test_closed_outside_the_bot_is_not_bought_back(tmp_path):
    v, bot, inbox, c = _all_in(tmp_path)
    v.pos[ME] = {}  # exchange stop fired, liquidated, or closed by hand
    for _ in range(5): _run(bot, c)
    assert v.orders == [] and bot.state.ignored == {"BTC": "long"} and v.live_stops == {}
    assert any("NOT reopen" in m for m in inbox.msgs)
    _unified(v, 1_000_000.0, 0); _run(bot, c)
    _unified(v, 1_000_000.0, 40.0); _run(bot, c)  # a new trade is copied again
    assert v.pos[ME]["BTC"] > 0.1


def test_close_all_then_resume_does_not_buy_back(tmp_path):
    v, bot, inbox, c = _all_in(tmp_path)
    bot.close_all_requested = True; _run(bot, c)
    assert "BTC" not in v.pos[ME] and v.live_stops == {}
    bot.paused = False; v.orders.clear()
    for _ in range(3): _run(bot, c)
    assert v.orders == [] and "will not reopen BTC" in "\n".join(inbox.msgs)


def test_margin_never_passes_the_limit(tmp_path):
    v = FakeVenue(); v.mode = "unifiedAccount"
    v.spot_usdc = lambda a: 1_000_000.0 if a == TARGET else 0.0
    real = v.user_state
    def state(address):  # our positions at 2x, with the margin they use
        s = real(address)
        if address == ME:
            s["marginSummary"]["totalMarginUsed"] = str(sum(abs(q) * v.mid[k] / 2 for k, q in v.pos[ME].items()))
        return s
    v.user_state = state
    v.pos[TARGET] = {"BTC": 40.0}
    bot, inbox, c = _guarded(tmp_path, v)
    bot.start(); _run(bot, c); _run(bot, c)
    v.pos[TARGET] = {"BTC": 80.0}  # raised leverage and doubled: 4x their balance
    for _ in range(5): _run(bot, c)
    used = v.pos[ME]["BTC"] * 50_000 / 2
    assert 0.65 * 6_000 < used <= 0.70 * 6_000
    assert sum("limit allows" in m for m in inbox.msgs) <= 2


def test_sudden_low_target_balance_needs_a_second_reading(tmp_path):
    v = FakeVenue(); _unified(v, 1_000_000.0, 0)
    bot, _, c = _guarded(tmp_path, v)
    bot.start(); _run(bot, c)
    v.pos[TARGET] = {"BTC": 1.0}
    v.spot_usdc = lambda a: 50_000.0 if a == TARGET else 0.0  # bad reading
    _run(bot, c)
    assert v.orders == []
    v.spot_usdc = lambda a: 1_000_000.0 if a == TARGET else 0.0
    _run(bot, c)
    assert v.pos[ME]["BTC"] * 50_000 == pytest.approx(150, rel=0.01)  # 5% of theirs, half size


def test_exchange_stop_follows_the_position(tmp_path):
    v, bot, _, c = _all_in(tmp_path)
    (coin, is_buy, size, px), = v.live_stops.values()
    # $6,000 balance, $6,000 of BTC, stop at $4,500: a 25% fall, plus 1% so the bot itself acts first
    assert (coin, is_buy, size) == ("BTC", False, v.pos[ME]["BTC"]) and px == pytest.approx(50_000 * 0.74, rel=5e-3)
    n = len(v.stop_log)
    for _ in range(40): _run(bot, c)
    assert len(v.stop_log) == n  # left alone while nothing changes
    v.live_stops.clear(); _run(bot, c, 400)
    assert len(v.live_stops) == 1  # lost: placed again
    _unified(v, 1_000_000.0, 20.0); _run(bot, c)
    assert [s[2] for s in v.live_stops.values()] == [v.pos[ME]["BTC"]]
    bot.paused = True; v.live_stops.clear(); _run(bot, c, 400)
    assert len(v.live_stops) == 1  # also protected while paused
    bot.paused = False; _unified(v, 1_000_000.0, 0); _run(bot, c)
    assert v.live_stops == {}


def test_exchange_stop_for_a_short_and_refusal_never_stops_trading(tmp_path):
    v = FakeVenue(); _unified(v, 1_000_000.0, 40.0); v.pos[TARGET] = {"BTC": -40.0}
    bot, inbox, c = _guarded(tmp_path, v)
    good = v.stop_order
    def refuse(*a): raise OrderRejected("nope")
    v.stop_order = refuse
    bot.start(); _run(bot, c); _run(bot, c)
    assert v.pos[ME]["BTC"] < 0 and sum("backup stop" in m for m in inbox.msgs) == 1
    v.stop_order = good; _run(bot, c, 120)
    (_, is_buy, _, px), = v.live_stops.values()
    assert is_buy and px == pytest.approx(50_000 * 1.26, rel=5e-3)


def test_stop_loss_also_clears_the_exchange_stop(tmp_path):
    v, bot, _, c = _all_in(tmp_path)
    v.equity[ME] = 4_400.0
    _run(bot, c)
    with pytest.raises(SystemExit):
        _run(bot, c)
    assert "BTC" not in v.pos[ME] and v.live_stops == {}


# ---------------- message style ----------------


def test_one_message_per_trade_says_what_the_trader_and_you_did(tmp_path):
    v = FakeVenue(); bot, inbox = live_bot(tmp_path, v)
    bot.start(); bot.step(); inbox.msgs.clear()
    v.pos[TARGET] = {"BTC": -20.0}; bot.step()
    assert len(inbox.msgs) == 1
    assert "New trade: BTC SHORT" in inbox.msgs[0] and "Trader: opened $1,000,000" in inbox.msgs[0] and "You: opened BTC SHORT, $6,000.00" in inbox.msgs[0]
    v.pos[TARGET] = {}; bot.step()  # closing a short is a BUY: say "closed", never "bought"
    assert len(inbox.msgs) == 2 and "You: closed BTC SHORT" in inbox.msgs[1] and "BUY" not in inbox.msgs[1]


def test_trade_news_is_sent_even_when_our_order_breaks(tmp_path):
    v = FakeVenue(); bot, inbox = live_bot(tmp_path, v)
    bot.start(); bot.step(); inbox.msgs.clear()
    def down(*a, **k): raise ConnectionError("down")
    v.ioc_order = down
    v.pos[TARGET] = {"BTC": 20.0}
    with pytest.raises(ConnectionError):
        bot.step()
    assert len(inbox.msgs) == 1 and "New trade: BTC LONG" in inbox.msgs[0]


def test_bold_is_rendered_and_everything_else_is_escaped():
    from copytrader.telegram import _to_html
    assert _to_html("**A & B**\n<html> 502") == "<b>A &amp; B</b>\n&lt;html&gt; 502"


def test_message_telegram_cannot_format_is_sent_as_plain_text():
    from copytrader import telegram as tgm
    tg = tgm.Telegram("123:" + "x" * 35, "42"); sent = []
    def call(method, http_timeout=None, **p):
        if "parse_mode" in p: raise tgm.TelegramError("sendMessage: Bad Request: can't parse entities")
        sent.append(p["text"])
    tg._call = call
    tg._post("**Hi** there", {})
    assert sent == ["Hi there"]


def test_positions_and_result_show_real_numbers(tmp_path):
    from copytrader.telegram import _pos_lines
    row = {"coin": "BTC", "size": -0.00816, "entry": 47054.2, "value": 381.20, "upnl": 2.76, "leverage": 3, "mode": "cross"}
    text = "\n".join(_pos_lines([row], True, 1074.62, "your"))
    assert "**BTC SHORT** (earns when the price goes down)" in text and "Profit: **+$2.76** (+0.7%)" in text
    assert "Price: $47,054.20 → $46,715.69 now" in text and "Leverage: **0.35x** real (trade is 35% of your balance)\nLeverage setting: 3x" in text
    both = "\n".join(_pos_lines([row, {**row, "coin": "ETH"}], True, 1074.62, "their"))
    assert "Real leverage of all trades: **0.71x**" in both and "of their balance" in both
    assert "Loss: **-$5.00**" in "\n".join(_pos_lines([{**row, "upnl": -5.0}], True, 1074.62, "your"))
    bot, _ = live_bot(tmp_path, FakeVenue()); bot.snapshot = {"mine": [row]}
    from copytrader.logic import Order
    assert "about +$2.89 profit" in bot._result(Order("BTC", True, 0.00816, True, "target closed"), 46700.0)
    assert bot._result(Order("BTC", False, 0.001, False, "increase"), 46700.0) == ""


# ---------------- account mode switched while the bot runs ----------------


def test_switching_your_account_to_unified_is_not_a_loss(tmp_path):
    """Real case: the account went from default to unified mode. Perps then showed only the margin of the
    open trades, and with the old mode remembered for 5 minutes the bot took that for the balance and
    fired the stop-loss."""
    v = FakeVenue()
    v.pos[TARGET] = {"BTC": 20.0}
    t = [NOW]
    bot, inbox = live_bot(tmp_path, v, clock=lambda: t[0], stop_loss_pct=0.25)
    bot.start()
    bot.step()
    assert v.pos[ME]["BTC"] == pytest.approx(0.12)
    sent = len(v.orders)
    t[0] += 60  # well inside the 5 minutes the mode is remembered
    v.my_mode = "unifiedAccount"
    v.spot = 6_000.0  # all the money is in Spot now
    v.equity[ME] = 1_300.0  # Perps shows only what the open trade uses
    for _ in range(3):
        t[0] += 6
        bot.step()
    assert not bot.state.stopped
    assert v.pos[ME]["BTC"] == pytest.approx(0.12)
    assert len(v.orders) == sent  # nothing sold either
    assert bot.snapshot["my_equity"] == pytest.approx(6_000.0)
    assert any("account mode changed" in m for m in inbox.msgs)


def test_a_real_fall_still_fires_the_stop_loss_in_the_same_mode(tmp_path):
    v = FakeVenue()
    v.pos[TARGET] = {"BTC": 20.0}
    t = [NOW]
    bot, _ = live_bot(tmp_path, v, clock=lambda: t[0], stop_loss_pct=0.25)
    bot.start()
    bot.step()
    t[0] += 60
    v.equity[ME] = 1_300.0  # a real loss: the mode did not change
    t[0] += 6
    bot.step()
    t[0] += 6
    with pytest.raises(SystemExit):
        bot.step()
    assert bot.state.stopped


def test_target_switching_to_unified_does_not_make_copies_bigger(tmp_path):
    v = FakeVenue()
    v.pos[TARGET] = {"BTC": 20.0}
    t = [NOW]
    bot, _ = live_bot(tmp_path, v, clock=lambda: t[0])
    bot.start()
    bot.step()
    sent = len(v.orders)
    t[0] += 60
    v.mode = "unifiedAccount"
    v.target_spot = 1_000_000.0  # the target's money, now in Spot
    v.equity[TARGET] = 50_000.0  # Perps shows only the margin of their trade
    for _ in range(3):
        t[0] += 6
        bot.step()
    assert len(v.orders) == sent
    assert v.pos[ME]["BTC"] == pytest.approx(0.12)


def test_switching_your_account_back_from_unified_is_not_a_loss(tmp_path):
    v = FakeVenue()
    v.my_mode = "unifiedAccount"
    v.spot = 6_000.0
    v.equity[ME] = 1_300.0  # Perps shows only the margin in unified mode
    v.pos[TARGET] = {"BTC": 20.0}
    t = [NOW]
    bot, inbox = live_bot(tmp_path, v, clock=lambda: t[0], stop_loss_pct=0.25)
    bot.start()
    bot.step()
    assert v.pos[ME]["BTC"] == pytest.approx(0.12)
    sent = len(v.orders)
    t[0] += 60
    v.my_mode = "default"  # the money goes back to Perps, Spot is empty
    v.spot = 0.0
    v.equity[ME] = 6_000.0
    for _ in range(3):
        t[0] += 6
        bot.step()
    assert not bot.state.stopped
    assert len(v.orders) == sent
    assert bot.snapshot["my_equity"] == pytest.approx(6_000.0)
    assert any("account mode changed" in m for m in inbox.msgs)


def test_one_stale_mode_answer_does_not_fire_the_stop_loss(tmp_path):
    """A node that has not seen the switch yet answers 'default' once: the readings that count toward
    the stop-loss read the mode again, so the stop-loss must still not fire."""
    v = FakeVenue()
    v.pos[TARGET] = {"BTC": 20.0}
    t = [NOW]
    bot, _ = live_bot(tmp_path, v, clock=lambda: t[0], stop_loss_pct=0.25)
    bot.start()
    bot.step()
    t[0] += 60
    v.my_mode, v.spot, v.equity[ME] = "unifiedAccount", 6_000.0, 1_300.0
    v.stale_modes = ["default"]
    for _ in range(4):
        t[0] += 6
        bot.step()
    assert not bot.state.stopped
    assert v.pos[ME]["BTC"] == pytest.approx(0.12)
    assert bot.snapshot["my_equity"] == pytest.approx(6_000.0)


def test_target_stale_mode_answer_is_corrected_on_the_next_check(tmp_path):
    v = FakeVenue()
    v.pos[TARGET] = {"BTC": 20.0}
    t = [NOW]
    bot, _ = live_bot(tmp_path, v, clock=lambda: t[0])
    bot.start()
    bot.step()
    t[0] += 60
    v.mode, v.target_spot, v.equity[TARGET] = "unifiedAccount", 1_000_000.0, 50_000.0
    v.stale_modes = ["default"]
    t[0] += 6
    bot.step()
    t[0] += 6
    bot.step()
    assert bot._target_mode == "unifiedAccount"
    assert bot.snapshot["target_equity"] == pytest.approx(1_000_000.0)


def test_mode_request_failing_does_not_block_copying_a_close(tmp_path):
    v = FakeVenue()
    v.pos[TARGET] = {"BTC": 20.0, "ETH": 100.0}
    t = [NOW]
    bot, _ = live_bot(tmp_path, v, clock=lambda: t[0])
    bot.start()
    bot.step()
    assert "BTC" in v.pos[ME]
    t[0] += 60
    del v.pos[TARGET]["BTC"]
    v.equity[TARGET] = 900_000.0  # they closed at a loss: a jump in their balance
    v.mode_error = RuntimeError("timeout")
    t[0] += 6
    bot.step()  # must not raise
    assert "BTC" not in v.pos[ME]


def test_switch_back_between_two_requests_does_not_sell(tmp_path):
    """The switch lands after the account was read and before Spot was: the bot must not mix the two."""
    v = FakeVenue()
    v.my_mode, v.spot, v.equity[ME] = "unifiedAccount", 6_000.0, 1_300.0
    v.pos[TARGET] = {"BTC": 20.0}
    t = [NOW]
    bot, _ = live_bot(tmp_path, v, clock=lambda: t[0])
    bot.start()
    bot.step()
    sent = len(v.orders)
    t[0] += 60
    real = v.user_state
    def user_state(address):
        st = real(address)
        if address == ME and v.my_mode == "unifiedAccount":
            v.my_mode, v.spot, v.equity[ME] = "default", 0.0, 6_000.0  # switched right after this answer
        return st
    v.user_state = user_state
    for _ in range(3):
        t[0] += 6
        bot.step()
    assert len(v.orders) == sent
    assert bot.snapshot["my_equity"] == pytest.approx(6_000.0)


def test_jumpy_target_balance_does_not_flood_mode_requests(tmp_path):
    v = FakeVenue()
    v.pos[TARGET] = {"BTC": 20.0}
    t = [NOW]
    bot, _ = live_bot(tmp_path, v, clock=lambda: t[0])
    bot.start()
    bot.step()
    t[0] += 10
    before = v.mode_calls
    for i in range(60):  # one minute of checks 1 s apart, the balance swinging 6% each time
        t[0] += 1
        v.equity[TARGET] = 1_000_000.0 * (1.06 if i % 2 else 0.94)
        bot.step()
    assert v.mode_calls - before <= 4


def test_dry_run_sizes_a_unified_account_from_its_whole_balance(tmp_path):
    v = FakeVenue()
    v.my_mode, v.spot, v.equity[ME] = "unifiedAccount", 6_000.0, 1_300.0
    v.pos[TARGET] = {"BTC": 20.0}
    bot = CopyTrader(make_cfg(tmp_path, dry_run=True, secret_key=""), v, clock=lambda: NOW)
    bot.start()
    bot.step()
    assert bot.snapshot["my_equity"] == pytest.approx(6_000.0)
    assert bot.sim["BTC"].size == pytest.approx(0.12)


def test_unified_flows_count_spot_sends_but_not_own_moves():
    from copytrader.logic import net_perp_flows
    other = "0x" + "9" * 40
    led = [
        {"time": 1, "delta": {"type": "send", "user": ME, "destination": other, "sourceDex": "spot", "destinationDex": "", "token": "USDC", "usdcValue": "3000", "fee": "1", "feeToken": "USDC"}},
        {"time": 2, "delta": {"type": "send", "user": other, "destination": ME, "sourceDex": "", "destinationDex": "spot", "token": "USDC", "usdcValue": "500", "fee": "0", "feeToken": ""}},
        {"time": 3, "delta": {"type": "send", "user": ME, "destination": ME, "sourceDex": "", "destinationDex": "spot", "token": "USDC", "usdcValue": "700"}},
        {"time": 4, "delta": {"type": "spotTransfer", "user": other, "destination": ME, "token": "USDC", "usdcValue": "100", "fee": "0"}},
        {"time": 5, "delta": {"type": "accountClassTransfer", "usdc": "200", "toPerp": False}},
    ]
    assert net_perp_flows(led, ME, 0, unified=True) == pytest.approx(-3001 + 500 + 100)
    assert net_perp_flows(led, ME, 0) == pytest.approx(-700 - 200)  # default mode: only the Perps side


# ---------------- whole-code review: wrong answers, restarts, money moving ----------------


def _once(fn, first):
    """Answer `first` on the first call for the target, then the real thing."""
    calls = [0]
    def wrapped(address):
        if address == TARGET:
            calls[0] += 1
            if calls[0] == 1:
                return first
        return fn(address)
    return wrapped


def test_one_empty_target_answer_does_not_release_an_ignored_coin(tmp_path):
    v = FakeVenue()
    v.pos[TARGET] = {"BTC": 20.0}  # held before the start: not copied
    bot = CopyTrader(make_cfg(tmp_path, copy_existing=False), v)
    bot.start(); bot.step()
    real = v.user_state
    v.user_state = _once(real, {"marginSummary": {"accountValue": "1000000"}, "assetPositions": []})
    bot.step()
    v.user_state = real
    bot.step()
    assert v.orders == [] and bot.state.ignored == {"BTC": "long"}


def test_start_reads_the_target_twice_before_choosing_what_to_ignore(tmp_path):
    v = FakeVenue()
    v.pos[TARGET] = {"BTC": 20.0}
    v.user_state = _once(v.user_state, {"marginSummary": {"accountValue": "1000000"}, "assetPositions": []})
    bot = CopyTrader(make_cfg(tmp_path, copy_existing=False), v)
    bot.start(); bot.step()
    assert v.orders == [] and bot.state.ignored == {"BTC": "long"}


def _withdraw_row(t_ms, usd):
    return {"time": t_ms, "delta": {"type": "withdraw", "usdc": str(usd), "fee": "0"}}


def test_restart_with_the_ledger_down_keeps_the_saved_deposits(tmp_path):
    """You took $700 out earlier. After a restart the ledger cannot be read: counting $0 taken out would put the
    stop level at $750 on a $375 balance and close everything."""
    v = FakeVenue(); v.equity[ME] = 1_000.0
    v.pos[TARGET] = {"BTC": 20.0}
    t = [NOW]
    bot, _ = live_bot(tmp_path, v, clock=lambda: t[0], stop_loss_pct=0.25)
    bot.start(); bot.step()
    v.ledger_rows = [_withdraw_row(NOW * 1000 + 1, 700)]
    v.withdrawn[ME] = 700; v.equity[ME] = 375.0
    for _ in range(3):
        t[0] += 40; bot.step()
    assert bot.state.flows_seen == pytest.approx(-700) and not bot.state.stopped
    def down(*a):
        raise TimeoutError("ledger")
    v.ledger = down
    again, _ = live_bot(tmp_path, v, clock=lambda: t[0], stop_loss_pct=0.25)
    again.start()  # must not refuse: the level is $225, not $750
    assert again.stop_level() == pytest.approx(225.0)
    for _ in range(3):
        t[0] += 6; again.step()
    assert not again.state.stopped


def test_mode_switch_does_not_move_the_stop_level(tmp_path):
    """Default mode: you moved $3,000 from Perps to Spot and bought a token with it, then switched to unified.
    Read again in unified mode the move would stop counting and lift the level from $2,250 to $4,500."""
    v = FakeVenue()
    v.pos[TARGET] = {"BTC": 20.0}
    t = [NOW]
    bot, _ = live_bot(tmp_path, v, clock=lambda: t[0], stop_loss_pct=0.25)
    bot.start(); bot.step()
    v.ledger_rows = [{"time": NOW * 1000 + 1, "delta": {"type": "send", "user": ME, "destination": ME, "sourceDex": "", "destinationDex": "spot", "token": "USDC", "usdcValue": "3000"}}]
    v.withdrawn[ME] = 3_000; v.equity[ME] = 3_000.0
    for _ in range(3):
        t[0] += 40; bot.step()
    assert bot.stop_level() == pytest.approx(2_250.0)
    v.my_mode, v.spot, v.equity[ME] = "unifiedAccount", 3_000.0, 700.0  # the token is not USDC: not counted
    for _ in range(4):
        t[0] += 40; bot.step()
    assert not bot.state.stopped and bot.stop_level() == pytest.approx(2_250.0)
    assert bot.snapshot["my_equity"] == pytest.approx(3_000.0)
    again, _ = live_bot(tmp_path, v, clock=lambda: t[0], stop_loss_pct=0.25)  # and after a restart
    again.start(); t[0] += 40; again.step()
    assert again.stop_level() == pytest.approx(2_250.0)


def test_withdrawal_late_in_the_ledger_does_not_fire_the_stop_loss(tmp_path):
    v = FakeVenue()
    v.pos[TARGET] = {"BTC": 20.0}
    t = [NOW]
    bot, _ = live_bot(tmp_path, v, clock=lambda: t[0], stop_loss_pct=0.25)
    bot.start(); bot.step()
    v.withdrawn[ME] = 3_500; v.equity[ME] = 2_500.0  # below the $4,500 level, but the trades lost nothing
    for _ in range(5):  # 30 s with no ledger row yet
        t[0] += 6; bot.step()
    v.ledger_rows = [_withdraw_row(NOW * 1000 + 1, 3_500)]
    for _ in range(3):
        t[0] += 6; bot.step()
    assert not bot.state.stopped
    assert bot.stop_level() == pytest.approx(1_875.0)


def test_deposit_seen_in_the_ledger_first_does_not_fire_the_stop_loss(tmp_path):
    v = FakeVenue()
    v.pos[TARGET] = {"BTC": 20.0}
    t = [NOW]
    bot, _ = live_bot(tmp_path, v, clock=lambda: t[0], stop_loss_pct=0.25)
    bot.start(); bot.step()
    v.ledger_rows = [{"time": NOW * 1000 + 1, "delta": {"type": "deposit", "usdc": "5000"}}]
    t[0] += 31; bot.step()  # deposits read again: the level is now $8,250 while the balance still shows $6,000
    for _ in range(3):
        t[0] += 6; bot.step()
    v.equity[ME] = 11_000.0; v.withdrawn[ME] = -5_000
    t[0] += 6; bot.step()
    assert not bot.state.stopped


def test_flip_does_not_open_the_other_side_when_the_close_failed(tmp_path):
    v = FakeVenue()
    v.pos[TARGET] = {"BTC": 20.0}
    bot, _ = live_bot(tmp_path, v)
    bot.start(); bot.step()
    real = v.ioc_order
    def ioc(coin, is_buy, size, limit_px, reduce_only):
        if reduce_only:
            raise OrderRejected("busy")
        return real(coin, is_buy, size, limit_px, reduce_only)
    v.ioc_order = ioc
    v.pos[TARGET] = {"BTC": -20.0}
    v.orders.clear()
    bot.step()
    assert v.orders == [] and v.pos[ME]["BTC"] == pytest.approx(0.12)


def test_one_coin_failing_does_not_hold_back_another_close(tmp_path):
    v = FakeVenue()
    v.pos[TARGET] = {"BTC": 20.0, "ETH": 100.0}
    bot, _ = live_bot(tmp_path, v)
    bot.start(); bot.step()
    assert "BTC" in v.pos[ME] and "ETH" in v.pos[ME]
    real = v.ioc_order
    def ioc(coin, *a):
        if coin == "BTC":
            raise TimeoutError("no answer")
        return real(coin, *a)
    v.ioc_order = ioc
    v.pos[TARGET] = {}
    with pytest.raises(TimeoutError):
        bot.step()
    assert "ETH" not in v.pos[ME]


def test_close_all_and_resume_wake_the_loop(tmp_path):
    from copytrader.telegram import make_handler
    v = FakeVenue()
    bot, _ = live_bot(tmp_path, v)
    h = make_handler(bot)
    h("/closeall confirm")
    assert bot.close_all_requested and bot.wake.is_set()
    bot.wake.clear(); bot.paused = True
    h("/resume")
    assert bot.wake.is_set()


def test_config_refuses_values_that_cannot_work(tmp_path, monkeypatch):
    monkeypatch.setattr("os.environ", {})
    env = tmp_path / ".env"
    env.write_text(f"TARGET_ADDRESS={TARGET}\nHL_ACCOUNT_ADDRESS={ME}\nDRY_RUN=false\nHL_SECRET_KEY={'a' * 64}\n")
    env.chmod(0o600)
    load_config(env)
    for k, val, msg in [("MAX_COIN_LEVERAGE", "2.5", "whole"), ("COPY_MULTIPLIER", "0", "COPY_MULTIPLIER"), ("MIN_ORDER_USD", "10", "MIN_ORDER_USD")]:
        monkeypatch.setenv(k, val)
        with pytest.raises(ConfigError, match=msg):
            load_config(env)
        monkeypatch.delenv(k)


def test_ledger_reads_every_page():
    from copytrader.bot import HyperliquidVenue
    rows = [{"time": 1000 + i // 3, "hash": f"h{i}", "delta": {"i": i}} for i in range(1300)]
    class Info:
        def post(self, path, body):
            return [r for r in rows if r["time"] >= body["startTime"]][:500]
    v = HyperliquidVenue.__new__(HyperliquidVenue)
    v._info = Info()
    got = HyperliquidVenue.ledger.__get__(v)  # bound without connecting
    v.__dict__["info"] = v._info
    assert len({r["hash"] for r in got("x", 0)}) == 1300


# ---------------- target under TARGET_MIN_BALANCE_USD ----------------

def _low_floor(tmp_path):
    """We copy 0.12 BTC of a $1M target; new trades stop under a $100k target balance."""
    v = FakeVenue(); _unified(v, 1_000_000.0, 40.0)
    bot, inbox, c = _guarded(tmp_path, v, target_min_balance_usd=100_000.0)
    bot.start(); _run(bot, c); _run(bot, c)
    assert v.pos[ME]["BTC"] == pytest.approx(0.12, rel=1e-3)
    v.orders.clear()
    return v, bot, inbox, c


def test_target_gambling_a_small_balance_opens_nothing(tmp_path):
    v, bot, inbox, c = _low_floor(tmp_path)
    _unified(v, 100.0, 0)  # closes BTC and takes all but $100 out
    for _ in range(10): _run(bot, c, 60)
    assert "BTC" not in v.pos[ME]  # their close is still copied
    assert bot.state.target_low and sum("New trades STOPPED" in m for m in inbox.msgs) == 1
    v.orders.clear()
    _unified(v, 100.0, 0.08, lev=40)  # $4,000 of BTC on $100: a 40x gamble
    for _ in range(10): _run(bot, c, 60)
    assert v.orders == [] and "BTC" not in v.pos[ME]
    _unified(v, 1_000_000.0, 40.0)  # money back: still stopped until /resume
    for _ in range(5): _run(bot, c, 60)
    assert v.orders == [] and bot.state.target_low


def test_target_under_the_limit_still_has_its_sells_copied(tmp_path):
    v, bot, _, c = _low_floor(tmp_path)
    _unified(v, 50_000.0, 1.0)  # sells most of it and withdraws
    for _ in range(5): _run(bot, c, 60)
    assert v.orders and all(ro for *_, ro in v.orders)  # only reduce-only sells
    assert 0 < v.pos[ME]["BTC"] < 0.12
    _unified(v, 50_000.0, 2.0)  # adds again
    have = v.pos[ME]["BTC"]
    for _ in range(5): _run(bot, c, 60)
    assert v.pos[ME]["BTC"] == have


def test_resume_after_the_target_is_back_copies_again(tmp_path):
    from copytrader.telegram import make_handler
    v, bot, inbox, c = _low_floor(tmp_path)
    _unified(v, 100.0, 0)
    for _ in range(3): _run(bot, c, 60)
    assert bot.state.target_low
    handle = make_handler(bot)
    _unified(v, 1_000_000.0, 40.0)
    assert "RESUMED" in handle("/resume")
    _run(bot, c, 60)
    assert not bot.state.target_low and v.pos[ME]["BTC"] == pytest.approx(0.12, rel=1e-2)


def test_resume_while_still_under_the_limit_stops_again(tmp_path):
    from copytrader.telegram import make_handler
    v, bot, inbox, c = _low_floor(tmp_path)
    _unified(v, 100.0, 0)
    for _ in range(3): _run(bot, c, 60)
    handle = make_handler(bot)
    assert "still under your limit" in handle("/resume")
    _unified(v, 100.0, 0.08, lev=40)
    for _ in range(3): _run(bot, c, 60)
    assert "BTC" not in v.pos[ME] and bot.state.target_low


def test_one_low_reading_under_the_limit_does_not_latch(tmp_path):
    v, bot, inbox, c = _low_floor(tmp_path)
    v.spot_usdc = lambda a: 90_000.0 if a == TARGET else 0.0  # one bad reading
    _run(bot, c, 10)
    v.spot_usdc = lambda a: 1_000_000.0 if a == TARGET else 0.0
    _run(bot, c, 10)
    assert not bot.state.target_low and not any("STOPPED" in m for m in inbox.msgs)


def test_stopped_new_trades_survive_a_restart(tmp_path):
    v, bot, inbox, c = _low_floor(tmp_path)
    _unified(v, 100.0, 0)
    for _ in range(3): _run(bot, c, 60)
    bot2, inbox2 = live_bot(tmp_path, v, clock=c, max_total_leverage=2.0, max_margin_pct=0.70, exchange_stop=True,
                            stop_loss_pct=0.25, multiplier=0.5, target_min_balance_usd=100_000.0)
    assert bot2.target_low
    _unified(v, 1_000_000.0, 40.0)
    bot2.start(); _run(bot2, c, 60)
    assert "BTC" not in v.pos[ME] and bot2.state.target_low  # the target is back, but you did not resume
    from copytrader.telegram import make_handler
    make_handler(bot2)("/resume")
    _run(bot2, c, 60)
    assert v.pos[ME]["BTC"] == pytest.approx(0.12, rel=1e-2)


def test_news_of_a_trade_not_copied_while_stopped_says_so(tmp_path):
    v, bot, inbox, c = _low_floor(tmp_path)
    _unified(v, 50_000.0, 1.0)
    for _ in range(3): _run(bot, c, 60)
    inbox.msgs.clear()
    _unified(v, 50_000.0, 2.0)  # adds while stopped
    _run(bot, c, 60)
    assert any("made bigger" in m and "new trades are stopped" in m for m in inbox.msgs)



def test_add_blocked_under_the_limit_is_copied_after_resume(tmp_path):
    """An add the bot did not copy while stopped must not be booked as copied, or /resume never copies it."""
    import dataclasses
    from copytrader.telegram import make_handler
    v, bot, _, c = _low_floor(tmp_path)  # 0.12 BTC of their 40 on $1M
    _unified(v, 50_000.0, 20.0)  # sells half and takes money out: we sell half
    for _ in range(3): _run(bot, c, 60)
    assert v.pos[ME]["BTC"] == pytest.approx(0.06, rel=1e-2)
    _unified(v, 50_000.0, 21.0)  # adds 1 BTC while under the limit: not copied
    for _ in range(3): _run(bot, c, 60)
    assert v.pos[ME]["BTC"] == pytest.approx(0.06, rel=1e-2)
    bot.cfg = dataclasses.replace(bot.cfg, target_min_balance_usd=10_000.0)  # you lower the limit, then resume
    make_handler(bot)("/resume")
    _run(bot, c, 10)
    assert v.pos[ME]["BTC"] == pytest.approx(0.06 + 1 * 0.5 * 6_000 / 50_000, rel=0.02)


def test_status_shows_the_money_not_used_by_trades_or_orders(tmp_path):
    from copytrader.telegram import make_handler
    v = FakeVenue(); _unified(v, 1_000_000.0, 40.0)
    v.spot_hold[TARGET] = 1_000_000.0 / 2 + 17_000.0  # their 2x margin, plus $17k held by waiting orders
    real = v.user_state
    def state(address):  # our account in default mode: Hyperliquid's withdrawable is what is free
        s = real(address)
        if address == ME:
            s["withdrawable"] = "5327.31"
        return s
    v.user_state = state
    bot, _ = live_bot(tmp_path, v)
    bot.start(); bot.step()
    st = make_handler(bot)("/status")
    assert "Free (not in trades or orders): $5,327.31" in st
    assert "Balance $1,000,000 · free $483,000 ·" in st


def test_free_money_of_our_unified_account_is_the_spot_balance_not_on_hold(tmp_path):
    v = FakeVenue(); v.my_mode = "unifiedAccount"; v.spot = 6_000.0
    v.spot_hold[ME] = 672.69
    v.pos[TARGET] = {"BTC": 20.0}
    bot, _ = live_bot(tmp_path, v)
    bot.start(); bot.step()
    assert bot.snapshot["my_free"] == pytest.approx(6_000.0 - 672.69)


def test_free_money_of_a_default_target_counting_spot_leaves_out_the_spot_hold(tmp_path):
    v = FakeVenue(); v.target_spot = 200_000.0; v.spot_hold[TARGET] = 50_000.0
    real = v.user_state
    def state(address):
        s = real(address)
        if address == TARGET:
            s["withdrawable"] = "300000"
        return s
    v.user_state = state
    bot, _ = live_bot(tmp_path, v, target_include_spot=True)
    bot.start(); bot.step()
    assert bot.snapshot["target_free"] == pytest.approx(300_000.0 + 150_000.0)


# ---------------- COPY_MULTIPLIER changed between runs ----------------

def _restart_with(tmp_path, v, c, multiplier):
    bot, inbox = live_bot(tmp_path, v, clock=c, max_total_leverage=2.0, max_margin_pct=0.70, exchange_stop=True,
                          stop_loss_pct=0.25, multiplier=multiplier)
    bot.start()
    return bot, inbox


def test_bigger_multiplier_keeps_open_copies_and_copies_new_adds_at_it(tmp_path):
    v, bot, _, c = _all_in(tmp_path)  # 0.12 BTC at multiplier 0.5
    bot2, inbox = _restart_with(tmp_path, v, c, 0.8)
    for _ in range(3): _run(bot2, c)
    assert v.orders == [] and v.pos[ME]["BTC"] == pytest.approx(0.12, rel=1e-3)  # nothing bought at today's price
    assert sum("Copy size changed: 0.5 → 0.8" in m for m in inbox.msgs) == 1
    _unified(v, 1_000_000.0, 50.0)  # they add 10 BTC: copied at the new size, 10 * 0.8 * 6000 / 1M
    for _ in range(3): _run(bot2, c)
    assert v.pos[ME]["BTC"] == pytest.approx(0.12 + 10 * 0.8 * 6_000 / 1_000_000, rel=0.02)


def test_bigger_multiplier_is_used_in_full_for_the_next_trade(tmp_path):
    v, bot, _, c = _all_in(tmp_path, max_total_leverage=4.0)
    bot2, _ = _restart_with(tmp_path, v, c, 0.8)
    _run(bot2, c)
    _unified(v, 1_000_000.0, 0)  # they close
    for _ in range(3): _run(bot2, c)
    assert "BTC" not in v.pos[ME]
    _unified(v, 1_000_000.0, 10.0)  # and open again
    for _ in range(3): _run(bot2, c)
    assert v.pos[ME]["BTC"] == pytest.approx(10 * 0.8 * 6_000 / 1_000_000, rel=0.02)


def test_smaller_multiplier_makes_open_copies_smaller_at_once(tmp_path):
    v, bot, _, c = _all_in(tmp_path)
    bot2, inbox = _restart_with(tmp_path, v, c, 0.25)
    for _ in range(3): _run(bot2, c)
    assert v.pos[ME]["BTC"] == pytest.approx(0.06, rel=0.02)
    assert sum("made smaller now" in m for m in inbox.msgs) == 1


def test_bigger_multiplier_and_your_withdrawal_together_still_copy_an_add_made_while_off(tmp_path):
    v, bot, _, c = _all_in(tmp_path)  # 0.12 BTC of their 40 at 0.5, on $6,000
    _unified(v, 1_000_000.0, 50.0)  # while the bot is off they add 10 BTC
    _deposit(v, c, -1_000.0, 5_000.0)  # and you take $1,000 out
    bot2, _ = _restart_with(tmp_path, v, c, 0.8)
    for _ in range(3): _run(bot2, c)
    assert v.pos[ME]["BTC"] == pytest.approx(0.12 + 10 * 0.8 * 5_000 / 1_000_000, rel=0.02)


# ---------------- the target's balance moves without a trade ----------------

def test_free_money_taken_out_then_a_small_fill_copies_only_the_fill(tmp_path):
    """$500k of BTC on $1M; they take all free money out ($120k left), then a waiting order adds 0.5 BTC.
    Only the 0.5 BTC is copied, at the new balance: not the whole jump their withdrawal made in the full share."""
    v = FakeVenue(); _unified(v, 1_000_000.0, 10.0)
    bot, inbox, c = _guarded(tmp_path, v, multiplier=0.8, max_coin_leverage=3)
    bot.start(); _run(bot, c); _run(bot, c)
    have = v.pos[ME]["BTC"]
    _unified(v, 120_000.0, 10.0)
    for _ in range(30): _run(bot, c, 3600)  # also not after 24 hours
    assert v.pos[ME]["BTC"] == pytest.approx(have, rel=1e-3)
    _unified(v, 120_000.0, 12.0)  # 2 BTC of waiting orders fill
    for _ in range(3): _run(bot, c)
    assert v.pos[ME]["BTC"] == pytest.approx(have + 2 * 0.8 * 6_000 / 120_000, rel=0.02)


def test_partial_fill_completes_while_the_target_balance_moves(tmp_path):
    v = FakeVenue(); _unified(v, 1_000_000.0, 0)
    bot, _, c = _guarded(tmp_path, v)
    bot.start(); _run(bot, c)
    v.fill_fraction = 0.5
    _unified(v, 1_000_000.0, 20.0); _run(bot, c)  # opens: only half fills
    v.fill_fraction = 1.0
    _unified(v, 1_010_000.0, 20.0); _run(bot, c)  # their balance moves a little meanwhile
    assert v.pos[ME]["BTC"] == pytest.approx(20 * 0.5 * 6_000 / 1_000_000, rel=0.02)


def test_your_loss_still_makes_copies_smaller(tmp_path):
    v, bot, _, c = _all_in(tmp_path)  # 0.12 BTC on $6,000
    _unified(v, 1_000_000.0, 40.0)
    v.equity[ME] = 4_500.0  # your balance falls 25%: as before, made smaller after BALANCE_CHANGE_WAIT_HOURS
    for _ in range(26): _run(bot, c, 3600)
    assert v.pos[ME]["BTC"] == pytest.approx(0.09, rel=0.02)


def test_one_wrong_target_balance_reading_sends_no_order(tmp_path):
    v, bot, _, c = _all_in(tmp_path)
    for bad in (300_000.0, 3_000_000.0):
        v.spot_usdc = lambda a, bad=bad: bad if a == TARGET else 0.0
        _run(bot, c, 30)
        v.spot_usdc = lambda a: 1_000_000.0 if a == TARGET else 0.0
        _run(bot, c, 30)
    assert v.orders == [] and v.pos[ME]["BTC"] == pytest.approx(0.12, rel=1e-3)


def test_bigger_multiplier_after_the_target_deposited_does_not_sell(tmp_path):
    v, bot, _, c = _all_in(tmp_path)  # 0.12 BTC of their 40 on $1M, at 0.5
    _unified(v, 2_000_000.0, 40.0); _run(bot, c)  # deposits $1M: we keep 0.12, above their share now
    bot2, _ = _restart_with(tmp_path, v, c, 0.8)
    for _ in range(3): _run(bot2, c)
    assert v.orders == [] and v.pos[ME]["BTC"] == pytest.approx(0.12, rel=1e-3)


@pytest.mark.parametrize("their_balance, yours_left, expected", [
    (500_000.0, 3_000.0, 0.06),  # they took money out first, then you take half of yours out
    (2_000_000.0, 4_500.0, 0.09),  # they put money in first, then you take a quarter out
])
def test_your_withdrawal_after_their_balance_moved_shrinks_by_your_part(tmp_path, their_balance, yours_left, expected):
    v, bot, _, c = _all_in(tmp_path)  # 0.12 BTC on $6,000
    _unified(v, their_balance, 40.0)
    for _ in range(3): _run(bot, c)
    _deposit(v, c, yours_left - 6_000.0, yours_left)
    for _ in range(3): _run(bot, c)
    assert v.pos[ME]["BTC"] == pytest.approx(expected, rel=0.02)


def test_smaller_multiplier_after_their_balance_moved_shrinks_by_its_part(tmp_path):
    v, bot, _, c = _all_in(tmp_path)  # 0.12 BTC at 0.5
    _unified(v, 500_000.0, 40.0)  # they take half out: we keep 0.12
    for _ in range(3): _run(bot, c)
    bot2, _ = _restart_with(tmp_path, v, c, 0.25)
    for _ in range(3): _run(bot2, c)
    assert v.pos[ME]["BTC"] == pytest.approx(0.06, rel=0.02)


def test_profit_from_a_closed_trade_is_not_reported_as_money_put_in(tmp_path):
    v = FakeVenue(); v.mode = "unifiedAccount"
    v.spot_usdc = lambda a: 1_000_000.0 if a == TARGET else 0.0
    v.pos[TARGET] = {"BTC": 20.0, "ETH": 100.0}
    bot, inbox, c = _guarded(tmp_path, v)
    bot.start(); _run(bot, c); _run(bot, c)
    v.target_upnl = 60_000.0; v.spot_usdc = lambda a: 1_060_000.0 if a == TARGET else 0.0  # ETH gains 6% of their account
    for _ in range(3): _run(bot, c)
    v.pos[TARGET] = {"BTC": 20.0}; v.target_upnl = 0.0  # and they close it: the profit moves into their cash
    for _ in range(3): _run(bot, c)
    v.spot_usdc = lambda a: 1_065_000.0 if a == TARGET else 0.0  # a small move later
    for _ in range(3): _run(bot, c)
    assert not any("added money" in m for m in inbox.msgs)


def test_an_add_near_the_leverage_cap_cuts_the_other_coins_at_once(tmp_path):
    """Found by the stress test: the add was copied, the cuts that make room for it waited 24 hours."""
    v = FakeVenue(); v.mode = "unifiedAccount"
    v.spot_usdc = lambda a: 1_000_000.0 if a == TARGET else 0.0
    v.pos[TARGET] = {"BTC": 40.0, "ETH": 300.0}  # $2.9M on $1M: our copy sits at the 2x cap
    bot, _, c = _guarded(tmp_path, v, multiplier=1.0)
    bot.start(); _run(bot, c); _run(bot, c)
    v.pos[TARGET] = {"BTC": 40.0, "ETH": 600.0}  # they add ETH
    _run(bot, c)
    expo = sum(abs(s) * v.mid[k] for k, s in v.pos[ME].items())
    assert expo <= 2.0 * 6_000 * 1.10 + 1


def test_a_flip_is_closed_while_their_balance_reads_zero(tmp_path):
    v = FakeVenue(); v.mode = "unifiedAccount"
    te = [1_000_000.0]
    v.spot_usdc = lambda a: te[0] if a == TARGET else 0.0
    v.pos[TARGET] = {"BTC": 20.0}
    bot, _, c = _guarded(tmp_path, v)
    bot.start(); _run(bot, c); _run(bot, c)
    assert v.pos[ME]["BTC"] > 0
    te[0] = 0.0; v.pos[TARGET] = {"BTC": -20.0}  # they flip while their balance reads $0
    for _ in range(3): _run(bot, c, 10)
    assert v.pos[ME].get("BTC", 0.0) == 0.0


def test_a_price_move_that_moves_both_balances_sends_no_order(tmp_path):
    """Prices move: their balance and yours move by the same share. The copy is still the right size: no order, ever."""
    v, bot, _, c = _all_in(tmp_path)  # 0.12 BTC on $6,000; they hold 40 BTC on $1M
    for move in (0.12, -0.12):
        v.target_upnl = 1_000_000.0 * move
        v.spot_usdc = lambda a, m=move: 1_000_000.0 * (1 + m) if a == TARGET else 0.0
        v.equity[ME] = 6_000.0 * (1 + move)
        for _ in range(30): _run(bot, c, 3600)  # also after 24 hours
        assert v.orders == [], move


def test_upgrade_with_a_wait_from_the_old_version_keeps_the_size(tmp_path):
    """state.json from before `scale`: they deposited, the old wait still runs. Today's size is where we start."""
    v, bot, _, c = _all_in(tmp_path)
    _unified(v, 2_000_000.0, 40.0)
    st = bot.state
    st.scale.clear(); st.scale_cash = st.scale_te = 0.0; st.hold["BTC"] = c.t - 23 * 3600; st.save(bot.cfg.state_file)
    again = CopyTrader(bot.cfg, v, clock=c)
    again.start()
    for _ in range(5): c.t += 3600; again.step()
    assert v.orders == [] and v.pos[ME]["BTC"] == pytest.approx(0.12, rel=1e-3)


def test_their_withdrawal_does_not_open_a_coin_that_was_too_small_to_copy(tmp_path):
    v = FakeVenue(); v.mode = "unifiedAccount"
    te = [1_000_000.0]
    v.spot_usdc = lambda a: te[0] if a == TARGET else 0.0
    v.pos[TARGET] = {}
    bot, _, c = _guarded(tmp_path, v)
    bot.start(); _run(bot, c)
    v.pos[TARGET] = {"ETH": 1.0}  # $3,000: our share $9, under the $11 minimum
    for _ in range(3): _run(bot, c)
    assert "ETH" not in v.pos[ME]
    te[0] = 400_000.0  # they take money out: the share would be $22.50
    for _ in range(5): _run(bot, c, 60)
    assert "ETH" not in v.pos[ME]
