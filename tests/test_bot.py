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


class FakeVenue:
    """In-memory exchange: orders fill instantly at the mid unless told otherwise."""

    signer_address = "0x" + "3" * 40  # the API wallet

    def __init__(self):
        self.agent_list = [{"name": "copybot", "address": self.signer_address, "validUntil": (NOW + 100 * 86400) * 1000}]
        self.spot = 0.0
        self.mid = {"BTC": 50_000.0, "ETH": 3_000.0, "SOL": 150.0}
        self.equity = {ME: 6_000.0, TARGET: 1_000_000.0}
        self.pos = {ME: {}, TARGET: {}}
        self.orders = []
        self.leverage_calls = []
        self.fill_fraction = 1.0
        self.reject = None

    def assets(self):
        return dict(ASSETS)

    def agents(self, address):
        assert address == ME
        return self.agent_list

    def spot_usdc(self, address):
        return self.spot

    role = {"role": "user"}

    def user_role(self, address):
        return self.role

    def user_state(self, address):
        return {
            "marginSummary": {"accountValue": str(self.equity[address])},
            "assetPositions": [pos_json(c, s) for c, s in self.pos[address].items() if s != 0],
        }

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


def test_emergency_stop_closes_and_persists(tmp_path):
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
    assert any("all of the bot's positions are closed" in m for m in inbox.msgs)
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
    assert "Target OPENED ETH long" in text and "Target FLIPPED ETH to short" in text and "Target CLOSED ETH short" in text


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
    assert "BTC LONG" in h("/positions")
    assert "PAUSED" in h("/pause") and bot.paused
    assert "Already paused" in h("/pause")
    assert "RESUMED" in h("/resume@mybot") and not bot.paused
    text, buttons = h("/closeall")
    assert "/closeall confirm" in text and not bot.close_all_requested
    assert buttons["inline_keyboard"][0][0]["callback_data"].startswith("closeall:")
    # keyboard buttons work like the commands
    assert "Balance" in h("💰 Status") and "YOUR positions" in h("📊 Positions")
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
    assert "Target OPENED BTC long" in text and "Too small to copy" in text and "$0.45" in text
    assert v.orders == []
    v.pos[TARGET] = {"BTC": 0.2, "ETH": 100.0}  # $300,000: our share is $13.50
    bot.step()
    assert "Your copy: ~$13.50" in "\n".join(inbox.msgs)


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
    assert "copying at the minimum order" in "\n".join(inbox.msgs)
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
    assert "Profit since bot start: +$3.00" in status and "You added since start: +$590.10" in status
    # the start point survives a restart
    again = CopyTrader(make_cfg(tmp_path), v, clock=lambda: t[0])
    assert again.state.start_equity == pytest.approx(484.91) and again.state.start_ms == NOW * 1000
