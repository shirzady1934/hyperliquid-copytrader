"""Telegram: push notifications and a few commands to check on the bot from your phone.

Only messages from TELEGRAM_CHAT_ID are obeyed; everyone else is ignored.
"""

from __future__ import annotations

import html
import logging
import queue
import re
import threading
import time
from datetime import datetime
from typing import TYPE_CHECKING, Any, Callable

import requests

if TYPE_CHECKING:
    from .bot import CopyTrader

log = logging.getLogger("copytrader.telegram")

MAX_LEN = 4000  # Telegram's limit is 4096 characters
CLOCK_SLACK_SECONDS = 30  # a command dated earlier than the bot's start minus this was sent while it was off

HELP = """❓ **What the buttons do**

💰 **Status**: your balance and profit
📊 **Positions**: your trades and the trader's
⏸ **Pause**: stop copying, your trades stay open
▶️ **Resume**: start copying again
🛑 **Close all**: close your trades and pause (asks first)

⬆️ **LONG** earns when the price goes up
⬇️ **SHORT** earns when the price goes down

The same work as commands: /status /positions /pause /resume /closeall /help"""

# Keyboard that stays at the bottom of the chat. Sent with every message, so it comes back
# even if you hide it or clear the chat.
MAIN_KEYBOARD = {
    "keyboard": [
        [{"text": "💰 Status"}, {"text": "📊 Positions"}],
        [{"text": "⏸ Pause"}, {"text": "▶️ Resume"}],
        [{"text": "🛑 Close all"}, {"text": "❓ Help"}],
    ],
    "resize_keyboard": True,
    "is_persistent": True,
}
BUTTONS = {"status": "/status", "positions": "/positions", "pause": "/pause", "resume": "/resume", "close all": "/closeall", "help": "/help"}
CLOSEALL_BUTTON_SECONDS = 120  # a "Yes, close all" button older than this does nothing
MENU = [
    {"command": "status", "description": "Balance, profit, running or paused"},
    {"command": "positions", "description": "Your positions and the target's"},
    {"command": "pause", "description": "Stop placing new orders"},
    {"command": "resume", "description": "Start copying again"},
    {"command": "closeall", "description": "Close the bot's positions and pause"},
    {"command": "help", "description": "What the buttons do"},
]

Reply = "str | tuple[str, dict]"  # text, or text with its own buttons


class TelegramError(Exception):
    pass


class Telegram:
    def __init__(self, token: str, chat_id: str, proxy: str = "", timeout: float = 40):
        self._token = token
        self.chat_id = str(chat_id)
        self._session = requests.Session()
        # Passed on every request: Session.proxies would lose to HTTPS_PROXY/HTTP_PROXY from the environment.
        self._proxies = {"https": proxy, "http": proxy} if proxy else None
        self._timeout = timeout
        self._outbox: queue.Queue[tuple[str, dict] | None] = queue.Queue(maxsize=500)
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    # ---- HTTP -------------------------------------------------------------

    def _call(self, method: str, http_timeout: float | None = None, **params: Any) -> Any:
        """params go to Telegram as-is (note getUpdates has its own `timeout` param)."""
        url = f"https://api.telegram.org/bot{self._token}/{method}"
        try:
            r = self._session.post(url, json=params, timeout=http_timeout or self._timeout, proxies=self._proxies)
            data = r.json()
        except (requests.RequestException, ValueError) as e:
            # Request errors contain the URL, and the URL contains the token: never pass them on as-is.
            raise TelegramError(f"{type(e).__name__}: {str(e).replace(self._token, '<token>')}") from None
        if not data.get("ok"):
            raise TelegramError(f"{method}: {data.get('description', 'unknown error')}")
        return data["result"]

    def check(self) -> str:
        """Confirm the token works; returns the bot's @username."""
        return self._call("getMe", http_timeout=20)["username"]

    # ---- sending ----------------------------------------------------------

    def send(self, text: str, markup: dict | None = None) -> None:
        """Queue a message. Never blocks the trading loop."""
        try:
            self._outbox.put_nowait((text[:MAX_LEN], markup or MAIN_KEYBOARD))
        except queue.Full:
            log.warning("telegram outbox full, dropping a message")

    def _post(self, text: str, markup: dict, http_timeout: float = 20) -> None:
        params = dict(http_timeout=http_timeout, chat_id=self.chat_id, disable_web_page_preview=True, reply_markup=markup)
        try:
            self._call("sendMessage", text=_to_html(text), parse_mode="HTML", **params)
        except TelegramError as e:
            if "parse entities" not in str(e):
                raise
            self._call("sendMessage", text=text.replace("**", ""), **params)  # plain text is better than no message

    def _sender(self) -> None:
        while True:
            item = self._outbox.get()
            if item is None:
                return
            text, markup = item
            for attempt in range(5):
                try:
                    self._post(text, markup)
                    break
                except TelegramError as e:
                    wait = min(2**attempt * 2, 30)
                    log.warning("telegram send failed (%s), retry in %ss", e, wait)
                    if self._stop.wait(wait) and attempt >= 1:
                        break  # shutting down: one more try was made, do not hold up the exit
                except Exception:  # never let one message stop every later one
                    log.exception("telegram: could not send a message")
                    break
            else:
                log.error("telegram: dropped a message after 5 tries")
            time.sleep(0.05)  # stay far under Telegram's rate limit

    # ---- receiving commands ----------------------------------------------

    def _reply(self, handle: Callable[[str], Any], text: str) -> None:
        try:
            reply = handle(text)
        except Exception as e:  # a bad command must not kill the poller
            log.exception("telegram command failed")
            reply = f"Error: {type(e).__name__}"
        if isinstance(reply, tuple):
            self.send(*reply)
        elif reply:
            self.send(reply)

    def _on_button(self, handle: Callable[[str], Any], cq: dict[str, Any]) -> None:
        """A tap on a button under a message (only the close-all confirmation has them)."""
        msg = cq.get("message") or {}
        chat = str((msg.get("chat") or {}).get("id", ""))
        try:
            self._call("answerCallbackQuery", http_timeout=20, callback_query_id=cq["id"])
        except TelegramError as e:
            log.debug("telegram: %s", e)
        if chat != self.chat_id:
            log.warning("telegram: ignoring button from unknown chat %s", chat)
            return
        try:  # remove the buttons so they cannot be tapped twice
            self._call("editMessageReplyMarkup", http_timeout=20, chat_id=self.chat_id, message_id=msg.get("message_id"), reply_markup={"inline_keyboard": []})
        except TelegramError as e:
            log.debug("telegram: %s", e)
        data = str(cq.get("data", ""))
        if data.startswith("closeall:"):
            try:
                age = time.time() - int(data.split(":", 1)[1])
            except ValueError:
                return
            if age > CLOSEALL_BUTTON_SECONDS:
                self.send("That button has expired. Tap 🛑 Close all again if you still want to close.")
            else:
                self._reply(handle, "/closeall confirm")
        elif data == "cancel":
            self.send("Cancelled. Nothing was closed.")

    def _poller(self, handle: Callable[[str], Any]) -> None:
        started = time.time()
        offset = None
        try:  # the "/" menu in the chat
            self._call("setMyCommands", http_timeout=20, commands=MENU)
        except TelegramError as e:
            log.debug("telegram: %s", e)
        # Skip commands sent while the bot was off, so an old /closeall is not run by surprise.
        # (If this fails, the date check below still drops them.)
        try:
            old = self._call("getUpdates", http_timeout=20, offset=-1)
            if old:
                offset = old[-1]["update_id"] + 1
        except TelegramError as e:
            log.warning("telegram: %s", e)
        warned: set[str] = set()
        failures = 0
        while not self._stop.is_set():
            try:
                updates = self._call("getUpdates", http_timeout=45, offset=offset, timeout=30, allowed_updates=["message", "callback_query"])
                failures = 0
            except TelegramError as e:
                failures += 1
                wait = min(5 * failures, 60)
                if failures in (1, 5) or failures % 20 == 0:
                    log.warning("telegram poll failed (%s), retry in %ss", e, wait)
                self._stop.wait(wait)
                continue
            old: list[str] = []
            if not isinstance(updates, list):
                log.warning("telegram: unexpected getUpdates reply %r", type(updates).__name__)
                self._stop.wait(5)
                continue
            for u in updates:
                try:
                    offset = u["update_id"] + 1
                except (TypeError, KeyError):
                    log.warning("telegram: skipped an update with no id")
                    continue
                if "callback_query" in u:
                    try:
                        self._on_button(handle, u["callback_query"])
                    except Exception:  # one odd update must not stop all commands until a restart
                        log.exception("telegram: button failed")
                    continue
                msg = u.get("message") or {}
                chat = str((msg.get("chat") or {}).get("id", ""))
                text = (msg.get("text") or "").strip()
                if not text:
                    continue
                if chat != self.chat_id:
                    if chat not in warned:
                        warned.add(chat)
                        log.warning("telegram: ignoring message from unknown chat %s", chat)
                    continue
                if float(msg.get("date") or started) < started - CLOCK_SLACK_SECONDS:
                    old.append(text)
                    continue
                self._reply(handle, text)
            if old:
                log.warning("telegram: ignored %d command(s) sent while the bot was off: %s", len(old), old)
                self.send("Ignored, because they were sent while the bot was off: " + ", ".join(old)[:500] + "\nSend them again if you still want them.")

    def start(self, handle: Callable[[str], Any]) -> None:
        for target, args in ((self._sender, ()), (self._poller, (handle,))):
            t = threading.Thread(target=target, args=args, daemon=True, name=f"telegram-{target.__name__}")
            t.start()
            self._threads.append(t)

    def stop(self, flush_seconds: float = 10) -> None:
        """Send what is still queued (up to flush_seconds), then stop."""
        self._stop.set()
        if not self._threads:  # never started (the bot failed before it could): send the queue from here
            end = time.monotonic() + flush_seconds
            while time.monotonic() < end:
                try:
                    item = self._outbox.get_nowait()
                except queue.Empty:
                    return
                if item is None:
                    return
                try:
                    self._post(*item, http_timeout=max(1.0, min(20.0, end - time.monotonic())))
                except TelegramError as e:
                    log.warning("telegram send failed (%s)", e)
            return
        try:
            self._outbox.put_nowait(None)
        except queue.Full:
            pass
        for t in self._threads:
            if t.name.endswith("_sender"):
                t.join(flush_seconds)


def _to_html(text: str) -> str:
    """**bold** becomes bold. Everything else is escaped, so an error text with < or & cannot break a message."""
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html.escape(text, quote=False))


# ---- commands ---------------------------------------------------------------


def _money(x: float) -> str:
    sign = "-" if x < 0 else "+"
    return f"{sign}${abs(x):,.2f}"


def _price(x: float) -> str:
    """$43,604.50 for big prices, $0.012345 for tiny ones."""
    if x >= 1000:
        return f"${x:,.2f}"
    if x >= 1:
        return f"${x:,.4f}".rstrip("0").rstrip(".")
    return f"${x:.8f}".rstrip("0").rstrip(".")


def _pos_lines(rows: list[dict[str, Any]], show_pnl: bool, balance: float, whose: str, not_copied: dict[str, str] | None = None) -> list[str]:
    """Trades in plain words, one detail per line. Direction is shown with arrows and words, and
    profit with + / - signs, never by colour alone."""
    if not rows:
        return ["No open trades."]
    out: list[str] = []
    for r in sorted(rows, key=lambda r: -abs(r["value"])):
        size, value, long = abs(r["size"]), abs(r["value"]), r["size"] > 0
        out += ["", f"{'⬆️' if long else '⬇️'} **{r['coin']} {'LONG' if long else 'SHORT'}** (earns when the price goes {'up' if long else 'down'})"]
        if show_pnl:
            cost = r["entry"] * size
            pct = f" ({r['upnl'] / cost * 100:+.1f}%)" if cost else ""
            out.append(f"{'Profit' if r['upnl'] >= 0 else 'Loss'}: **{_money(r['upnl'])}**{pct}")
        out.append(f"Size: ${value:,.2f} ({size:,.6g} {r['coin']})")
        if r["entry"]:
            out.append(f"Price: {_price(r['entry'])} → {_price(value / size if size else 0.0)} now")
        if balance > 0:
            out.append(f"Leverage: **{value / balance:.2f}x** real (trade is {value / balance:.0%} of {whose} balance)")
        out.append(f"Leverage setting: {r['leverage']}x")
        if not_copied and r["coin"] in not_copied:
            out.append(f"⏸ {not_copied[r['coin']]}")
    if len(rows) > 1:
        total = f"**Total: ${sum(abs(r['value']) for r in rows):,.2f}** in {len(rows)} trades"
        if show_pnl:
            total += f", {_money(sum(r['upnl'] for r in rows))}"
        if balance > 0:
            total += f"\nReal leverage of all trades: **{sum(abs(r['value']) for r in rows) / balance:.2f}x**"
        out += ["", total]
    return out


def _command(text: str) -> tuple[str, list[str]]:
    """'/status@mybot x' -> ('/status', ['x']); a keyboard button like '💰 Status' -> ('/status', [])."""
    if text.startswith("/"):
        parts = text.split()
        return parts[0].split("@")[0].lower(), parts[1:]
    words = re.sub(r"[^a-z ]", "", text.lower()).split()
    return BUTTONS.get(" ".join(words), ""), []


def make_handler(bot: CopyTrader) -> Callable[[str], Any]:
    def handle(text: str) -> Any:
        cmd, args = _command(text)
        snap = bot.snapshot

        if cmd in ("/start", "/help"):
            return HELP

        if cmd == "/status":
            if snap is None:
                return "Starting up, no data yet. Try again in a few seconds."
            age = time.time() - snap["time"]
            live = not snap["dry_run"]
            mine = snap["mine"]
            lines = [
                f"{'⏸ **PAUSED**' if bot.paused else '▶️ **RUNNING**'} · {'LIVE, real money' if live else 'DRY RUN (no real orders)'}",
                *(["🛑 New trades stopped: the trader's balance fell under your limit. Closes are still copied."] if bot.target_low else []),
                "",
                f"💰 **Balance: ${snap['my_equity']:,.2f}**",
            ]
            if snap.get("my_free") is not None:
                lines.append(f"🔓 Free (not in trades or orders): ${snap['my_free']:,.2f}")
            if snap.get("profit") is not None:
                lines.append(f"📈 Profit since start: **{_money(snap['profit'])}**")
                if abs(snap.get("net_deposits") or 0) >= 0.01:
                    lines.append(f"💵 Money you {'added' if snap['net_deposits'] > 0 else 'took out'}: ${abs(snap['net_deposits']):,.2f} (not counted as profit)")
            elif snap.get("start_equity"):
                lines.append("📈 Profit since start: checking, ask again in a few seconds")
            level = bot.stop_level()
            if level:
                how = f" (after losing {bot.cfg.stop_loss_pct:.0%} of what you put in)" if bot.cfg.stop_loss_pct > 0 and level != bot.cfg.stop_equity_usd else ""
                lines.append(f"🛑 Stop-loss at: ${level:,.2f}{how}")
            lines += ["", f"📊 **Your open trades: {len(mine)}**"]
            stops, hold, share = snap.get("stops") or {}, snap.get("hold") or {}, snap.get("share") or {}
            for r in sorted(mine, key=lambda r: -abs(r["value"])):
                pnl = f" · {_money(r['upnl'])}" if live else ""
                lines.append(f"{'⬆️' if r['size'] > 0 else '⬇️'} {r['coin']} {'LONG' if r['size'] > 0 else 'SHORT'} · ${abs(r['value']):,.2f}{pnl}")
                if r["coin"] in stops:
                    lines.append(f"🛡 Backup stop at {_price(stops[r['coin']])} (works even if the bot is off)")
                if r["coin"] in hold:
                    lines.append(f"✋ Not exactly your share after a balance change. Size stays for up to {bot.cfg.hold_hours:g} hours")
                elif abs(share.get(r["coin"], 1.0) - 1) > bot.cfg.rebalance_threshold:
                    lines.append("📌 Size kept since the trade: money was put in or taken out since then")
            lines += [
                "",
                f"🎯 **Trader you copy:** {bot.cfg.target_address[:6]}…{bot.cfg.target_address[-4:]}",
                f"Balance ${snap['target_equity']:,.0f} · free ${snap['target_free']:,.0f} · open trades: {len(snap['target'])}",
                f"You copy at {bot.cfg.multiplier:.0%} of their share",
            ]
            if snap["ignored"]:
                lines.append("⏳ Waiting for their next new trade in: " + ", ".join(sorted(snap["ignored"])))
            lines.append("")
            vu = snap.get("agent_valid_until")
            if vu:
                days = (vu / 1000 - time.time()) / 86400
                lines.append(f"🔑 API wallet valid until {datetime.fromtimestamp(vu / 1000).strftime('%Y-%m-%d')} ({days:.0f} days)")
            elif vu == 0:
                lines.append("🔑 **API wallet: NOT AUTHORIZED or EXPIRED. Create a new one!**")
            for coin, secs in sorted((snap.get("cooldown") or {}).items()):
                lines.append(f"⚠️ {coin}: last order was rejected, trying again in {secs / 60:.0f} min")
            lines.append(f"🕒 Checked {age:.0f} seconds ago")
            if age > max(120, bot.cfg.poll_seconds * 6):
                lines.append("⚠️ **No successful check for a while.** Network or API problem?")
            return "\n".join(lines)

        if cmd == "/positions":
            if snap is None:
                return "Starting up, no data yet. Try again in a few seconds."
            skipped = {c: "Not copied: this trade is from before the bot started" for c in snap.get("ignored") or {}}
            return "\n".join(
                [
                    "📊 **YOUR TRADES**",
                    *_pos_lines(snap["mine"], not snap["dry_run"], snap["my_equity"], "your"),
                    "",
                    "━━━━━━━━━━━━",
                    "🎯 **THE TRADER'S TRADES**",
                    *_pos_lines(snap["target"], True, snap["target_equity"], "their", skipped),
                ]
            )

        if cmd == "/pause":
            if bot.paused:
                return "⏸ Already paused."
            bot.paused = True
            return "⏸ **PAUSED**\nThe bot sends no new orders. Your open trades stay open, and it will not close them when the trader does.\n\nTap ▶️ Resume to continue."

        if cmd == "/resume":
            if not bot.paused and not bot.target_low:
                return "▶️ Already running."
            was_low = bot.target_low
            bot.paused = bot.target_low = False  # still under the limit: new trades stop again at the next check
            bot.wake.set()  # act now, not at the next check (which can be up to POLL_SECONDS away)
            text = "▶️ **RESUMED**\nThe bot copies the trader again. This may trade right away."
            if was_low:
                text += "\n\nIf the trader's balance is still under your limit, new trades stop again."
            return text

        if cmd == "/closeall":
            if args[:1] != ["confirm"]:
                buttons = {
                    "inline_keyboard": [
                        [
                            {"text": "Yes, close all", "callback_data": f"closeall:{int(time.time())}"},
                            {"text": "Cancel", "callback_data": "cancel"},
                        ]
                    ]
                }
                return (
                    "🛑 **Close all trades?**\nThis closes ALL trades the bot opened, at the market price, and pauses the bot.\n\n"
                    f"The button works for {CLOSEALL_BUTTON_SECONDS // 60} minutes. You can also send /closeall confirm",
                    buttons,
                )
            bot.close_all_requested = True
            bot.wake.set()
            return "⏳ Closing your trades now. This takes a few seconds..."

        return "Unknown command. Use the buttons below, or send /help"

    return handle


def find_chat_id(token: str, proxy: str = "") -> int:
    """For setup: wait for a NEW message to the bot and return the sender's chat id. Anyone can
    message a bot, so messages sent before this started are skipped and the sender is shown."""
    tg = Telegram(token, "0", proxy)
    name = tg.check()
    started = time.time()
    print(f"Open Telegram, find @{name}, and send it any message (for example: hi). Waiting...")
    offset = None
    try:  # skip what is already waiting
        old = tg._call("getUpdates", http_timeout=20, offset=-1)
        if old:
            offset = old[-1]["update_id"] + 1
    except TelegramError:
        pass  # the date check below skips them too
    while True:
        updates = tg._call("getUpdates", http_timeout=45, offset=offset, timeout=30)
        for u in updates:
            offset = u["update_id"] + 1
            msg = u.get("message") or {}
            chat = msg.get("chat")
            if not chat or float(msg.get("date") or 0) < started - CLOCK_SLACK_SECONDS:
                continue
            who = msg.get("from") or {}
            sender = " ".join(x for x in (who.get("first_name"), who.get("last_name")) if x) or "unknown"
            if who.get("username"):
                sender += f" (@{who['username']})"
            print(f"Got a message from {sender}: {str(msg.get('text', ''))[:50]!r}. If that is not you, run this again.")
            return int(chat["id"])
