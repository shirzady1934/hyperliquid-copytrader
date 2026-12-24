"""Run with:  python -m copytrader  [--env path/to/.env] [--once]

Exit codes: 0 stopped by you, 1 crashed (safe to restart), 2 stop-loss hit,
3 something you must fix (settings, key, balance). The systemd service restarts only on 1."""

from __future__ import annotations

import argparse
import time
import fcntl
import logging
import signal
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from .bot import CopyTrader, HyperliquidVenue
from .feed import FillFeed, ws_url
from .telegram import Telegram, TelegramError, find_chat_id, make_handler
from .config import ConfigError, load_config


def setup_logging(log_file: Path, verbose: bool) -> None:
    fmt = logging.Formatter("%(asctime)s %(levelname)-8s %(message)s", "%Y-%m-%d %H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    root.addHandler(console)
    fh = RotatingFileHandler(log_file, maxBytes=5_000_000, backupCount=3)
    fh.setFormatter(fmt)
    root.addHandler(fh)
    # The HTTP libraries are noisy at DEBUG.
    for name in ("urllib3", "websocket"):
        logging.getLogger(name).setLevel(logging.WARNING)


def main() -> int:
    ap = argparse.ArgumentParser(prog="copytrader", description="Copy a Hyperliquid wallet's perp positions.")
    ap.add_argument("--env", default=".env", help="settings file (default: .env)")
    ap.add_argument("--once", action="store_true", help="check settings, key and balance, show what it would do, then exit (never trades)")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--telegram-setup", action="store_true", help="find your TELEGRAM_CHAT_ID and exit")
    args = ap.parse_args()

    try:
        cfg, warnings = load_config(Path(args.env))
    except ConfigError as e:
        print(f"settings error: {e}", file=sys.stderr)
        return 3

    if args.telegram_setup:
        if not cfg.telegram_token:
            print("set TELEGRAM_BOT_TOKEN in .env first", file=sys.stderr)
            return 1
        try:
            chat = find_chat_id(cfg.telegram_token, cfg.telegram_proxy)
        except (TelegramError, KeyboardInterrupt) as e:
            print(f"failed: {e}", file=sys.stderr)
            return 1
        print(f"Your chat id is {chat}. Put this line in .env:\nTELEGRAM_CHAT_ID={chat}")
        return 0

    setup_logging(cfg.log_file, args.verbose)
    log = logging.getLogger("copytrader")
    for w in warnings:
        log.warning(w)

    # One bot per state file: two copies would double every order.
    # --once never trades or writes the state file, so it may run next to the live bot.
    lock_path = cfg.state_file.with_suffix(cfg.state_file.suffix + ".lock")
    if not args.once:
        lock = open(lock_path, "w")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            log.error("another copytrader is already running with %s; stop it first", cfg.state_file)
            return 3  # restarting cannot fix this, so the service must not retry it

    stopping = False

    def on_signal(signum, _frame):
        nonlocal stopping
        if stopping:
            log.warning("second signal, exiting now")
            raise SystemExit(130)
        stopping = True
        log.info("stopping after the current step (Ctrl+C again to force)")

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    tg = None
    if cfg.telegram_token and cfg.telegram_chat_id and not args.once:
        tg = Telegram(cfg.telegram_token, cfg.telegram_chat_id, cfg.telegram_proxy)
        try:
            log.info("telegram: connected as @%s", tg.check())
        except TelegramError as e:
            log.warning("telegram is not reachable (%s); the bot runs without it and keeps retrying", e)
    elif cfg.telegram_token and not cfg.telegram_chat_id:
        log.warning("TELEGRAM_CHAT_ID is empty, Telegram is off. Run: python -m copytrader --telegram-setup")

    try:
        bot = CopyTrader(cfg, HyperliquidVenue(cfg), notifier=tg)
    except SystemExit as e:  # e.g. damaged state file
        log.error(e.code)
        if tg:
            tg.send(f"❌ **Bot could not start**\n{e.code}")
            tg.stop()
        return 3
    code = 0
    try:
        if args.once:
            bot.plan_only = True
            bot.start()
            bot.step()
            snap = bot.snapshot or {}
            if snap.get("my_equity", 0) <= 0 or snap.get("ratio", 0) <= 0:
                log.error("CHECK FAILED: your equity is $0, so the bot cannot size trades (see the warning above)")
                return 3
            log.info("CHECK OK: equity $%.2f, copying %.6fx of the target's size", snap.get("my_equity", 0), snap.get("ratio", 0))
            if bot.agent_valid_until:
                log.info("API wallet valid until %s", time.strftime("%Y-%m-%d", time.localtime(bot.agent_valid_until / 1000)))
        else:
            if tg:
                tg.start(make_handler(bot))
                bot.notify(
                    f"🚀 **Bot started** ({'practice mode, no real orders' if cfg.dry_run else 'LIVE, real money'})\n"
                    f"Copying trader {cfg.target_address[:6]}…{cfg.target_address[-4:]}"
                )
            feed = None
            if cfg.live_feed:
                feed = FillFeed(ws_url(cfg.base_url), cfg.target_address, bot.wake.set)
                feed.start()
            try:
                bot.run(lambda: stopping)
            finally:
                if feed:
                    feed.stop()
            bot.notify("⏹ **Bot stopped**\nYour open trades stay open.")
    except SystemExit as e:
        if isinstance(e.code, str):
            log.error(e.code)
            bot.notify(f"❌ **Bot could not start**\n{e.code}")
            code = 3  # needs you to fix something: the service does not restart on this
        else:
            code = e.code or 0
            if code:
                bot.notify(f"⏹ **Bot stopped** (exit code {code})\nIt will NOT restart by itself.")
    except Exception as e:
        log.exception("unexpected error, stopping")
        bot.notify(
            f"❌ **Bot CRASHED**\n{type(e).__name__}: {str(e)[:300]}\n\n"
            "If it runs as the systemd service it restarts in 30 s (at most 5 times in 15 minutes); if you started it by hand, start it again."
        )
        code = 1
    finally:
        if tg:
            tg.stop()
    return code


if __name__ == "__main__":
    sys.exit(main())
