"""Settings come from environment variables, optionally loaded from a .env file."""

from __future__ import annotations

import math
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path

ADDRESS_RE = re.compile(r"^0x[0-9a-fA-F]{40}$")
KEY_RE = re.compile(r"^(0x)?[0-9a-fA-F]{64}$")


class ConfigError(Exception):
    pass


def load_dotenv(path: Path) -> list[str]:
    """Minimal .env reader: KEY=VALUE lines, # comments, optional quotes.
    Real environment variables win over the file. In the file the LAST line for a key wins,
    so a line added at the bottom (e.g. DRY_RUN=true) takes effect. Returns warnings."""
    warnings: list[str] = []
    if not path.exists():
        return warnings
    mode = path.stat().st_mode
    if mode & (stat.S_IRGRP | stat.S_IROTH):
        warnings.append(f"{path} is readable by other users; run: chmod 600 {path}")
    values: dict[str, str] = {}
    for n, raw in enumerate(path.read_text().splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :]
        if "=" not in line:
            raise ConfigError(f"{path}:{n}: expected KEY=VALUE")
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if value[:1] in ("'", '"') and value.find(value[0], 1) > 0:
            value = value[1 : value.find(value[0], 1)]  # anything after the closing quote is a comment
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        if key in values:
            warnings.append(f"{path}:{n}: {key} is set more than once; this later line is used")
        values[key] = value
    for key, value in values.items():
        os.environ.setdefault(key, value)
    return warnings


def _bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    if v.lower() in ("1", "true", "yes", "on"):
        return True
    if v.lower() in ("0", "false", "no", "off"):
        return False
    raise ConfigError(f"{name} must be true or false, got {v!r}")


def _float(name: str, default: float, lo: float | None = None, hi: float | None = None) -> float:
    v = os.environ.get(name)
    try:
        x = default if v is None or v == "" else float(v)
    except ValueError:
        raise ConfigError(f"{name} must be a number, got {v!r}") from None
    if not math.isfinite(x):  # nan passes every range check below and would switch the setting off
        raise ConfigError(f"{name} must be a number, got {v!r}")
    if (lo is not None and x < lo) or (hi is not None and x > hi):
        raise ConfigError(f"{name}={x} is outside the allowed range [{lo}, {hi}]")
    return x


def _address(name: str, required: bool) -> str:
    v = os.environ.get(name, "").strip()
    if not v:
        if required:
            raise ConfigError(f"{name} is required")
        return ""
    if not ADDRESS_RE.match(v):
        raise ConfigError(f"{name} is not a valid 0x address")
    return v.lower()


@dataclass(frozen=True)
class Config:
    secret_key: str
    account_address: str
    target_address: str
    testnet: bool
    dry_run: bool
    multiplier: float
    capital_usd: float
    max_total_leverage: float
    max_coin_leverage: int
    max_coin_notional: float
    min_order_usd: float
    rebalance_threshold: float
    slippage: float
    poll_seconds: float
    copy_existing: bool
    stop_equity_usd: float
    close_on_stop: bool
    coins_allow: frozenset[str]
    coins_block: frozenset[str]
    state_file: Path
    log_file: Path
    telegram_token: str = ""
    telegram_chat_id: str = ""
    telegram_proxy: str = ""
    copy_small_at_minimum: bool = False
    target_include_spot: bool = False
    live_feed: bool = True
    stop_loss_pct: float = 0.0
    hold_hours: float = 0.0
    max_margin_pct: float = 0.0
    exchange_stop: bool = False
    target_min_balance_usd: float = 0.0

    @property
    def base_url(self) -> str:
        from hyperliquid.utils import constants

        return constants.TESTNET_API_URL if self.testnet else constants.MAINNET_API_URL


def _coins(name: str) -> frozenset[str]:
    return frozenset(c.strip().upper() for c in os.environ.get(name, "").split(",") if c.strip())


def load_config(env_file: Path) -> tuple[Config, list[str]]:
    warnings = load_dotenv(env_file)
    dry_run = _bool("DRY_RUN", True)

    key = os.environ.get("HL_SECRET_KEY", "").strip()
    if key and ADDRESS_RE.match(key if key.startswith("0x") else "0x" + key):
        raise ConfigError(
            "HL_SECRET_KEY contains a wallet ADDRESS (40 characters), not a private key (64 characters). "
            "Put the API wallet's private key there, shown once when you click Generate on app.hyperliquid.xyz -> More -> API."
        )
    if key and not KEY_RE.match(key):
        raise ConfigError("HL_SECRET_KEY must be a 64-hex-character private key")
    if not key and not dry_run:
        raise ConfigError("HL_SECRET_KEY is required when DRY_RUN=false")
    if key and not key.startswith("0x"):
        key = "0x" + key

    account = _address("HL_ACCOUNT_ADDRESS", required=not dry_run)
    target = _address("TARGET_ADDRESS", required=True)
    if account == target:
        raise ConfigError("HL_ACCOUNT_ADDRESS and TARGET_ADDRESS are the same wallet")

    tg_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    tg_chat = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if tg_token and not re.fullmatch(r"\d+:[A-Za-z0-9_-]{30,}", tg_token):
        raise ConfigError("TELEGRAM_BOT_TOKEN does not look like a token from @BotFather (digits:letters)")
    if tg_chat and not re.fullmatch(r"-?\d+", tg_chat):
        raise ConfigError("TELEGRAM_CHAT_ID must be a number (run: python -m copytrader --telegram-setup)")
    if tg_chat:
        tg_chat = str(int(tg_chat))  # Telegram sends plain ASCII ids: "0421..." or Persian digits would never match
    network = os.environ.get("HL_NETWORK", "").strip().lower() or "mainnet"
    if network not in ("mainnet", "testnet"):
        raise ConfigError(f"HL_NETWORK must be mainnet or testnet, got {network!r}")

    if dry_run and not account and _float("COPY_CAPITAL_USD", 0.0, 0.0) <= 0:
        raise ConfigError("in dry run, set HL_ACCOUNT_ADDRESS or COPY_CAPITAL_USD so the bot knows your account size")

    def _whole(name: str, v: float) -> int:
        if v != int(v):
            raise ConfigError(f"{name} must be a whole number, got {v:g}")
        return int(v)

    cfg = Config(
        secret_key=key,
        account_address=account,
        target_address=target,
        testnet=network == "testnet",
        dry_run=dry_run,
        multiplier=_float("COPY_MULTIPLIER", 1.0, 0.01, 10.0),
        capital_usd=_float("COPY_CAPITAL_USD", 0.0, 0.0),
        max_total_leverage=_float("MAX_TOTAL_LEVERAGE", 3.0, 0.1, 50.0),
        max_coin_leverage=_whole("MAX_COIN_LEVERAGE", _float("MAX_COIN_LEVERAGE", 5, 1, 50)),
        max_coin_notional=_float("MAX_COIN_NOTIONAL_USD", 0.0, 0.0),
        min_order_usd=_float("MIN_ORDER_USD", 11.0, 10.0),
        rebalance_threshold=_float("REBALANCE_THRESHOLD", 0.10, 0.0, 1.0),
        slippage=_float("SLIPPAGE", 0.01, 0.0005, 0.10),
        poll_seconds=_float("POLL_SECONDS", 10.0, 2.0, 3600.0),
        copy_existing=_bool("COPY_EXISTING_POSITIONS", False),
        stop_equity_usd=_float("STOP_EQUITY_USD", 0.0, 0.0),
        close_on_stop=_bool("CLOSE_ON_STOP", True),
        coins_allow=_coins("COINS_ALLOW"),
        coins_block=_coins("COINS_BLOCK"),
        state_file=Path(os.environ.get("STATE_FILE", "").strip() or "state.json"),
        log_file=Path(os.environ.get("LOG_FILE", "").strip() or "copytrader.log"),
        telegram_token=tg_token,
        telegram_chat_id=tg_chat,
        telegram_proxy=os.environ.get("TELEGRAM_PROXY", "").strip(),
        copy_small_at_minimum=_bool("COPY_SMALL_AT_MINIMUM", False),
        target_include_spot=_bool("TARGET_INCLUDE_SPOT", False),
        live_feed=_bool("LIVE_FEED", True),
        stop_loss_pct=_float("STOP_LOSS_PCT", 0.0, 0.0, 0.95),
        hold_hours=_float("BALANCE_CHANGE_WAIT_HOURS", 24.0, 0.0, 720.0),
        max_margin_pct=_float("MAX_MARGIN_PCT", 0.70, 0.0, 1.0),
        exchange_stop=_bool("EXCHANGE_STOP", True),
        target_min_balance_usd=_float("TARGET_MIN_BALANCE_USD", 0.0, 0.0),
    )
    if cfg.min_order_usd * (1 - cfg.slippage) < 10.0:
        # A sell goes out at mid * (1 - SLIPPAGE): below $10 there, Hyperliquid refuses it.
        raise ConfigError(f"MIN_ORDER_USD must be at least {10.0 / (1 - cfg.slippage):.2f} with SLIPPAGE={cfg.slippage:g}")
    return cfg, warnings
