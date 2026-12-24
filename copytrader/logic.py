"""Pure sizing and planning logic. No network calls here, so it can be unit tested."""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import ROUND_DOWN, ROUND_UP, Decimal


@dataclass(frozen=True)
class AssetInfo:
    name: str
    sz_decimals: int
    max_leverage: int


@dataclass(frozen=True)
class Position:
    coin: str
    size: float  # signed: > 0 long, < 0 short
    leverage: int
    is_cross: bool


@dataclass(frozen=True)
class Order:
    coin: str
    is_buy: bool
    size: float  # always > 0
    reduce_only: bool
    reason: str


def round_size(size: float, sz_decimals: int) -> float:
    """Round an absolute size DOWN to the asset's size step (never round up into more risk)."""
    if size <= 0:
        return 0.0
    q = Decimal(1).scaleb(-sz_decimals)
    return float(Decimal(repr(size)).quantize(q, rounding=ROUND_DOWN))


def round_price(px: float, sz_decimals: int, is_spot: bool = False) -> float:
    """Hyperliquid tick rules: at most 5 significant figures and
    at most (6 - szDecimals) decimals for perps (8 - szDecimals for spot).
    Integer prices are always allowed."""
    if px <= 0:
        raise ValueError(f"price must be positive, got {px}")
    max_decimals = (8 if is_spot else 6) - sz_decimals
    if px >= 100_000:
        return float(round(px))
    digits = 5 - int(math.floor(math.log10(px))) - 1
    decimals = max(0, min(digits, max_decimals))
    return round(px, decimals)


def slippage_price(mid: float, is_buy: bool, slippage: float, sz_decimals: int) -> float:
    px = mid * (1 + slippage) if is_buy else mid * (1 - slippage)
    return round_price(px, sz_decimals)


def net_perp_flows(ledger: list[dict], address: str, since_ms: float, unified: bool = False) -> float:
    """Money the owner moved into (+) or out of (-) the Perps balance since `since_ms`:
    deposits, withdrawals, transfers between wallets and between Spot and Perps.
    With `unified` (unified or portfolio margin mode) Spot and Perps are one balance: USDC sent from or
    to another wallet counts whichever side it uses, and the owner's own moves between them do not.
    Trading results and funding are not in this ledger, so they stay counted as profit."""
    me = address.lower()
    total = 0.0
    for e in ledger:
        if float(e.get("time", 0)) < since_ms:
            continue
        d = e.get("delta") or {}
        kind = d.get("type")
        src = str(d.get("user", "")).lower()
        dst = str(d.get("destination", "")).lower()
        if kind == "deposit":
            total += float(d.get("usdc", 0))
        elif kind == "withdraw":
            total -= float(d.get("usdc", 0)) + float(d.get("fee", 0))
        elif kind == "accountClassTransfer":
            if not unified:
                total += float(d.get("usdc", 0)) * (1 if d.get("toPerp") else -1)
        elif kind in ("internalTransfer", "subAccountTransfer"):
            amt = float(d.get("usdc", 0))
            if dst == me and src != me:
                total += amt
            elif src == me and dst != me:
                total -= amt + float(d.get("fee", 0))
        elif kind in ("send", "spotTransfer") and d.get("token") == "USDC":
            amt = float(d.get("usdcValue") or d.get("amount") or 0)
            if unified:
                into_perps, out_of_perps = dst == me, src == me
            elif kind == "spotTransfer":
                continue  # Spot only: not in the Perps balance
            else:
                into_perps = dst == me and (d.get("destinationDex") or "") == ""
                out_of_perps = src == me and (d.get("sourceDex") or "") == ""
            if into_perps and not out_of_perps:
                total += amt
            elif out_of_perps and not into_perps:
                fee_token = d.get("feeToken") or ("USDC" if kind == "spotTransfer" else "")
                total -= amt + (float(d.get("fee", 0)) if fee_token == "USDC" else 0.0)
        elif kind == "vaultDeposit":
            total -= float(d.get("usdc", 0))
        elif kind == "vaultWithdraw":
            total += float(d.get("netWithdrawnUsd") or d.get("requestedUsd") or 0)
    return total


def copy_ratio(my_equity: float, target_equity: float, multiplier: float) -> float:
    if my_equity <= 0 or target_equity <= 0:
        return 0.0
    return my_equity / target_equity * multiplier


def desired_positions(
    target: dict[str, Position],
    ratio: float,
    mids: dict[str, float],
    my_equity: float,
    max_total_leverage: float,
    max_coin_notional: float,
    tradable: set[str],
    ignored: set[str],
    min_usd: float = 0.0,
    sz_decimals: dict[str, int] | None = None,
) -> dict[str, float]:
    """Signed size we want in each coin.

    With min_usd > 0, a position whose scaled size is worth less than min_usd is raised to
    just above min_usd (so every trade of the target is copied), unless that would break the
    total leverage cap or the coin's size step makes the minimum much bigger than min_usd.

    Coins that are not tradable or are ignored get no entry: the caller must
    leave our existing position in such coins alone, never close it by accident.
    """
    want: dict[str, float] = {}
    for coin, pos in target.items():
        if coin not in tradable or coin in ignored or coin not in mids:
            continue
        size = pos.size * ratio
        notional = abs(size) * mids[coin]
        if max_coin_notional > 0 and notional > max_coin_notional:
            size *= max_coin_notional / notional
        want[coin] = size

    total = sum(abs(s) * mids[c] for c, s in want.items())
    cap = max_total_leverage * my_equity
    if total > cap > 0:
        k = cap / total
        want = {c: s * k for c, s in want.items()}
        total = cap

    if min_usd > 0:
        floor = min_usd * 1.02  # a little above, so rounding never drops it under the minimum
        for c, s in sorted(want.items(), key=lambda kv: -abs(kv[1]) * mids[kv[0]]):
            value = abs(s) * mids[c]
            dec = (sz_decimals or {}).get(c, 8)
            # Judge the size as it will be ordered, rounded down to the size step: a share just above
            # the minimum can round to just below it, and would then not be copied at all.
            if value == 0 or round_size(abs(s), dec) * mids[c] >= min_usd:
                continue
            step = Decimal(1).scaleb(-dec)
            units = (Decimal(repr(floor / mids[c])) / step).to_integral_value(rounding=ROUND_UP)
            size = float(units * step)
            new_value = size * mids[c]
            if new_value > 2 * floor:
                continue  # the coin's size step is too coarse: copying it would be far above the minimum
            if max_coin_notional > 0 and new_value > max_coin_notional:
                continue  # MAX_COIN_NOTIONAL_USD wins over copying everything
            if cap > 0 and total + new_value - value > cap:
                continue  # leverage cap wins over copying everything
            want[c] = math.copysign(size, s)
            total += new_value - value
    return want


def plan_orders(
    want: dict[str, float],
    mine: dict[str, Position],
    target_coins_known: set[str],
    mids: dict[str, float],
    assets: dict[str, AssetInfo],
    min_order_usd: float,
    rebalance_threshold: float,
) -> list[Order]:
    """Orders that move our positions to `want`.

    target_coins_known: coins the copier manages (tradable and not ignored).
    A coin we hold that is managed but absent from `want` means the target
    closed it, so we close it too. Coins we hold that are not managed are untouched.
    """
    orders: list[Order] = []
    coins = set(want) | {c for c in mine if c in target_coins_known}
    for coin in sorted(coins):
        if coin not in assets or coin not in mids:
            continue
        a = assets[coin]
        px = mids[coin]
        cur = mine[coin].size if coin in mine else 0.0
        tgt = want.get(coin, 0.0)

        # Target is flat (or its scaled size rounds to nothing): close fully.
        if round_size(abs(tgt), a.sz_decimals) == 0:
            if cur != 0:
                orders.append(Order(coin, cur < 0, abs(cur), True, "target closed"))
            continue

        # Side flip: close ours fully first, then open the new side.
        if cur != 0 and (cur > 0) != (tgt > 0):
            orders.append(Order(coin, cur < 0, abs(cur), True, "target flipped side"))
            cur = 0.0

        delta = tgt - cur
        # Ignore small drift so equity changes do not cause constant trading.
        if cur != 0 and abs(delta) < rebalance_threshold * abs(tgt):
            continue
        sz = round_size(abs(delta), a.sz_decimals)
        if sz == 0 or sz * px < min_order_usd:
            continue
        increasing = abs(tgt) > abs(cur)
        orders.append(
            Order(
                coin,
                delta > 0,
                sz,
                not increasing,
                "open" if cur == 0 else ("increase" if increasing else "reduce"),
            )
        )
    return orders
