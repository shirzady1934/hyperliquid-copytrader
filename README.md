# Hyperliquid copy trader

Copies the perp positions of one Hyperliquid wallet into your own account, scaled to your size,
with Telegram alerts and commands.

Every `POLL_SECONDS` it:
1. reads the target wallet's open positions and account value,
2. works out the position you should hold in each coin: `target size × (your equity ÷ target equity) × COPY_MULTIPLIER`,
3. sends market-style IOC orders (with a slippage limit) for the difference.

It also listens to the target's trades live (WebSocket, `LIVE_FEED=true`), so it usually reacts within about
1 second of their trade; the `POLL_SECONDS` check keeps running as a backup if the feed drops.

Because it copies **positions**, not individual trades, a restart, a dropped connection or a partial fill
can't leave you out of sync: the next check fixes it.

## Safety built in

- **Dry run by default.** Nothing is traded until you set `DRY_RUN=false`.
- **API wallet key, not your main key.** An API wallet can trade but cannot withdraw.
- **Checks before it starts (live):** the API wallet is authorized and not expired, your Perps balance is not $0
  (it tells you if the money is in Spot), and you're above the stop level.
- **API wallet expiry:** checked every 6 hours. Telegram warns you 14, 7, 3 and 1 day(s) before it expires;
  `/status` shows the date.
- **Copies trades, not deposits:** when the target's balance moves without a trade (money in or out, or their
  profit or loss), your open trades keep their size until they trade that coin again. Then only their change is
  copied: what they add at their new balance, what they sell as the same part of the trade. Never a jump.
- **Stops when the target is nearly empty:** with `TARGET_MIN_BALANCE_USD` set, a target balance under it for a
  minute stops new trades until `/resume`. Their closes and sells are still copied.
- **A bigger `COPY_MULTIPLIER` does not grow open trades:** it is used for what the target opens or adds
  after the restart. A smaller one makes open trades smaller at once.
- **Your deposits do not grow open trades:** the new money is used only for what the target opens or adds after it.
  Your withdrawals make open copies smaller at once if they are above their share of what is left.
- **Backup stop on the exchange:** `EXCHANGE_STOP=true` keeps a reduce-only stop order on Hyperliquid just past the
  stop-loss, so it works even if the bot or server is down. A fast market can still fill it at a worse price.
- **Margin cap:** at most `MAX_MARGIN_PCT` (70%) of your balance is used as margin, whatever leverage the target uses.
- **No buying back:** after a stop, a liquidation, a close by hand or Close all, it waits for the target's next new trade.
- **Leverage caps:** total exposure ≤ `MAX_TOTAL_LEVERAGE` × your equity; per-coin leverage is the target's,
  capped at `MAX_COIN_LEVERAGE`.
- **Account stop-loss:** if equity reads below the stop level (`STOP_LOSS_PCT` below the money you put in, deposits and
  withdrawals counted, or a fixed `STOP_EQUITY_USD`) on two checks at least 5 s apart (one bad reading is
  ignored), it closes the positions it opened, tells you if any are still open, and stops. It refuses to start
  again until you delete `state.json`. A close that does not fill is retried with a wider price limit (2×, then 4×
  `SLIPPAGE`). If equity is already below the stop when the bot restarts and it holds positions, it closes them.
- **Leaves your own trades alone:** it only touches coins it opened itself. If you hold a coin yourself, it does not
  copy the target's trades in that coin (it tells you once).
- **Doesn't jump into old trades:** with `COPY_EXISTING_POSITIONS=false`, positions the target already held
  when you first started are skipped until the target closes them.
- **Rejected orders back off** (1 → 2 → 4 … up to 30 minutes) instead of retrying every 10 seconds, and you
  get one Telegram message per problem, not a flood. A rejected order to open or add never delays a close.
- **Network problems:** every request has a 30 s timeout; failed checks are retried; Telegram tells you if
  checks keep failing and when it works again.
- **Pause survives restarts.** Only one copy can run per state file. The key never appears in logs.

Limits: main perp markets only (spot and HIP-3 markets like `xyz:NVDA` are skipped). Your fills come a little
after the target's, so your results will be somewhat worse than theirs. Keep the computer's clock on automatic
time: Hyperliquid rejects orders signed with a wrong clock.

## Setup

```bash
cd ~/hl-copytrader
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
chmod 600 .env
nano .env
```

- `HL_SECRET_KEY`: the **API wallet's** private key (app.hyperliquid.xyz → More → API → Generate → Authorize).
- `HL_ACCOUNT_ADDRESS`: your **main wallet** address (Trust Wallet's 0x address, shown top right on Hyperliquid).

## Telegram (optional)

1. In Telegram, open **@BotFather** → `/newbot` → pick a name → copy the token into `TELEGRAM_BOT_TOKEN`.
2. Run `.venv/bin/python -m copytrader --telegram-setup`, then send your new bot any message.
   It prints your chat id; put it in `TELEGRAM_CHAT_ID`.
3. If `api.telegram.org` is blocked on your network, set `TELEGRAM_PROXY`
   (e.g. `socks5://127.0.0.1:1080` from your VPN/proxy app), or run the bot on a VPS abroad.

You get a message when the bot starts or stops, the target opens/adds/reduces/closes a position, an order fills
or is rejected, checks keep failing, the stop-loss triggers, the API wallet is about to expire, and once a day a
short summary.

Commands (only from your own chat id; everyone else is ignored). Commands sent while the bot was off are ignored,
and you are told, so an old `/closeall` never runs by surprise:

| Command | What it does |
|---|---|
| `/status` | running or paused, equity, profit since start, API wallet expiry |
| `/positions` | your positions and the target's, with PnL |
| `/pause` | stop sending orders (still watches the target and tells you what it would do) |
| `/resume` | copy again (may trade right away to catch up) |
| `/closeall confirm` | close all positions the bot opened, then pause |

## Run

```bash
.venv/bin/python -m copytrader --once      # check key, balance and settings, show what it would do. Never trades.
.venv/bin/python -m copytrader             # run (dry run while DRY_RUN=true)
```

When the dry run looks right, set `DRY_RUN=false` and start it again. Stop with **Ctrl+C**; open positions stay open.

### Keep it running (starts at boot, restarts after a crash)

```bash
mkdir -p ~/.config/systemd/user
cp copytrader.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now copytrader
loginctl enable-linger $USER
journalctl --user -u copytrader -f       # watch the log
```

It is **not** restarted after the stop-loss or after a problem you must fix (wrong settings, expired key,
no balance). Exit codes: 0 stopped by you, 1 crashed, 2 stop-loss, 3 needs your action.

## Tests

```bash
.venv/bin/pip install pytest
.venv/bin/python -m pytest -q
```

## Important

- Don't trade the copied coins by hand on the same account while the bot runs.
- `STOP_LOSS_PCT=0.25` stops the bot after a 25% loss and follows your deposits and withdrawals by itself.
- The target's past results don't promise future ones. Only use money you can afford to lose.

## License

Copyright (C) 2026 shirzady1934

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later
version. It is distributed WITHOUT ANY WARRANTY; see [LICENSE](LICENSE). You trade at your own risk.
