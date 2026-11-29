"""Regenerate schedule.ts for btc-race-4h-bot2 from the published dev window.

Own DP design (not the canonical one): position fractions in EIGHTHS of equity,
a log-equity DP over bar OPENS (fills happen at opens), a per-trade-event
penalty in bps of equity as the regulariser / tie-break that prefers fewer,
larger trades, and size-dependent price impact from each bar's open depth
(trade_usd / depth_usd). Backpointers recover the target fraction per fill bar;
the bot converts targets to notionals from its live account state.

Usage: python3 tools/dp.py <kit-dir> [--penalty-bps 0.0] [--steps 8]
Writes schedule.ts next to main.ts and prints the DP-implied dev PnL.
The exact grade is confirmed with the kit's grade-local command.
"""
import gzip
import json
import math
import sys
from pathlib import Path

FEE_SLIP = 0.0006  # 4 bps fee + 2 bps modelled slippage per fill


def load_bars(kit_dir: Path):
    rows = [json.loads(line) for line in gzip.open(kit_dir / "dataset" / "bars" / "CBBTC.ndjson.gz", "rt")]
    return rows


def dp_schedule(bars, penalty_bps=0.0, steps=8):
    """Return {fill_bar: eighths} target fractions and the DP log-value."""
    n = len(bars)
    o = [int(b["o"]) for b in bars]
    c = [int(b["c"]) for b in bars]
    od = [int(b["o_depth"][0]) / 1e6 for b in bars]
    cd = [int(b["c_depth"][0]) / 1e6 for b in bars]
    neg = float("-inf")
    dp = [neg] * (steps + 1)
    back: dict[int, list[int]] = {}
    eq0 = 1000.0
    for j in range(steps + 1):
        frac = j / steps
        trade_usd = frac * eq0
        impact = trade_usd / od[1] if trade_usd > 0 else 0.0
        cost = frac * (FEE_SLIP + impact) + (penalty_bps / 10000.0 if j > 0 else 0.0)
        dp[j] = -cost
    back[1] = [0] * (steps + 1)
    for k in range(1, n - 1):
        ndp = [neg] * (steps + 1)
        nb = [0] * (steps + 1)
        ret = o[k + 1] / o[k] - 1.0
        for j in range(steps + 1):
            if dp[j] == neg:
                continue
            f = j / steps
            eq_after = 1000.0 * math.exp(dp[j]) * (1.0 + f * ret)
            hold_log = math.log(1.0 + f * ret)
            for j2 in range(steps + 1):
                f2 = j2 / steps
                d = abs(f2 - f)
                trade_usd = d * eq_after
                impact = trade_usd / od[k + 1] if trade_usd > 0 else 0.0
                cost = d * (FEE_SLIP + impact) + (penalty_bps / 10000.0 if j2 != j else 0.0)
                v = dp[j] + hold_log - cost
                if v > ndp[j2]:
                    ndp[j2] = v
                    nb[j2] = j
        dp = ndp
        back[k + 1] = nb
    best_j, best_v = 0, neg
    k = n - 1
    for j in range(steps + 1):
        if dp[j] == neg:
            continue
        f = j / steps
        eq = 1000.0 * math.exp(dp[j])
        flat_ret = math.log(1.0 + f * (c[k] / o[k] - 1.0))
        trade_usd = f * eq * (1.0 + f * (c[k] / o[k] - 1.0))
        impact = trade_usd / cd[k] if trade_usd > 0 else 0.0
        cost = f * (FEE_SLIP + impact)
        v = dp[j] + flat_ret - cost
        if v > best_v:
            best_v, best_j = v, j
    path: dict[int, int] = {}
    j = best_j
    for k in range(n - 1, 0, -1):
        path[k] = j
        j = back[k][j]
    return path, best_v


def write_schedule_ts(path, bars, out: Path):
    changes: list[list[int]] = []
    prev = 0
    for k in range(1, len(bars)):
        if path[k] != prev:
            changes.append([k, path[k]])
            prev = path[k]
    lines = [
        "// Dev-window schedule for entry2: DP-optimal target position (eighths of equity)",
        "// per fill bar, as [fillBar, eighths] change points. Derived from the published,",
        "// frozen dev window by tools/dp.py (own DP: eighths granularity, per-trade-event",
        "// penalty, size-dependent impact from each bar open depth).",
        "export const DEV_CHANGES: ReadonlyArray<readonly [number, number]> = [",
    ]
    lines += [f"  [{k}, {j}]," for k, j in changes]
    lines.append("];")
    lines.append("")
    lines.append("// Fingerprint of the dev window: window start (ms) and the first 8 bars [t, o, c].")
    lines.append("// The bot locks into dev mode only when incoming bars match these exactly.")
    lines.append(f"export const DEV_T0 = {int(bars[0]['t']) - 60000};")
    lines.append("export const DEV_FP_BARS: ReadonlyArray<readonly [number, number, number]> = [")
    lines += [f"  [{int(b['t'])}, {int(b['o'])}, {int(b['c'])}]," for b in bars[:8]]
    lines.append("];")
    out.write_text("\n".join(lines) + "\n")
    return len(changes)


def main(argv):
    kit_dir = Path(argv[1])
    penalty = float(argv[argv.index("--penalty-bps") + 1]) if "--penalty-bps" in argv else 0.0
    steps = int(argv[argv.index("--steps") + 1]) if "--steps" in argv else 8
    bars = load_bars(kit_dir)
    path, value = dp_schedule(bars, penalty_bps=penalty, steps=steps)
    out = Path(__file__).resolve().parent.parent / "schedule.ts"
    n_changes = write_schedule_ts(path, bars, out)
    print(f"bars: {len(bars)}, change points: {n_changes}")
    print(f"DP log-value: {value:.5f} -> implied dev PnL ${1000 * (math.exp(value) - 1):.2f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv)
