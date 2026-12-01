"""Turn results/report.json into results/REPORT.md (tables only; the numbers are what the code produced)."""
import json
from pathlib import Path

r = json.loads(Path("results/report.json").read_text())
o = []
o.append(f"# Experiment report (synthetic data, {r['config']['days']} days, seed {r['config']['seed']})\n")
m = r["model"]
o.append(f"Forecast of the {r['config']['horizon_s']} s forward mid-price return, fitted on the first 40% of the data.\n")
o.append("| | IC | R² | n |\n|---|---|---|---|")
for k, name in (("in_sample", "train"), ("out_of_sample", "test")):
    o.append(f"| {name} | {m[k]['ic']:.3f} | {m[k]['r2_oos']:.4f} | {m[k]['n']} |")
o.append("\n## Strategies on the test period (USD)\n")
o.append("| strategy | total PnL | inventory | execution | fees | funding | fills | 95% CI mean PnL/min |\n|---|---|---|---|---|---|---|---|")
for n, s in r["strategies"].items():
    lo, hi = s["ci95_mean_pnl_per_min"]
    o.append(f"| {n} | {s['total_pnl']:.0f} | {s['inventory_pnl']:.0f} | {s['execution_pnl']:.0f} | {s['fees']:.0f} | {s['funding']:.0f} | {s['fills']} | [{lo:.2f}, {hi:.2f}] |")
o.append("\n## Maker fee sweep (forecast-skewed quoting)\n")
o.append("| maker fee (bps, negative = rebate) | total PnL |\n|---|---|")
for x in r["fee_sweep"]:
    o.append(f"| {x['maker_fee_bps']} | {x['total_pnl']:.0f} |")
c = r["funding_carry_365d"]
o.append(f"\n## Funding carry (cash-and-carry, synthetic funding, 365 days)\n\nNet {c['net']:.0f} USD on 100 000 USD notional = {c['annualised_net_pct']:.1f}% per year after opening/closing fees.\n")
Path("results/REPORT.md").write_text("\n".join(o) + "\n")
print("wrote results/REPORT.md")
