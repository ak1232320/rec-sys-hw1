"""Input file for Starchenko's fine-tuned Qwen3-8B on the GSB customers and on the past monthly cohorts.

Text = `pair_text` of starchenko/build_ft_data.py, unchanged: one line per (customer, eligible past asset).
Cohorts 2020-07-01 ... 2021-07-01 (the LoRA's own training labels end before 2020-07-01, so every score is out
of sample) and the 433 official customers at 2021-09-01. No label is written and no outcome is read.
  python -B final-project/gsb/src/llm_pairs.py --package FAR_Trans_GSB_Final_433_v2
Writes final-project/gsb/llm_scores/gsb_pairs.jsonl.gz.
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gsb_data as g  # noqa: E402

sys.path.insert(0, str(g.REPO / "final-project/starchenko"))
from build_ft_data import load_starter, pair_text  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--package", type=Path, required=True)
package = ap.parse_args().package.resolve()
official = (package / "users.txt").read_text(encoding="utf-8").split()
st, starter = g.Store(), load_starter()
out = g.REPO / "final-project/gsb/llm_scores/gsb_pairs.jsonl.gz"
out.parent.mkdir(parents=True, exist_ok=True)
total = 0
with gzip.open(out, "wt", encoding="utf-8") as f:
    for c in [str(x.date()) for x in g.pd.date_range("2020-07-01", "2021-07-01", freq="MS")] + [str(g.WALL.date())]:
        users = official if g.T(c) == g.WALL else st.cohort(c)
        assets, _, history, _, _, _ = starter.load_data(g.DATA, c, 1)
        pop, events = starter.popularity_scores(history, assets), starter.scan_recent_events(g.DATA, c, assets)
        cut, n = g.T(c), 0
        for u in users:
            buys, sells = {}, {}
            for d, isin, kind in sorted(events.get(u, ())):
                (buys if kind == "Buy" else sells).setdefault(isin, []).append(d)
            assert buys and max(b[-1] for b in buys.values()) < c
            past = sorted(buys, key=lambda i: (-g.T(buys[i][-1]).toordinal(), i))
            user_days = (cut - g.T(max(b[-1] for b in buys.values()))).days
            for rank, i in enumerate(past, 1):
                text = pair_text(c, assets[i], buys[i], sells.get(i, []), rank, len(past), user_days, pop[i])
                f.write(json.dumps({"key": f"{c}|{u}", "isin": i, "rank": rank, "text": text}, ensure_ascii=False) + "\n")
                n += 1
        total += n
        print(c, len(users), "customers", n, "pairs", flush=True)
print("total", total, "pairs ->", out, f"{out.stat().st_size / 1e6:.1f} MB")
