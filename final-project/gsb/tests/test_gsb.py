"""python -B final-project/gsb/tests/test_gsb.py   (about a minute; needs the FAR-Trans CSVs, not the GSB outcomes)"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import gsb_data as g  # noqa: E402
import ranker  # noqa: E402

CUT = "2021-03-01"
st = g.Store()
w = g.window(st, CUT)


def test_nothing_from_the_official_window_is_loaded():
    for table in (st.buys, st.sells, st.prices):
        assert table.day.max() < g.WALL


def test_features_do_not_see_the_label_window():
    """The same customers get identical features when every row from the cutoff on is removed from the data."""
    blind = g.window(g.Store(wall=g.T(CUT)), CUT, w["users"])
    assert blind["items"] == w["items"] and blind["names"] == w["names"] and "Y" not in blind
    np.testing.assert_array_equal(blind["X"], w["X"])
    np.testing.assert_array_equal(blind["cand"], w["cand"])


def test_label_windows_close_before_the_prediction_date():
    grid = {c: {"cutoff": g.T(c)} for c in ranker.MONTHS(ranker.TRAIN_FROM, "2021-07-01")}
    for at in ranker.VALID + ["2021-09-01"]:
        last = max(t["cutoff"] for t in ranker.closed(grid, at))
        assert g.label_end(last) <= g.T(at)
    try:
        g.window(st, "2021-08-01")
    except ValueError:
        return
    raise AssertionError("a window that crosses the official cutoff must be refused")


def test_metric_and_latest_buy_equal_the_starter():
    starter = ranker.hw3().load_starter()
    assets, _, history, truth, _, _ = starter.load_data(g.DATA, CUT, g.HORIZON)
    pop, events = starter.popularity_scores(history, assets), starter.scan_recent_events(g.DATA, CUT, assets)
    lists = starter.recency_rankings({u: {"eligible_asset_ids": sorted(assets)} for u in w["users"]}, pop, events)
    theirs = [starter.ndcg10(lists[u]["latest_buy"], truth[u]) for u in w["users"]]
    np.testing.assert_allclose(g.ndcg(g.latest_buy(w), w), theirs, atol=1e-12)


def test_prediction_file():
    path, run = ranker.OUT / "predictions.csv", ranker.OUT / "run.json"
    if not path.exists():
        return print("  predictions.csv not written yet: skipped")
    rows = list(csv.DictReader(path.open(encoding="utf-8", newline="")))
    assert len(rows) == 4330 and len({r["method"] for r in rows}) == 1
    eligible, lists = st.eligible(g.WALL), {}
    for r in rows:
        lists.setdefault(r["user_id"], []).append((int(r["rank"]), r["ISIN"]))
    assert len(lists) == 433
    for x in lists.values():
        assert [k for k, _ in x] == list(range(1, 11)) and len({i for _, i in x}) == 10 and {i for _, i in x} <= eligible
    assert json.loads(run.read_text())["predictions_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
