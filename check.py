"""The project's check: fails loudly if the history features peek at the future or the evaluation breaks.

    ./venv/bin/python check.py

1. for 400 random test inspections, a slow independent loop over the raw rows recomputes each history feature
   from strictly earlier inspections and matches the fast cumulative-sum version
2. refitting reproduces the AUCs; the scheduling test and the gains curve (two separate code paths) agree
3. the leak demo holds; every published file is aggregate (no names, no rows)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import analysis as A

R = Path(__file__).parent / "results"


def main():
    d = A.load()
    c = A.build(d)
    tr, te, y, preds, gb, X = A.fit(c)

    d = d[d["license_"].notna() & (d["license_"] != "0")]
    by_lic = {k: g for k, g in d.groupby("license_")}
    sample = c[te].sample(400, random_state=1)
    for _, r in sample.iterrows():
        past = by_lic[r["license_"]]
        past = past[past["date"] < r["date"]]
        done = past[past["results"].isin(A.DONE)]
        assert r["prior_inspections"] == len(past)
        assert r["prior_fails"] == (done["results"] == "Fail").sum()
        if len(done):
            nv = np.where(done["violations"].notna(), done["violations"].fillna("").str.count(r"\|") + 1, 0)
            assert abs(r["mean_violations"] - nv.mean()) < 1e-9
            assert abs(r["prior_fail_share"] - (done["results"] == "Fail").mean()) < 1e-9
        if len(past):
            assert r["days_since_last"] == (r["date"] - past["date"].max()).days
        else:
            assert np.isnan(r["days_since_last"])

    m = json.loads((R / "metrics.json").read_text())
    for k in ["gradient boosting", "logistic regression"]:
        assert abs(roc_auc_score(y[te], preds[k]) - m[k]["auc"]) < 1e-9
    s = json.loads((R / "schedule.json").read_text())
    g = pd.read_csv(R / "gains.csv").set_index("share_inspected")
    for k in ["gradient boosting", "logistic regression"]:
        assert abs(s[k]["share_in_first_half_reordered"] - g.loc[0.5, k]) < 0.005
        assert s[k]["days_sooner"] > 0
    assert abs(s["random order (average of 20)"]["days_sooner"]) < 0.5
    assert m["leaky: lifetime fail share (uses the future)"]["auc"] > m["logistic regression"]["auc"] + 0.1

    for f in R.iterdir():
        text = f.read_text()
        if f.suffix == ".csv":
            assert len(pd.read_csv(f)) < 100, f.name
        assert "dba_name" not in text and "violations\"" not in text
    lr = s["logistic regression"]
    print(f"OK: 400 sampled histories match a slow loop over earlier inspections only; AUC {m['logistic regression']['auc']:.3f} "
          f"reproduced; risk order finds failures {lr['days_sooner']:.1f} days sooner ({100 * lr['share_in_first_half_reordered']:.0f}% "
          f"in the first half vs {100 * lr['share_in_first_half_actual']:.0f}%), random order ~0; leak demo {m['leaky: lifetime fail share (uses the future)']['auc']:.3f}")


if __name__ == "__main__":
    main()
