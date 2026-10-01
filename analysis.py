"""Step 2: rank Chicago's routine (canvass) food inspections by risk of failing, and test whether inspecting in that
order finds failures sooner.

    ./venv/bin/python analysis.py

Every feature is built from the establishment's EARLIER inspections only (strictly before the inspection date).
Train on 2019-2023 canvass inspections, test on 2024 to September 2026. The scheduling test reorders each two-month
window's real inspections by predicted risk, keeping the same inspection dates, the way the City evaluated its own model.
Only aggregates are written (no business names, no violation text).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = Path(__file__).parent
TRAIN = ("2019-01-01", "2023-12-31")
TEST = ("2024-01-01", "2026-09-30")
DONE = ["Pass", "Pass w/ Conditions", "Fail"]
NUMERIC = ["prior_inspections", "prior_fails", "prior_fail_share", "prior_conditions_share", "mean_violations", "days_since_last",
           "days_since_canvass", "complaints_365", "last_violations", "years_known"]
CATEGORICAL = ["last_result", "risk", "facility", "zip", "month"]


def load():
    d = pd.read_csv(HERE / "data" / "raw" / "inspections.csv", dtype=str)
    d["date"] = pd.to_datetime(d["inspection_date"])
    return d


def history(d):
    """One row per (license, day), then each day's view of the PAST: cumulative counts shifted by one day."""
    d = d[d["license_"].notna() & (d["license_"] != "0")].copy()
    d["done"] = d["results"].isin(DONE)
    d["fail"] = (d["results"] == "Fail").astype(int)
    d["complaint"] = d["inspection_type"].str.contains("Complaint", na=False).astype(int)
    d["violations_n"] = np.where(d["violations"].notna(), d["violations"].fillna("").str.count(r"\|") + 1, 0)
    sev = {"Fail": 3, "Pass w/ Conditions": 2, "Pass": 1}
    d["sev"] = d["results"].map(sev).fillna(0)
    d["conditions"] = (d["results"] == "Pass w/ Conditions").astype(int)
    d["viol_done"] = np.where(d["done"], d["violations_n"], 0)
    day = d.sort_values("date").groupby(["license_", "date"]).agg(
        n=("inspection_id", "size"), done=("done", "sum"), fails=("fail", "sum"), complaints=("complaint", "sum"),
        conditions=("conditions", "sum"), viol_done=("viol_done", "sum"),
        canvass=("inspection_type", lambda s: int((s == "Canvass").any())), viol=("violations_n", "max"), sev=("sev", "max")).reset_index()
    g = day.groupby("license_")
    day["prior_inspections"] = g["n"].cumsum() - day["n"]
    day["prior_done"] = g["done"].cumsum() - day["done"]
    day["prior_fails"] = g["fails"].cumsum() - day["fails"]
    day["prior_fail_share"] = (day["prior_fails"] / day["prior_done"]).where(day["prior_done"] > 0)
    day["prior_conditions_share"] = ((g["conditions"].cumsum() - day["conditions"]) / day["prior_done"]).where(day["prior_done"] > 0)
    day["mean_violations"] = ((g["viol_done"].cumsum() - day["viol_done"]) / day["prior_done"]).where(day["prior_done"] > 0)
    day["days_since_last"] = (day["date"] - g["date"].shift()).dt.days
    last_canvass = day["date"].where(day["canvass"] == 1)
    day["days_since_canvass"] = (day["date"] - last_canvass.groupby(day["license_"]).shift().groupby(day["license_"]).ffill()).dt.days
    day["last_violations"] = g["viol"].shift()
    day["last_result"] = g["sev"].shift().map({3: "Fail", 2: "Pass w/ Conditions", 1: "Pass", 0: "no result"}).fillna("first seen")
    day["years_known"] = (day["date"] - g["date"].transform("min")).dt.days / 365.25
    roll = (day.set_index("date").groupby("license_")["complaints"].rolling("365D", closed="left").sum().reset_index())
    assert (roll["license_"].values == day["license_"].values).all() and (roll["date"].values == day["date"].values).all()
    day["complaints_365"] = roll["complaints"].fillna(0).values
    return day


def build(d):
    """Canvass inspections with a pass/fail result, joined to their history."""
    day = history(d)
    c = d[(d["inspection_type"] == "Canvass") & d["results"].isin(DONE) & d["license_"].notna() & (d["license_"] != "0")].copy()
    c = c.merge(day.drop(columns=["n", "done", "fails", "complaints", "conditions", "viol_done", "canvass", "viol", "sev"]),
                on=["license_", "date"], how="left")
    c["failed"] = (c["results"] == "Fail").astype(int)
    c["risk"] = c["risk"].fillna("unknown")
    top_fac = c["facility_type"].value_counts().index[:8]
    c["facility"] = c["facility_type"].where(c["facility_type"].isin(top_fac), "other")
    top_zip = c["zip"].value_counts().index[:60]
    c["zip"] = c["zip"].where(c["zip"].isin(top_zip), "other")
    c["month"] = c["date"].dt.month.astype(str)
    return c


def cats(f):
    f = f.copy()
    for col in CATEGORICAL:
        f[col] = f[col].astype(str).astype("category")
    return f


def logit():
    pre = ColumnTransformer([("num", make_pipeline(StandardScaler()), NUMERIC), ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])
    return make_pipeline(pre, LogisticRegression(max_iter=3000))


def fit(c):
    tr = c["date"].between(*TRAIN).values
    te = c["date"].between(*TEST).values
    X = cats(c[NUMERIC + CATEGORICAL])
    y = c["failed"].values
    gb = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, categorical_features="from_dtype",
                                        early_stopping=True, validation_fraction=0.15, random_state=0).fit(X[tr], y[tr])
    Xl = c[NUMERIC + CATEGORICAL].copy()
    Xl[NUMERIC] = Xl[NUMERIC].fillna(-1)                         # "never" as -1; the one-hot columns carry first-seen
    Xl[CATEGORICAL] = Xl[CATEGORICAL].astype(str)
    lr = logit().fit(Xl[tr], y[tr])
    heuristic = (c["last_result"] == "Fail") * 2 + (c["last_result"] == "Pass w/ Conditions") + (c["risk"] == "Risk 1 (High)") * 0.5
    preds = {"gradient boosting": gb.predict_proba(X[te])[:, 1], "logistic regression": lr.predict_proba(Xl[te])[:, 1],
             "rule: failed last time, then high risk": heuristic.values[te] + np.random.default_rng(0).random(te.sum()) * 1e-3}
    return tr, te, y, preds, gb, X


def schedule(t, score, window="2MS"):
    """Within each two-month window, give the real inspection dates to inspections in descending score order.
    Returns, for failures, the average days from window start (actual vs reordered) and the share found in the first half."""
    t = t.assign(score=score)
    t["w"] = pd.to_datetime(t["date"].dt.year.astype(str) + "-" + (((t["date"].dt.month - 1) // 2) * 2 + 1).astype(str) + "-01")
    actual, reordered, first_half_a, first_half_r, nf = [], [], 0, 0, 0
    for w, s in t.groupby("w"):
        dates = np.sort(s["date"].values)
        order = s.sort_values("score", ascending=False, kind="stable")
        new_date = pd.Series(dates, index=order.index)
        fails = s["failed"] == 1
        start = np.datetime64(w)
        actual += list((s.loc[fails, "date"].values - start) / np.timedelta64(1, "D"))
        reordered += list((new_date[fails[fails].index].values - start) / np.timedelta64(1, "D"))
        half = len(s) // 2
        rank_actual = s["date"].rank(method="first")
        first_half_a += int((rank_actual[fails] <= half).sum())
        first_half_r += int(fails.loc[order.index[:half]].sum())
        nf += int(fails.sum())
    return {"failures": nf, "mean_days_actual": float(np.mean(actual)), "mean_days_reordered": float(np.mean(reordered)),
            "days_sooner": float(np.mean(actual) - np.mean(reordered)),
            "share_in_first_half_actual": first_half_a / nf, "share_in_first_half_reordered": first_half_r / nf}


def gains(t, score):
    """Share of failures found after each share of a window's inspections, pooled over the two-month windows."""
    t = t.assign(score=score)
    t["w"] = t["date"].dt.year * 10 + (t["date"].dt.month - 1) // 2
    pos = t.groupby("w")["score"].rank(ascending=False, method="first") / t.groupby("w")["score"].transform("size")
    f = pos[t["failed"] == 1]
    return [float((f <= q).mean()) for q in np.linspace(0.05, 1, 20)]


def main():
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    d = load()
    c = build(d)
    tr, te, y, preds, gb, X = fit(c)
    funnel = {"inspections downloaded (Jul 2017 - Sep 2026)": len(d),
              "canvass inspections with pass/fail result": int(len(c)),
              "train: 2019-2023": int(tr.sum()), "test: Jan 2024 - Sep 2026": int(te.sum()),
              "fail rate train": float(y[tr].mean()), "fail rate test": float(y[te].mean())}
    (out / "funnel.json").write_text(json.dumps(funnel, indent=2) + "\n")
    print(json.dumps(funnel, indent=1))

    t = c.loc[te, ["date", "failed"]].reset_index(drop=True)
    rng = np.random.default_rng(0)
    metrics, sched = {}, {}
    for k, p in preds.items():
        cut = np.quantile(p, 0.8)
        metrics[k] = {"auc": roc_auc_score(y[te], p), "pr_auc": average_precision_score(y[te], p),
                      "top20_recall": float((p >= cut)[y[te] == 1].mean()), "top20_fail_rate": float(y[te][p >= cut].mean())}
        sched[k] = schedule(t, p)
    sched["random order (average of 20)"] = {key: float(np.mean([schedule(t, rng.random(len(t)))[key] for _ in range(20)]))
                                             for key in ["mean_days_actual", "mean_days_reordered", "days_sooner", "share_in_first_half_actual", "share_in_first_half_reordered"]}
    done = d[d["results"].isin(DONE)]
    lifetime = (done["results"] == "Fail").groupby(done["license_"]).mean()    # WRONG on purpose: uses this and future results
    leak = c.loc[te, "license_"].map(lifetime).values
    metrics["leaky: lifetime fail share (uses the future)"] = {"auc": roc_auc_score(y[te], leak), "pr_auc": average_precision_score(y[te], leak)}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    order_actual = -t["date"].rank(method="first").values                  # earlier date = earlier in the window
    curves = {"actual order": gains(t, order_actual), "logistic regression": gains(t, preds["logistic regression"]),
              "gradient boosting": gains(t, preds["gradient boosting"]), "rule: failed last time, then high risk": gains(t, preds["rule: failed last time, then high risk"])}
    pd.DataFrame(curves, index=np.round(np.linspace(0.05, 1, 20), 2)).rename_axis("share_inspected").round(4).to_csv(out / "gains.csv")
    (out / "schedule.json").write_text(json.dumps(sched, indent=2) + "\n")
    print(pd.DataFrame(metrics).T.round(3).to_string())
    print(pd.DataFrame(sched).T.round(3).to_string())

    bins = pd.qcut(preds["gradient boosting"], 10, labels=False)
    pd.DataFrame({"decile": bins + 1, "p": preds["gradient boosting"], "y": y[te]}).groupby("decile").agg(
        predicted=("p", "mean"), failed=("y", "mean"), n=("y", "size")).round(4).to_csv(out / "deciles.csv")

    lr = c.loc[te].assign(p=preds["gradient boosting"])
    by_last = lr.groupby("last_result").agg(n=("failed", "size"), fail_rate=("failed", "mean"), predicted=("p", "mean")).round(4)
    by_last.to_csv(out / "by_last_result.csv")
    print(by_last)

    from sklearn.inspection import permutation_importance
    imp = permutation_importance(gb, X[te], y[te], scoring="roc_auc", n_repeats=5, random_state=0)
    pd.DataFrame({"feature": NUMERIC + CATEGORICAL, "auc_drop": imp.importances_mean, "sd": imp.importances_std}).sort_values(
        "auc_drop", ascending=False).round(4).to_csv(out / "importance.csv", index=False)
    print(pd.read_csv(out / "importance.csv").to_string(index=False))


if __name__ == "__main__":
    main()
