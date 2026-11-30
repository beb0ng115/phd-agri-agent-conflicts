"""Extended test (27 Nov 2026): all five AGC compartments with probes, two primary agents.

Labelled compartments (scale): Trigger, Agrifusion — all scored cases (dev + holdout), configs SYS (Mistral
primary; cached from the first full run) and SYS[qwen] (Qwen3-235B primary).
Unlabelled compartments: IDEAS, MuGrow, Tomatonuts — no ground truth; every second day; thresholds, model tool
and memory are TRANSFERRED from the two labelled teams. Only behaviour can be reported there.

Usage: python extended.py <timeseries_dir> <out_dir>
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ARGS = list(sys.argv); sys.argv = sys.argv[:1]
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import GradientBoostingClassifier  # noqa: E402

import system as SY  # noqa: E402
from agc_cases import COLS, TZ  # noqa: E402
from pipeline import Caller, probe_index, validate  # noqa: E402
from spec_cases import local_refs  # noqa: E402

UNLAB = {"ideas": ("2024-09-26", "2024-11-11"), "mugrow": ("2024-09-26", "2024-11-10"), "tomatonuts": ("2024-09-26", "2024-11-20")}


def load_nomass(path, weather_path):
    d = pd.read_csv(path, usecols=lambda c: c == "time" or c in COLS).rename(columns=COLS)
    d["time"] = pd.to_datetime(d.time, utc=True).dt.tz_convert(TZ)
    d = d.set_index("time")
    w = pd.read_csv(weather_path, usecols=["time", "weather/radiation_global", "weather/air_temperature.outside"])
    w["time"] = pd.to_datetime(w.time, utc=True).dt.tz_convert(TZ)
    w = w.set_index("time").rename(columns={"weather/radiation_global": "rad_out", "weather/air_temperature.outside": "t_out"})
    d = d.join(w, how="left")
    d["dflow"] = d.irr_min_today.diff().clip(lower=0)
    last = d.index.to_series().where(d.dflow > 0).ffill()
    d["h_since_irr"] = (d.index.to_series() - last).dt.total_seconds() / 3600
    d["rad_sum_today"] = d.rad_out.clip(lower=0).groupby(d.index.date).cumsum() * 300 / 1e6
    return d


def build_unlabelled(ts, C):
    Wh = max(((SY.bacc(C.dry, (C.h >= H).astype(int)), H) for H in np.arange(0.5, 24, 0.5)))[1]
    Pt = max(((SY.bacc(C.dry, (C.idx < th).astype(int)), th) for th in np.arange(-1.0, 2.0, 0.05)))[1]
    gb = GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=0).fit(C[SY.FEATS].values, C.dry.values)
    rows = []
    for comp, (start, end) in UNLAB.items():
        d = load_nomass(f"{ts}/{comp}.csv", f"{ts}/weather.csv")
        d = d.loc[(pd.Timestamp(start) - pd.Timedelta("1D")).strftime("%Y-%m-%d"): end]
        pts = d[(d.index.minute == 0) & d.index.hour.isin(range(7, 18))].loc[start:end].dropna(subset=["p1", "p2", "p3"])
        days = sorted(set(pts.index.date))
        refs = {}
        for t, row in pts.iterrows():
            day = t.date()
            if days.index(day) % 2:      # every second day
                continue
            if day not in refs:
                refs[day] = local_refs(d, day)
            win = d.loc[t - pd.Timedelta("3h"): t - pd.Timedelta("5min")]
            pm = win[["p1", "p2", "p3"]].mean(axis=1)
            rows.append({"comp": comp, "t": t, "day": day, "pid": f"{comp}-{t:%Y%m%d%H}", "row": row, "win": win, "refs": refs[day],
                         "hour": float(t.hour), "idx": probe_index(win, refs[day]), "h": row.h_since_irr, "rad": row.rad_sum_today,
                         "drain": win.drain_l_m2_today.iloc[-1], "irr": win.irr_min_today.iloc[-1], "dprobe": pm.iloc[-1] - pm.iloc[0],
                         "flags": validate(win), "dry": np.nan, "deficit": np.nan, "tau": np.nan, "Wh": Wh, "Pt": Pt})
    U = pd.DataFrame(rows)
    for f in SY.FEATS:
        U[f] = U[f].astype(float)
        U[f] = U.groupby("comp")[f].transform(lambda v: v.fillna(v.median()))
    U["pv"] = np.where(U.idx < Pt, "dry", "adequate"); U["wv"] = np.where(U.h >= Wh, "dry", "adequate")
    U["p_gb"] = gb.predict_proba(U[SY.FEATS].values)[:, 1]
    print("unlabelled cases", U.comp.value_counts().to_dict(), "pooled thresholds Wh", Wh, "Pt", round(Pt, 2), flush=True)
    return U


def main():
    ts, out = ARGS[1], Path(ARGS[2]); out.mkdir(parents=True, exist_ok=True)
    C = SY.build(ts)
    U = build_unlabelled(ts, C)
    K = Caller(out / "calls.jsonl")
    jobs = [("SYS[qwen]", c) for c in C[C.scored].itertuples()]
    for name in ("SYS", "SYS[qwen]"):
        cfg = dict(SY.CONFIGS[name], memory="other")
        SY.CONFIGS[name + " transfer"] = cfg
        jobs += [(name + " transfer", c) for c in U.itertuples()]
    print("jobs", len(jobs), flush=True)
    res = []
    with ThreadPoolExecutor(24) as ex:
        for (n, case), (outc, cost, calls) in zip(jobs, ex.map(lambda j: SY.decide(j[0], SY.CONFIGS[j[0]], C, j[1], K), jobs)):
            res.append({"config": n, "pid": case.pid, "comp": case.comp, "hour": case.hour, "dry": case.dry, "deficit": case.deficit,
                        "tau": case.tau, "pv": case.pv, "wv": case.wv, "p_gb": case.p_gb, "outcome": outc, "cost": cost, "calls": calls})
    pd.DataFrame(res).to_csv(out / "outcomes.csv", index=False)
    print("calls", len(K.cache), "USD", round(sum(r["cost"] for r in K.cache.values()), 2), flush=True)


if __name__ == "__main__":
    main()
