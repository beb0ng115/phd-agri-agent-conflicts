"""RT1 / RQ1 (round 1, exploratory): catalogue of data disagreements per decision point.

Decision points: each scheduled watering, 07:00-17:00 hourly, from the date the
hourly schedule ran stably (7 Nov 2026). For each decision point we look at the
window before it and flag level-2 disagreements (see proposal, Definitions).
No ground truth is used here; level 3 (conflict = changes the decision) needs the
agronomic water threshold and is not computed yet.

Thresholds are PROVISIONAL (round 1 is exploratory). They will be fixed and
pre-registered before round 2.

Usage:
  python rq1_catalogue.py <sensors_export.csv> <site_archive.json> <site_prev.json> <out_dir>
"""
import json
import sys
from pathlib import Path

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
TZ = "Asia/Bangkok"
START, END = "2026-11-07", "2026-11-25"
WINDOW = pd.Timedelta("55min")  # window ends 5 min before the full hour (before the pulse)

SOURCES = {
    "soil:soilsensor-347efc": "RS_A",
    "soil:soilsensor-32ae28": "RS_B",
    "plant:5c857e14214c": "MF_1",
    "plant:5c857e14272a": "MF_2",
    "plant:5c857e142738": "MF_3",
    "mijia": "AIR_IN",
}


def load_sensors(path):
    df = pd.read_csv(path, parse_dates=["time_utc"])
    df = df[df.source.isin(SOURCES) & df.metric.isin(["moisture", "ec", "temp", "lux", "humi",
                                                      "nitrogen", "phosphorus", "potassium", "salinity"])]
    df["t"] = df.time_utc.dt.tz_convert(TZ).dt.tz_localize(None)
    df["s"] = df.source.map(SOURCES)
    wide = df.pivot_table(index="t", columns=["s", "metric"], values="value", aggfunc="mean")
    return wide.resample("5min").mean()


def load_weather(archive, prev):
    a = pd.DataFrame(json.load(open(archive))["hourly"])
    p = pd.DataFrame(json.load(open(prev))["hourly"])
    a["time"], p["time"] = pd.to_datetime(a.time), pd.to_datetime(p.time)
    w = a.set_index("time").join(p.set_index("time")[[c for c in p.columns if "previous" in c]], how="left")
    return w


def slope_per_hour(s):
    s = s.dropna()
    if len(s) < 4:
        return np.nan
    x = (s.index - s.index[0]).total_seconds() / 3600
    return np.polyfit(x, s.values, 1)[0]


def night_noise(series, q=0.75):
    """Typical |hourly slope| at night (no irrigation) -> noise floor for 'trend' decisions."""
    night = series[(series.index.hour >= 19) | (series.index.hour < 5)].dropna()
    sl = night.resample("1h").apply(slope_per_hour).abs().dropna()
    return sl.quantile(q) if len(sl) else np.nan


def main(sensor_csv, archive, prev, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    X = load_sensors(sensor_csv)
    W = load_weather(archive, prev)

    soil = ["RS_A", "RS_B", "MF_1", "MF_2", "MF_3"]
    # noise floor = max(night p75 slope, sensor resolution per hour); Mi Flora reports integers
    resolution = {"RS": {"moisture": 0.1, "ec": 1.0}, "MF": {"moisture": 1.0, "ec": 1.0}}
    noise = {(s, m): max(night_noise(X[(s, m)]), resolution[s[:2]][m])
             for s in soil for m in ["moisture", "ec"] if (s, m) in X}

    # sensor-weather: normal relation indoor-outdoor ~ a + b*radiation, fitted on all hours
    air = X[("AIR_IN", "temp")].resample("1h").mean().rename("t_in").to_frame().join(W[["temperature_2m", "shortwave_radiation"]])
    air["gap"] = air.t_in - air.temperature_2m
    ok = air.dropna()
    b, a = np.polyfit(ok.shortwave_radiation, ok.gap, 1)
    air["resid"] = air.gap - (a + b * air.shortwave_radiation)
    mad = (air.resid - air.resid.median()).abs().median()

    # forecast-actual: day-ahead forecast vs model analysis
    fc_err_t = (W.temperature_2m_previous_day1 - W.temperature_2m).abs()
    t_tol = fc_err_t.loc["2026-10-01":START].quantile(0.9)

    rows = []
    for day in pd.date_range(START, END, freq="D", inclusive="left"):
        for h in range(7, 18):
            t = day + pd.Timedelta(hours=h)
            win = X.loc[t - pd.Timedelta("60min"): t - pd.Timedelta("5min")]
            r = {"t": t, "hour": h}
            sl = {}
            for s in soil:
                for m in ["moisture", "ec"]:
                    if (s, m) in win:
                        v = slope_per_hour(win[(s, m)])
                        n = noise.get((s, m), np.nan)
                        sl[(s, m)] = 0 if (np.isnan(v) or abs(v) <= n) else np.sign(v)
            for m in ["moisture", "ec"]:
                pairs_x = [(p, q) for p in ["RS_A", "RS_B"] for q in ["MF_1", "MF_2", "MF_3"]]
                pairs_w = [("RS_A", "RS_B"), ("MF_1", "MF_2"), ("MF_1", "MF_3"), ("MF_2", "MF_3")]
                def opp(pairs):
                    return sum(1 for p, q in pairs if sl.get((p, m), 0) * sl.get((q, m), 0) < 0)
                r[f"{m}_opp_cross"] = opp(pairs_x)
                r[f"{m}_opp_within"] = opp(pairs_w)
                r[f"{m}_opp_rsrs"] = opp([("RS_A", "RS_B")])
                r[f"{m}_opp_mfmf"] = opp([("MF_1", "MF_2"), ("MF_1", "MF_3"), ("MF_2", "MF_3")])
            # soil temperature: RS vs MF probe temperature, beyond 2 deg C (provisional)
            ts = {s: win[(s, "temp")].mean() for s in soil if (s, "temp") in win}
            rs = np.nanmean([ts.get("RS_A", np.nan), ts.get("RS_B", np.nan)])
            mf = np.nanmean([ts.get(k, np.nan) for k in ["MF_1", "MF_2", "MF_3"]])
            r["soilT_rs_minus_mf"] = rs - mf
            hr = t.floor("h") - pd.Timedelta("1h")
            r["air_resid"] = air.resid.get(hr, np.nan)
            r["air_disagree"] = abs(r["air_resid"]) > 3 * 1.4826 * mad if not np.isnan(r["air_resid"]) else np.nan
            nxt = W.loc[t: t + pd.Timedelta("3h")]
            r["fc_temp_disagree"] = bool((fc_err_t.loc[t: t + pd.Timedelta("3h")] > t_tol).any())
            r["fc_rain_disagree"] = bool(((nxt.precipitation_previous_day1 >= 1) != (nxt.precipitation >= 1)).any())
            rows.append(r)

    D = pd.DataFrame(rows).set_index("t")
    D["soilT_disagree"] = D.soilT_rs_minus_mf.abs() > 2
    flags = {
        "moisture: RS vs MiFlora opposite trend": D.moisture_opp_cross > 0,
        "moisture: same-type opposite trend": D.moisture_opp_within > 0,
        "EC: RS vs MiFlora opposite trend": D.ec_opp_cross > 0,
        "soil temp: RS vs MiFlora > 2 C": D.soilT_disagree,
        "indoor vs outdoor air: off normal relation": D.air_disagree.astype(float) > 0,
        "day-ahead forecast vs analysis (temp, next 3 h)": D.fc_temp_disagree,
        "day-ahead forecast vs analysis (rain, next 3 h)": D.fc_rain_disagree,
    }
    F = pd.DataFrame(flags)
    F["any"] = F.any(axis=1)
    summary = F.mean().mul(100).round(1).rename("% of decision points")
    by_hour = F.groupby(D.hour).mean().mul(100).round(0)

    # derived channels (static): correlation of N, P, K, salinity with EC per RS probe
    der = {}
    for s in ["RS_A", "RS_B"]:
        sub = X[s].dropna()
        sub = sub[sub.ec > 0]
        der[s] = {k: round(sub.ec.corr(sub[k]), 4) for k in ["nitrogen", "phosphorus", "potassium", "salinity"] if k in sub}

    D.to_csv(out / "rq1_decision_points.csv")
    by_hour.to_csv(out / "rq1_by_hour.csv")
    with open(out / "rq1_summary.txt", "w") as f:
        f.write(f"Decision points: {len(D)} ({START} to {END}, 07:00-17:00)\n\n")
        f.write(summary.to_string() + "\n\n")
        f.write("Share of decision points with each disagreement, by hour (%):\n" + by_hour.T.to_string() + "\n\n")
        f.write(f"Derived channels, r with EC: {der}\n")
        f.write(f"Indoor-outdoor gap model: gap = {a:.2f} + {b:.4f} * SW radiation (W/m2); MAD of residual {mad:.2f} C\n")
        f.write(f"Day-ahead temp forecast tolerance (p90 of Oct errors): {t_tol:.2f} C\n")
        f.write("Noise floors (|slope|/h, night p75): " + ", ".join(f"{k[0]}-{k[1]}={v:.2f}" for k, v in noise.items()) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4.2))
    M = by_hour.drop(columns="any").T
    im = ax.imshow(M.values, aspect="auto", cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(M.shape[1]), [f"{h:02d}:00" for h in M.columns], fontsize=8)
    ax.set_yticks(range(M.shape[0]), M.index, fontsize=8)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M.values[i, j]:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if M.values[i, j] > 60 else "black")
    ax.set_title(f"Share of decision points with each disagreement (%), {START} to {END}", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.025)
    fig.tight_layout()
    fig.savefig(out / "rq1_disagreement_by_hour.png", dpi=200)
    print(open(out / "rq1_summary.txt").read())


if __name__ == "__main__":
    main(*sys.argv[1:5])
