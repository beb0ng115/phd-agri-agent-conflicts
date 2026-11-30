"""Pilot D40 (no LLM): the agronomic baseline - a FAO-56 style water balance of the pot, in the reference table.

Crop water use from the FAO-56 hourly Penman-Monteith equation (Allen et al. 1998, eq. 53), driven by the
compartment's own climate: inside air temperature and relative humidity, inside PAR (lamps included) converted
to short-wave radiation (PAR / 4.57 / 0.48 W/m2), net radiation 0.77 Rs, soil heat flux 0.1 Rn by day and 0.5 Rn
by night, fixed inside air speed 0.3 m/s, Kc = 1. ETc is turned into water per pot with the pot area channel.

The scale cannot be converted from mm without the scale itself: the AGC paper states that the number of pots on
the scale changed with the spacing. So the balance is calibrated online on the scale, as Kc is calibrated on a
lysimeter: each morning, the hourly weight change of past days is regressed on hourly ETc (g per pot) and counted
irrigation minutes; the fitted coefficients turn today's climate and shots into a predicted weight path, and the
predicted deficit is its 24-hour maximum minus its current value - the same definition as the label.
Deciders (all past-only):
  FAO-56 balance, scale-calibrated, short if predicted deficit >= 25 g (the label's own threshold)
  FAO-56 balance, scale-calibrated, threshold learned online (best balanced accuracy on past days)
  ETc since last shot (ET analogue of the radiation-sum rule of D36), threshold learned online
  ETc since last shot or long gap since the last shot, both learned online
Read-outs as in D36: Trigger development hours (247, explorer/data.json), with and without the four low-irrigation
days; against the hour-of-day null and the other deciders; plus how much of the hourly weight change the
balance explains (R2 on the scored days, out of sample).
Usage: python fao56_balance.py <timeseries_dir> <rt1_opt_dir>
"""
import json
import sys
import warnings
from pathlib import Path

ARGS = list(sys.argv)
sys.argv = sys.argv[:1]
sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import refs_lib as RL  # noqa: E402
import system as SY  # noqa: E402
from agc_cases import load  # noqa: E402

ts, root = ARGS[1], Path(ARGS[2])
out = root / "fao56_balance"
out.mkdir(exist_ok=True)
d = load(f"{ts}/trigger.csv", f"{ts}/weather.csv")
cl_cols = {"compartment/air_temperature": "T", "compartment/relative_humidity": "RH", "compartment/par": "par", "dwarf_tomato/pot_area": "pot_area"}
raw = pd.read_csv(f"{ts}/trigger.csv", usecols=["time"] + list(cl_cols)).rename(columns=cl_cols)
raw["time"] = pd.to_datetime(raw.time, utc=True).dt.tz_convert(d.index.tz)
d = d.join(raw.set_index("time"), how="left")
for c in ("T", "RH", "par"):
    d[c] = d[c].interpolate(limit=6)
d["pot_area"] = d.pot_area.ffill().bfill()

# ---- FAO-56 hourly Penman-Monteith, per 5-minute row
T, RH = d["T"].values, np.clip(d.RH.values, 0, 100)
es = 0.6108 * np.exp(17.27 * T / (T + 237.3))
ea = es * RH / 100
delta = 4098 * es / (T + 237.3) ** 2
gamma = 0.665e-3 * 101.3
Rs = np.clip(d.par.values, 0, None) / 4.57 / 0.48 * 0.0036          # MJ/m2/h
Rn = 0.77 * Rs
G = np.where(Rn > 0, 0.1 * Rn, 0.5 * Rn)
u2 = 0.3
Cd = np.where(Rn > 0, 0.24, 0.96)
et0 = (0.408 * delta * (Rn - G) + gamma * 37 / (T + 273) * u2 * (es - ea)) / (delta + gamma * (1 + Cd * u2))   # mm/h
d["etc_g"] = np.nan_to_num(np.clip(et0, 0, None)) * 5 / 60 * 1000 * d.pot_area.values                       # g per pot per 5 min
d["shots"] = d.dflow.fillna(0)

# ---- hourly table for the regression of weight change
hr = pd.DataFrame({"dm": d.mass_f.resample("1h").last().diff() if "mass_f" in d else d.mass.interpolate(limit=3).resample("1h").last().diff(),
                   "etc": d.etc_g.resample("1h").sum(), "shots": d.shots.resample("1h").sum()}).dropna()
hr["day"] = hr.index.date
start = d.index[d.shots > 0]
cum_et = d.etc_g.cumsum()

C = RL.build_past(ts)
Gt = C[C.comp == "trigger"].sort_values("t").reset_index(drop=True)
et_since = []
for t in Gt.t:
    prev = start[start < t]
    t0 = prev[-1] if len(prev) else d.index[0]
    et_since.append(float(cum_et.asof(t) - cum_et.asof(t0)))
Gt["et_since"] = et_since
Gt["def_hat"] = np.nan
coef = {}
QS = np.arange(0.05, 0.96, 0.05)
days = sorted(Gt.day.unique())
r2_rows = []
for dy in days[3:]:
    past = hr[hr.day < dy]
    if len(past) < 48:
        continue
    A = np.column_stack([past.etc.values, past.shots.values, np.ones(len(past))])
    a, b, c = np.linalg.lstsq(A, past.dm.values, rcond=None)[0]
    coef[dy] = (a, b, c)
    win = d.loc[pd.Timestamp(dy, tz=d.index.tz) - pd.Timedelta("1D"): pd.Timestamp(dy, tz=d.index.tz) + pd.Timedelta("1D")]
    B = (a * win.etc_g + b * win.shots).cumsum()
    dh = B.rolling("24h").max() - B
    m = (Gt.day == dy).values
    Gt.loc[m, "def_hat"] = [float(dh.asof(t)) for t in Gt.t[m]]
    today = hr[hr.day == dy]
    if len(today):
        r2_rows.append(pd.DataFrame({"day": dy, "dm": today.dm.values, "pred": a * today.etc.values + b * today.shots.values + c}))

dec = {k: np.full(len(Gt), np.nan) for k in ("FAO-56 balance, scale-calibrated, deficit >= 25 g", "FAO-56 balance, scale-calibrated, threshold learned",
                                             "ETc since last shot, threshold learned", "ETc since last shot or long gap")}
for dy in days[3:]:
    tr, te = Gt[(Gt.day < dy) & Gt.def_hat.notna()], Gt[Gt.day == dy]
    if tr.dry.nunique() < 2 or te.def_hat.isna().all():
        continue
    best = lambda col: max(((SY.bacc(tr.dry, (tr[col] >= v).astype(int)), v) for v in tr[col].quantile(QS).values))[1]  # noqa: E731
    dec["FAO-56 balance, scale-calibrated, deficit >= 25 g"][te.index] = (te.def_hat >= 25).astype(float)
    dec["FAO-56 balance, scale-calibrated, threshold learned"][te.index] = (te.def_hat >= best("def_hat")).astype(float)
    dec["ETc since last shot, threshold learned"][te.index] = (te.et_since >= best("et_since")).astype(float)
    dec["ETc since last shot or long gap"][te.index] = ((te.et_since >= best("et_since")) | (te.h >= best("h"))).astype(float)

H = json.load(open(Path(__file__).parent / "explorer" / "data.json"))["hours"]
Tb = pd.DataFrame([{"pid": h["pid"], "short": h["short"], **{k: v["water"] for k, v in h["deciders"].items()}} for h in H]).merge(
    Gt[["pid", "day", "et_since", "def_hat", "deficit"]].assign(**{k: v for k, v in dec.items()}), on="pid")
A_ = pd.read_csv(root / "label_audit" / "label_audit_hours.csv")[["pid", "shots_day"]]
Tb = Tb.merge(A_, on="pid")
missing = Tb[list(dec)].isna().any(axis=1)
print(f"development hours: {len(Tb)}; without a FAO-56 decision (first days): {int(missing.sum())} -> scored as the hour-of-day null would not be fair, so these hours are dropped for every decider")
Tb = Tb[~missing].reset_index(drop=True)
low = (Tb.shots_day <= 2).values
y = Tb.short.astype(float).values
rng = np.random.default_rng(0)
NAMES = {"null_hour": "null: hour of day", "rule_half": "rule: index < 0.5 (no labels)", **{k: "agronomic: " + k for k in dec}, "model": "learned model", "knn4": "k-NN vote (k=4)", "agent_sys": "SYS agent"}
rows = []
for k, nm in NAMES.items():
    v = Tb[k].astype(float).values
    e_ = (v != y).astype(float)
    r = {"decider": nm, "all hours": round(e_.mean(), 3), "accuracy": round(1 - e_.mean(), 3), "without low-irrigation days": round(e_[~low].mean(), 3),
         "missed dry": round(float(((y == 1) & (v == 0)).mean()), 3), "false water": round(float(((y == 0) & (v == 1)).mean()), 3)}
    for lab, m in (("vs null, all", np.ones(len(Tb), bool)), ("vs null, without", ~low)):
        diff = (e_ - (Tb.null_hour.astype(float).values != y).astype(float))[m]
        cl = Tb.day.astype(str).values[m]
        u = np.unique(cl)
        b = [np.concatenate([diff[cl == x] for x in rng.choice(u, len(u))]).mean() for _ in range(3000)]
        r[lab] = f"{diff.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]"
    rows.append(r)
R = pd.DataFrame(rows)
R.to_csv(out / "d40_fao56_dev.csv", index=False)
R2 = pd.concat(r2_rows)
r2 = 1 - ((R2.dm - R2.pred) ** 2).sum() / ((R2.dm - R2.dm.mean()) ** 2).sum()
cf = pd.DataFrame([{"day": k, "g on scale per g ETc per pot": v[0], "g on scale per counted minute": v[1], "drift g/h": v[2]} for k, v in coef.items()])
cf.to_csv(out / "d40_balance_coefficients.csv", index=False)
pd.set_option("display.width", 230)
print(f"scored hours: {len(Tb)} ({int((~low).sum())} without the four low-irrigation days); short {y.mean():.3f}")
print(f"balance out of sample: R2 of the hourly weight change {r2:.3f}; corr(predicted deficit, scale deficit) on scored hours {np.corrcoef(Tb.def_hat, Tb.deficit)[0, 1]:.3f}")
print("coefficients, median over days:", cf.drop(columns='day').median().round(3).to_dict())
print(f"ETc per pot, median per day: {d.etc_g.resample('1D').sum().median():.1f} g")
print(R.to_string(index=False))
