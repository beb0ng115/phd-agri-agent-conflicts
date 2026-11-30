"""Experiment C1-full: can an agent merge two sources of truth that code-side merging cannot?

Iter 32: adding the other team's past days to the learned model made it worse, raw or standardised.
Here an agent reads both teams' profiles and writes a TRANSLATION: for each of the seven features an
expression that turns the other team's value into its equivalent under this team's regime. Code applies it
to the other team's past cases (dated before the case), pools, and gates the release: the pooled model must
beat the own-only model on this team's last 5 past days (Brier, margin 0.002), otherwise no pooling.
The translation is rewritten once a week. Controls through the SAME gate, without an agent: identity
translation (raw pooling) and standardisation.
Dev days; gradient boosting on seven features; paired day-block bootstrap against own-only.
Usage: python translate_sot.py <timeseries_dir> <out_dir> [model,model...]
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
from sklearn.ensemble import GradientBoostingClassifier  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

import morning_plan as MP  # noqa: E402
import policy_ci as PC  # noqa: E402
import system as SY  # noqa: E402

FE = SY.FEATS
SYS_PROMPT = (
    "Two teams grow the same crop in two compartments of one greenhouse, each with its own irrigation routine and its own "
    "sensors. You are the integrator who makes the OTHER team's record usable for THIS team's advisory model. The model "
    "predicts 'short of water' from seven features. The same reading can mean different things under the two routines "
    "(for example one team irrigates at night, so its hours-since-last-shot are always short). Write a translation: for each "
    "feature, an expression over the OTHER team's features that gives the value this team would show in the equivalent "
    "situation. Use only the names hour, idx, h, rad, drain, irr, dprobe with numbers, + - * /, abs(), min(), max(). Use the "
    "profiles of both teams (quantiles for short vs adequate hours, hourly patterns) to choose scales and shifts. If a "
    "feature needs no change, return its own name. Code will test your translation on this team's recent days and discard "
    "it if it does not help.\n\nReply with ONE JSON object and nothing else:\n"
    "{\"translation\": {\"hour\": \"<expr>\", \"idx\": \"<expr>\", \"h\": \"<expr>\", \"rad\": \"<expr>\", \"drain\": \"<expr>\", "
    "\"irr\": \"<expr>\", \"dprobe\": \"<expr>\"}, \"reasoning\": \"<two sentences: what differs between the two routines>\"}")


def gbfit(X, y, Xt):
    return GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=0).fit(X, y).predict_proba(Xt)[:, 1]


def apply_map(codes, oth):
    B = oth[FE].astype(float).values
    out = np.zeros_like(B)
    for j, f in enumerate(FE):
        for i, row in enumerate(B):
            try:
                out[i, j] = float(eval(codes[f], {"__builtins__": {}}, {**PC.ALLOWED_FUNCS, **dict(zip(FE, row))}))  # noqa: S307
            except ZeroDivisionError:
                out[i, j] = 0.0
    return np.clip(np.nan_to_num(out, nan=0.0, posinf=1e6, neginf=-1e6), -1e6, 1e6)


def gate(own, Xo, yo):
    """Does pooling the translated other-team cases help on this team's last 5 past days?"""
    days = sorted(own.day.unique())
    if len(days) < 9:
        return False
    tr, va = own[own.day < days[-5]], own[own.day >= days[-5]]
    if tr.dry.nunique() < 2 or va.dry.nunique() < 2:
        return False
    b0 = np.mean((gbfit(tr[FE].values, tr.dry.values, va[FE].values) - va.dry.values) ** 2)
    b1 = np.mean((gbfit(np.vstack([tr[FE].values, Xo]), np.concatenate([tr.dry.values, yo]), va[FE].values) - va.dry.values) ** 2)
    return b1 < b0 - 0.002


def main():
    ts, out = ARGS[1], Path(ARGS[2])
    models = (ARGS[3] if len(ARGS) > 3 else "or:mistralai/mistral-small-3.2-24b-instruct@t0,or:qwen/qwen3-235b-a22b-2507@t0,or:google/gemini-2.5-flash@t0").split(",")
    out.mkdir(parents=True, exist_ok=True)
    C = SY.build(ts).sort_values("t").reset_index(drop=True)
    K = PC.Cache(out / "calls.jsonl")
    arms = ["own only", "identity, gated", "standardised, gated"] + [m.split("/")[-1].split("@")[0].split("-")[0] + " translation, gated" for m in models]
    P = {a: pd.Series(np.nan, index=C.index) for a in arms}
    stats = {a: [0, 0] for a in arms}          # released days, total days
    last = {}
    notes = []
    for comp in SY.COMPS:
        days = sorted(C[C.comp == comp].day.unique())
        for di, dy in enumerate(days[3:]):
            own, te = C[(C.comp == comp) & (C.day < dy)], C[(C.comp == comp) & (C.day == dy)]
            oth = C[(C.comp != comp) & (C.day < dy)]
            if own.dry.nunique() < 2:
                continue
            p0 = gbfit(own[FE].values, own.dry.values, te[FE].values)
            P["own only"].loc[te.index] = p0
            usable = len(oth) >= 30 and oth.dry.nunique() == 2
            cands = {}
            if usable:
                cands["identity, gated"] = oth[FE].astype(float).values
                mo, so = own[FE].mean(), own[FE].std().replace(0, 1)
                mt, st = oth[FE].mean(), oth[FE].std().replace(0, 1)
                cands["standardised, gated"] = (((oth[FE] - mt) / st) * so + mo).values     # other team mapped onto this team's scale
                for m in models:
                    arm = m.split("/")[-1].split("@")[0].split("-")[0] + " translation, gated"
                    if di % 7 == 0 or (arm, comp) not in last:
                        user = "\n\n".join(["Features:\n" + PC.FEATURE_DOC,
                                            "THIS team — " + PC.profile(own), "THIS team, each hour:\n" + MP.hour_table(own),
                                            "OTHER team — " + PC.profile(oth), "OTHER team, each hour:\n" + MP.hour_table(oth),
                                            "Write the translation from the OTHER team's features to THIS team's."])
                        r = K.get(f"{arm}|{comp}|{dy}", m, SYS_PROMPT, user)
                        o = PC.parse_json(r["raw"]) or {}
                        try:
                            tr_ = o["translation"]
                            last[(arm, comp)] = {f: PC.compile_condition(str(tr_[f])) for f in FE}
                            notes.append({"arm": arm, "comp": comp, "day": str(dy), "translation": json.dumps(tr_), "reasoning": str(o.get("reasoning", ""))[:400]})
                        except (KeyError, TypeError, ValueError) as e:
                            last.setdefault((arm, comp), None)
                            notes.append({"arm": arm, "comp": comp, "day": str(dy), "translation": f"BUILD FAILED: {e}", "reasoning": ""})
                    if last.get((arm, comp)):
                        cands[arm] = apply_map(last[(arm, comp)], oth)
            for arm in arms[1:]:
                stats[arm][1] += 1
                if arm in cands and gate(own, cands[arm], oth.dry.values):
                    P[arm].loc[te.index] = gbfit(np.vstack([own[FE].values, cands[arm]]), np.concatenate([own.dry.values, oth.dry.values]), te[FE].values)
                    stats[arm][0] += 1
                else:
                    P[arm].loc[te.index] = p0
    D = C[C.scored & (C.day_no % 2 == 0)].copy()
    for a in arms:
        D[a] = P[a].loc[D.index]
    D = D.dropna(subset=arms)
    rng = np.random.default_rng(0)
    cl = (D.comp + "|" + D.day.astype(str)).values
    u = np.unique(cl)
    e0 = ((D["own only"] >= 0.5).astype(int) != D.dry).values.astype(float)
    rows = []
    for a in arms:
        e = ((D[a] >= 0.5).astype(int) != D.dry).values.astype(float)
        bs = [np.concatenate([(e - e0)[cl == k] for k in rng.choice(u, len(u))]).mean() for _ in range(2000)]
        rows.append({"arm": a, "n": len(D), "days pooled": f"{stats[a][0]}/{stats[a][1]}" if a != "own only" else "-", "error": round(e.mean(), 3),
                     "AUROC": round(roc_auc_score(D.dry, D[a]), 3), "Brier": round(float(np.mean((D[a] - D.dry) ** 2)), 4),
                     "vs own only": f"{(e - e0).mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]",
                     "trigger": round(e[(D.comp == 'trigger').values].mean(), 3), "agrifusion": round(e[(D.comp == 'agrifusion').values].mean(), 3)})
    T = pd.DataFrame(rows)
    T.to_csv(out / "c1_translation_dev.csv", index=False)
    pd.DataFrame(notes).to_csv(out / "translations.csv", index=False)
    pd.set_option("display.width", 230)
    print(T.to_string(index=False))
    print("USD", round(PC.SPENT[0], 3))
    N = pd.DataFrame(notes)
    for arm, g in N.groupby("arm"):
        r = g.iloc[-1]
        print(f"\nlast translation — {arm} / {r.comp} / {r.day}:\n{r.translation[:420]}\n  {r.reasoning[:300]}")


if __name__ == "__main__":
    main()
