"""Block B6 control (no LLM): random derived features through the same CI gate as the agent-designed ones (Iter 16).

Each morning 8 random derived features are proposed (random products, ratios, differences and threshold
gates over the seven base features); the set is released only if a logistic model on base + derived features
beats the deployed set in leave-one-day-out validation on past days (Brier, margin 0.002) — exactly the gate
of feature_ci.py. Runtime: gradient boosting on base + released features. If this control does as well as
the agent's features, the Iter 16 lift came from the gate and extra capacity, not from the agent's design.
Usage: python random_features.py <timeseries_dir> <out_dir> <seed>
"""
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

import feature_ci as FC  # noqa: E402
import system as SY  # noqa: E402

FE = SY.FEATS


def propose(rng, H):
    feats = []
    for i in range(8):
        a, b = rng.choice(FE, 2, replace=False)
        kind = rng.integers(0, 5)
        if kind == 0:
            e = f"{a} * {b}"
        elif kind == 1:
            e = f"{a} / (abs({b}) + 1)"
        elif kind == 2:
            e = f"{a} - {b}"
        elif kind == 3:
            e = f"({a} > {float(H[a].quantile(rng.uniform(0.2, 0.8))):.3g}) * {b}"
        else:
            e = f"({a} > {float(H[a].quantile(rng.uniform(0.2, 0.8))):.3g}) and ({b} < {float(H[b].quantile(rng.uniform(0.2, 0.8))):.3g})"
        feats.append({"name": f"r{i}", "expr": e})
    return {"features": feats}


def main():
    ts, out, seed = ARGS[1], Path(ARGS[2]), int(ARGS[3])
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    C = SY.build(ts)
    rows, rel = [], 0
    for comp in SY.COMPS:
        D = C[C.comp == comp].sort_values("t")
        deployed = None
        for dy in sorted(D.day.unique())[3:]:
            H, T = D[D.day < dy], D[D.day == dy]
            if H.dry.nunique() < 2:
                continue
            b_dep, _ = FC.lodo_brier(deployed, H)
            try:
                cand = FC.build_features(propose(rng, H))
                b_new, _ = FC.lodo_brier(cand, H)
                if b_new < b_dep - FC.GATE_MARGIN:
                    deployed, rel = cand, rel + 1
            except ValueError:
                pass
            Xh, Xt = FC.compute(deployed, H), FC.compute(deployed, T)
            p = GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=0).fit(Xh, H.dry.values).predict_proba(Xt)[:, 1]
            rows += [{"pid": pid, "p": v} for pid, v in zip(T.pid, p)]
    pd.DataFrame(rows).to_csv(out / f"preds_random_seed{seed}.csv", index=False)
    print(f"seed {seed}: releases {rel}, rows {len(rows)}", flush=True)


if __name__ == "__main__":
    main()
