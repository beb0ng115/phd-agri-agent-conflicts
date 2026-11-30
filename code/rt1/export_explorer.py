"""Export one JSON file with everything the explorer page needs: for each Trigger development hour of the reference
table, the readings, the scale outcome, and what each of the seven deciders computed and decided - including the
exact prompts and replies of the two agents (seed 1). Writes explorer/data.json and explorer/data.js (the same
content as a script, so that index.html opens by double click without a web server).
Usage: python export_explorer.py <timeseries_dir> <rt1_opt_dir>
"""
import json
import re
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

import refs_lib as RL  # noqa: E402
import system as SY  # noqa: E402

ts, root = ARGS[1], Path(ARGS[2])
out = Path(__file__).parent / "explorer"
FE = SY.FEATS
C = RL.build_past(ts)
G = C[C.comp == "trigger"].sort_values("t").reset_index(drop=True)
X, yall = G[FE].values.astype(float), G.dry.values.astype(float)
RAW, PR = {}, {}
for d in ("past_refs", "cold_start"):
    for line in open(root / d / "calls.jsonl"):
        r = json.loads(line)
        RAW[r["key"]] = r
    for line in open(root / d / "calls.jsonl.prompts.jsonl"):
        r = json.loads(line)
        PR[r["key"]] = r


def parse(raw):
    m = re.search(r"\{.*\}", raw or "", re.S)
    try:
        o = json.loads(m.group(0))
    except Exception:  # noqa: BLE001
        return None
    x = str(o.get("decision", "")).lower()
    try:
        p = float(o.get("p_dry"))
    except Exception:  # noqa: BLE001
        p = None
    return {"water": x == "water_now" if x in ("water_now", "no_water_now") else None, "p_dry": p}


def agent(pid, cfg, full):
    calls, votes = [], []
    for part, who in (("primary", "Mistral Small 3.2"), ("revise", "Mistral Small 3.2 (sửa lại)"), ("ladder0", "mô hình thứ hai"), ("ladder1", "mô hình thứ ba")):
        k = f"{pid}|{cfg}|{part}"
        if k not in RAW:
            continue
        o = parse(RAW[k].get("raw"))
        c = {"part": part, "who": RAW[k].get("model", who).replace("or:", "").split("#")[0] if RAW[k].get("model") else who,
             "water": o["water"] if o else None, "p_dry": o["p_dry"] if o else None}
        if full:
            c["reply"] = RAW[k].get("raw")
        calls.append(c)
    v = {c["part"]: c["water"] for c in calls}
    if "revise" in v and v["revise"] is not None:
        v["primary"] = v["revise"]
    votes = [float(v[p]) for p in ("primary", "ladder0", "ladder1") if v.get(p) is not None]
    # no parsable vote at all: scored as "no water" in the log (majority of nothing is not above one half)
    r = {"water": bool(np.mean(votes) > 0.5) if votes else False, "no_valid_reply": not votes, "calls": calls}
    if full and f"{pid}|{cfg}|primary" in PR:
        r["system"], r["user"] = PR[f"{pid}|{cfg}|primary"]["system"], PR[f"{pid}|{cfg}|primary"]["user"]
    return r


hours = []
for dy in sorted(G.day.unique())[3:]:
    past, te = np.where(G.day.values < dy)[0], np.where(G.day.values == dy)[0]
    if len(np.unique(yall[past])) < 2 or G.day_no.iloc[te[0]] % 2 or not G.scored.iloc[te[0]]:
        continue
    tr = G.iloc[past]
    gb = GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=0).fit(X[past], yall[past])
    mu, sd = X[past].mean(axis=0), X[past].std(axis=0)
    sd[sd == 0] = 1
    byh = tr.groupby("hour").dry.agg(["mean", "size"])
    for i in te:
        c = G.iloc[i]
        if f"{c.pid}|SYS past refs|primary" not in RAW:
            continue
        o = np.argsort((((X[past] - mu) / sd - (X[i] - mu) / sd) ** 2).sum(axis=1))[:8]
        nb = [{"when": f"{tr.iloc[j].t:%d/%m %Hh}", "idx": round(float(tr.iloc[j].idx), 2), "h": round(float(tr.iloc[j].h), 1), "short": bool(yall[past][j])} for j in o]
        w = c.win[["p1", "p2", "p3", "irr_min_today"]].resample("30min").mean().dropna()
        wet, dry = c.refs
        share = float(byh["mean"].get(c.hour, tr.dry.mean()))
        p = float(gb.predict_proba(X[[i]])[0, 1])
        s4 = float(np.mean([n["short"] for n in nb[:4]]))
        hours.append({
            "pid": c.pid, "day": f"{c.t:%d/%m/%Y}", "hour": int(c.hour), "short": bool(c.dry), "deficit_g": round(float(c.deficit), 1), "tau_g": float(c.tau),
            "past_days": int(tr.day.nunique()), "past_hours": int(len(tr)),
            "features": {f: round(float(c[f]), 2) for f in FE},
            "window": {"t": [f"{t:%H:%M}" for t in w.index], "p1": w.p1.round(2).tolist(), "p2": w.p2.round(2).tolist(), "p3": w.p3.round(2).tolist(), "irr": w.irr_min_today.round(2).tolist(),
                       "wet": [float(wet[k]) for k in ("p1", "p2", "p3")], "dry": [float(dry[k]) for k in ("p1", "p2", "p3")]},
            "paths": {"probe_threshold": round(float(c.Pt), 2), "gap_threshold_h": round(float(c.Wh), 1), "probe_says_short": c.pv == "dry", "gap_says_short": c.wv == "dry"},
            "deciders": {
                "null_hour": {"water": share >= 0.5, "share_short_at_this_hour": round(share, 2), "n_past": int(byh["size"].get(c.hour, 0))},
                "rule_learned": {"water": bool(c.idx < c.Pt), "threshold": round(float(c.Pt), 2)},
                "rule_half": {"water": bool(c.idx < 0.5)},
                "agent_no_scale": {**agent(c.pid, "SYS past refs no site labels", True),
                                   "other_seeds": [agent(c.pid, f"SYS past refs no site labels seed{s}", False)["water"] for s in (2, 3)]},
                "knn4": {"water": s4 >= 0.5, "share_short": s4, "neighbours": nb},
                "model": {"water": p >= 0.5, "p_short": round(p, 3)},
                "agent_sys": {**agent(c.pid, "SYS past refs", True), "other_seeds": [agent(c.pid, f"SYS past refs seed{s}", False)["water"] for s in (2, 3)]},
            }})
# ---- calibration and ask layer, from the logged protocol (original probe index; Pilots D15, D21) ----
from sklearn.linear_model import LogisticRegression  # noqa: E402

COLS, CAM, Hs = ["a_p0", "a_pmean", "a_vote", "p_gb"], "CAL agent + model tool", np.round(np.arange(0, 0.5, 0.05), 2)
F = pd.read_csv(root / "calibration_iter6.csv")
F = F[F.comp == "trigger"].dropna(subset=COLS).sort_values("t").reset_index(drop=True)
F["day"] = F["day"].astype(str)


def _loss(pp, yy, h, d):
    return np.where(np.abs(pp - 0.5) < h, d, ((pp >= 0.5).astype(int) != yy).astype(float))


ASK = {}
for dy in sorted(F.day.unique()):
    tr, te = F[F.day < dy], F[F.day == dy]
    if tr.day.nunique() < 4 or tr.dry.nunique() < 2 or te.day_no.iloc[0] % 2:
        continue
    m = LogisticRegression(max_iter=1000).fit(tr[COLS].values, tr.dry.values)
    hist = tr.dropna(subset=[CAM])
    band = {str(d): float(min(Hs, key=lambda h: _loss(hist[CAM].values, hist.dry.values, h, d).mean())) if len(hist) else 0.0 for d in (0.2, 0.35)}
    for r, pc in zip(te.itertuples(), m.predict_proba(te[COLS].values)[:, 1]):
        ASK[r.pid] = {"inputs": {"a_p0": round(float(r.a_p0), 3), "a_pmean": round(float(r.a_pmean), 3), "a_vote": round(float(r.a_vote), 3), "p_gb": round(float(r.p_gb), 3)},
                      "coef": [round(float(x), 3) for x in m.coef_[0]], "intercept": round(float(m.intercept_[0]), 3), "p_cal": round(float(pc), 3), "band": band,
                      "history_days": int(tr.day.nunique()), "agent_water": bool(r.a_vote > 0.5), "model_water": bool(r.p_gb >= 0.5), "paths_conflict": bool(r.pvd != r.wvd)}
for h in hours:
    h["ask"] = ASK.get(h["pid"])

# ---- result tables of the pilots, copied from the CSV files written by the scripts ----
TABLES = [
    ("past_refs/d26_clean_baseline_dev.csv", "D26 · Bảng nền trên Trigger, 3 seed", "Agent SYS, mô hình học máy, luật đầu dò và mốc đoán theo giờ trên cùng 247 giờ. Cột error là tỉ lệ sai."),
    ("cold_start/d27_cold_start_dev.csv", "D27 · SYS cần gì từ cân", "Bỏ kết luận công cụ, bỏ bộ nhớ, hoặc bỏ cả hai. Ba cột cuối là tỉ lệ sai ở đầu, giữa và cuối mùa."),
    ("knn_control/d28_knn_control_dev.csv", "D28 · Agent so với bỏ phiếu láng giềng", "Bỏ phiếu trên đúng các ca cũ mà agent được xem, không dùng LLM."),
    ("cold_start/d32_label_free_dev.csv", "D32 · Agent không nhãn so với luật không nhãn", "Ba seed của agent không dùng cân, và các luật bằng code không dùng nhãn."),
    ("label_budget/d29_label_budget_dev.csv", "D29 · Cần bao nhiêu lần cân mỗi ngày", "Lịch sử nhãn bị làm thưa còn m giờ cân mỗi ngày (30 lần rút ngẫu nhiên)."),
    ("prior_plus_labels/d30_prior_plus_labels_dev.csv", "D30 · Ghép agent không nhãn với nhãn thưa", "Quyết định của agent tính như w phiếu thêm trong bỏ phiếu 4 láng giềng; placebo luôn nói thiếu nước."),
    ("which_hours_to_weigh/d33_which_hours_dev.csv", "D33 · Nên cân vào giờ nào", "Ngẫu nhiên, giờ cố định, hoặc chọn giờ hệ đang phân vân."),
    ("threshold_shift/d31_threshold_shift_dev.csv", "D31 · Đổi ngưỡng quyết định", "Hạ ngưỡng thì bỏ sót ít hơn nhưng tưới thừa nhiều hơn; tổng lỗi gần như không đổi."),
    ("stage_attribution/d12_errors_by_evidence_state.csv", "D12 · Lỗi theo trạng thái bằng chứng", "Giờ được chia theo hai đường bằng chứng: cả hai đúng, mâu thuẫn, cả hai sai (bản chạy gốc)."),
    ("ask_on_split/d4_ask_on_split_dev.csv", "D4 · Tín hiệu nào để hỏi người", "Mọi cách đều hỏi cùng số giờ (16.4%); khác nhau ở chỗ chọn giờ nào để hỏi."),
    ("ask_on_conflict/d20_ask_on_conflict_dev.csv", "D20 · Hỏi khi code thấy mâu thuẫn", "share faulted là tỉ lệ giờ bị làm lệch đầu dò; d là giá của một câu hỏi."),
    ("calibrated_under_fault/d21_calibrated_under_fault_dev.csv", "D21 · Dải hỏi hiệu chỉnh so với quy tắc code, khi đầu dò bị làm lệch", "Có và không có trần 2 câu hỏi mỗi ngày."),
    ("created_conflicts/d19_created_conflicts_dev.csv", "D19 · Mâu thuẫn nhân tạo", "Làm lệch đầu dò trên 217 giờ mà hai đường đang đồng thuận; nhãn cân giữ nguyên."),
    ("sensor_acceptance/d24_sensor_acceptance.csv", "D24 · Nhận cảm biến trên 5 ngày đầu", "Khoảng khô–ướt và tương quan với trọng lượng chậu của từng đầu dò, so với giá trị về sau."),
    ("sensor_acceptance/d25_sensor_acceptance_all.csv", "D25 · Phép kiểm không cần cân trên 5 khoang", "9 trên 15 đầu dò qua phép kiểm khoảng khô–ướt."),
    ("validation/validation_results.csv", "Kiểm định đăng ký trước (ngày lẻ, gộp hai khoang)", "H1–H7, chạy một lần. Lưu ý: gộp cả Agrifusion, khoang có đầu dò không hợp lệ."),
]
tables = []
for rel, title, note in TABLES:
    f = root / rel
    if not f.exists():
        continue
    T = pd.read_csv(f)
    if len(T) <= 2 and T.shape[1] > 8:
        T = T.T.reset_index()
        T.columns = ["chỉ tiêu"] + [f"giá trị {i + 1}" if T.shape[1] > 2 else "giá trị" for i in range(T.shape[1] - 1)]
    T = T.astype(object).where(T.notna(), "")
    tables.append({"title": title, "note": note, "source": "data/agc2024/rt1_opt/" + rel, "columns": [str(c) for c in T.columns],
                   "rows": [[(round(v, 4) if isinstance(v, float) else v) for v in row] for row in T.values.tolist()]})

data = {"tables": tables, "about": "RT1, AGC 2024, compartment Trigger, development hours, past-only probe index. Exploratory. Built by code/rt1/export_explorer.py.",
        "label": "short = pot weight is at least tau_g below its 24-hour maximum", "feature_names": {
            "hour": "Giờ", "idx": "Chỉ số đầu dò (0 = khô, 1 = ướt)", "h": "Số giờ từ lần tưới cuối", "rad": "Bức xạ từ sáng (MJ/m²)",
            "drain": "Nước thoát hôm nay (l/m²)", "irr": "Phút tưới hôm nay", "dprobe": "Thay đổi đầu dò trong 3 giờ"}, "hours": hours}
txt = json.dumps(data, ensure_ascii=False, indent=1)
(out / "data.json").write_text(txt)
(out / "data.js").write_text("window.RT1_DATA = " + json.dumps(data, ensure_ascii=False) + ";\n")
acc = {k: round(float(np.mean([h["deciders"][k]["water"] == h["short"] for h in hours])), 3) for k in hours[0]["deciders"]}
print("ask layer on", sum(h["ask"] is not None for h in hours), "hours; tables", len(tables))
print(len(hours), "hours;", round(len(txt) / 1e6, 2), "MB;", acc)
