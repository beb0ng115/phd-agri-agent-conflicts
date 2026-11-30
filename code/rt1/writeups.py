"""One write-up per experiment, added as a sheet to the experiment workbooks (Vietnamese and English editions).

Each write-up is composed only from fields that already exist, so nothing is invented: the question / hypothesis
from the run log (English, first sentences), and the hand-written summary of the workbook (practice, farm version,
control, result, decision, note, kind of evidence). Iter 12 (documentation only) is listed as a record, not an
experiment. LLM calls are counted from the call logs.
"""
import re

from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

TXT = {
    "en": {"sheet": "Experiment write-ups", "kind_rec": "record only (no experiment)", "kind_llm": "new LLM runs", "kind_calc": "computation, no new LLM calls",
           "hdr": ["No.", "Experiment ID", "Date", "Group", "Type of run", "Write-up", "LLM calls", "USD"],
           "q": "Question", "p": "Practice tested", "f": "On the farm", "c": "Control", "r": "Result", "d": "Decision", "e": "Evidence"},
    "vi": {"sheet": "Mô tả từng thí nghiệm", "kind_rec": "chỉ ghi chép (không phải thí nghiệm)", "kind_llm": "có chạy LLM mới", "kind_calc": "tính toán, không gọi LLM mới",
           "hdr": ["STT", "Mã thí nghiệm", "Ngày", "Nhóm", "Loại", "Mô tả", "Số lần gọi LLM", "USD"],
           "q": "Câu hỏi (trích nhật ký, tiếng Anh)", "p": "Thực hành được thử", "f": "Cách làm ở nông trại", "c": "Đối chứng", "r": "Kết quả", "d": "Quyết định", "e": "Loại bằng chứng"},
}


def question(r, field):
    q = field(r, "Question", "Hypothes", "Why", "Idea from", "Requested", "Plan for", "Block plan", "User directi", "No hypothesis")
    q = re.sub(r"\s+", " ", q).strip()
    parts = re.split(r"(?<=[.?!])\s", q)
    out = ""
    for s in parts:
        if len(out) + len(s) > 360:
            break
        out += (" " if out else "") + s
    return out or q[:360]


def add(wb, E, curated, groups, calls_by_id, spend_of, field, lang):
    t = TXT[lang]
    ws = wb.create_sheet(t["sheet"], 1)
    ws.append(t["hdr"])
    n_exp = 0
    for r in E:
        cu = curated.get(r["id"])
        if cu is None:
            continue
        n_calls = int(calls_by_id.get(r["id"], 0))
        kind = t["kind_rec"] if r["id"] == "Iter 12" else (t["kind_llm"] if n_calls > 0 else t["kind_calc"])
        lines = [f"{t['q']}: {question(r, field)}", f"{t['p']}: {cu[1]}.", f"{t['f']}: {cu[2]}.", f"{t['c']}: {cu[3]}.", f"{t['r']}: {cu[4]}.",
                 f"{t['d']}: {cu[5]}" + (f" — {cu[6]}." if cu[6] else "."), f"{t['e']}: {cu[7]}."]
        if r["id"] != "Iter 12":
            n_exp += 1
        ws.append([n_exp if r["id"] != "Iter 12" else "—", r["id"], r["date"], groups.get(cu[0], cu[0]), kind, "\n".join(lines), n_calls, round(spend_of(r), 2)])
    widths = [6, 18, 11, 26, 20, 110, 10, 8]
    for j, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(j)].width = w
        h = ws.cell(row=1, column=j)
        h.font, h.fill, h.alignment = Font(name="Arial", size=10, bold=True, color="FFFFFF"), PatternFill("solid", fgColor="1F4E5F"), Alignment(wrap_text=True, vertical="center")
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.font, c.alignment = Font(name="Arial", size=10), Alignment(wrap_text=True, vertical="top")
        row[6].number_format = "#,##0"
        row[7].number_format = "0.00"
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = ws.dimensions
    return n_exp
