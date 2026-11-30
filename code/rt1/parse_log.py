"""Parse writing/reports/rt1-optimization-log.md into one record per experiment entry (used by build_experiment_workbook.py)."""
import re
from pathlib import Path

LOG = Path(__file__).resolve().parents[2] / "writing" / "reports" / "rt1-optimization-log.md"
FIELDS = ["Why", "Question", "Hypothesis", "Control", "Control written before the run", "Change", "Protocol", "Result", "Spend", "Decision", "Thinking", "Caveat", "Published numbers", "Our result",
          "What the paper says", "Consequence stated plainly"]


def entries():
    t = LOG.read_text()
    parts = re.split(r"\n(?=### )", t)
    out = []
    for p in parts:
        head = p.split("\n", 1)[0]
        m = re.match(r"### (Iter \d+b?|Pilot D\d+|VALIDATION ACROSS MODELS|VALIDATION|Extended test|External benchmark E\d+) — ([0-9-]+)[^—]*— (.*)", head)
        if not m:
            continue
        rec = {"id": m.group(1), "date": m.group(2), "title": m.group(3).strip(), "text": p}
        body = p.split("\n", 1)[1] if "\n" in p else ""
        # top-level bullets "- Name: text" (continuation lines and sub-bullets belong to the bullet above)
        cur = None
        for line in body.split("\n"):
            mm = re.match(r"- \*?\*?([A-Za-z][A-Za-z ,()\-–/]*?)\*?\*?(?: \([^)]*\))?[:.] ?(.*)", line)
            if mm and not line.startswith("  "):
                cur = mm.group(1).strip()
                rec[cur] = (rec.get(cur, "") + " " + mm.group(2)).strip()
            elif cur and line.strip():
                rec[cur] = rec[cur] + "\n" + line.strip()
        out.append(rec)
    return out


if __name__ == "__main__":
    for r in entries():
        keys = [k for k in r if k not in ("id", "date", "title", "text")]
        print(r["id"], "|", r["date"], "|", r["title"][:70], "|", ",".join(k[:12] for k in keys))
