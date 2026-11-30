"""Build the RT1 pilot insight page (HTML with inline SVG charts) from the pilot numbers.

Usage: python build_insight_page.py <out.html>
Numbers are copied from writing/reports/rt1-pilot-2026-11-25.md and data/round1/rq1/.
"""
import sys

# ------------------------------------------------------------------ numbers
HOURS = list(range(7, 18))
HEAT = {  # % of decision points, TTU 7-24 Nov 2026 (rq1_by_hour.csv)
    "EC: hai loại cảm biến đi ngược chiều": [0, 39, 28, 33, 0, 0, 6, 33, 39, 39, 56],
    "Nhiệt độ giá thể lệch > 2 °C": [0, 0, 6, 22, 33, 22, 17, 11, 6, 0, 11],
    "Trong nhà lệch quan hệ thường với ngoài trời": [0, 0, 17, 17, 0, 0, 11, 11, 28, 33, 6],
    "Dự báo nhiệt (trước 1 ngày) sai": [6, 6, 6, 33, 39, 56, 67, 50, 44, 50, 39],
    "Dự báo mưa (trước 1 ngày) sai": [0, 0, 0, 6, 17, 39, 56, 56, 50, 50, 44],
}
ACC = [  # AGC, clean, n = 24: (label, accuracy, lo, hi, kind)
    ("Luôn tưới", 0.50, None, None, "base"),
    ("Luật: chỉ đầu dò", 0.38, 0.19, 0.58, "rule"),
    ("Luật: cân bằng nước", 0.75, 0.55, 0.89, "rule"),
    ("Luật: đầu dò + cân bằng nước", 0.75, 0.50, 0.91, "rule"),
    ("Haiku (toàn bộ dữ liệu)", 0.62, 0.40, 0.83, "llm"),
    ("Sonnet (toàn bộ dữ liệu)", 0.58, 0.35, 0.83, "llm"),
    ("Opus (toàn bộ dữ liệu)", 0.58, 0.32, 0.83, "llm"),
    ("Haiku ×3 (cùng mô hình, cùng dữ liệu)", 0.62, 0.38, 0.86, "llm"),
    ("Haiku + Sonnet + Opus (cùng dữ liệu)", 0.58, 0.31, 0.81, "llm"),
    ("Haiku ×3 (chia dữ liệu)", 0.62, 0.38, 0.82, "llm"),
    ("3 mô hình (chia dữ liệu)", 0.58, 0.33, 0.83, "llm"),
]
ALLWRONG = {  # share of cases where all 3 members are wrong
    "Không lỗi": (0.33, 0.33, 0.29, 0.25),
    "1 đầu dò lệch": (0.46, 0.42, 0.29, 0.29),
    "Cả 3 lệch": (0.42, 0.42, 0.33, 0.29),
    "Lỗi nhiệt chung": (0.33, 0.38, 0.29, 0.21),
}
CTX = [("Ngữ cảnh đúng", 0.62, 0.75, 0.12), ("Không ngữ cảnh", 0.75, 0.33, 0.42),
       ("Ngữ cảnh sai", 0.46, 1.00, 0.04)]  # (label, accuracy, missed dry, water rate)
AUROC = [("Agent kém tự tin", 0.64), ("Đầu dò vs cân bằng nước bất đồng", 0.63),
         ("Bất đồng giữa 3 agent chia dữ liệu", 0.53), ("Bất đồng giữa 3 mô hình", 0.38),
         ("Độ lệch giữa 3 đầu dò", 0.31)]
FLAGS = [("Haiku", 0.71), ("Opus", 0.12), ("Sonnet", 0.00)]
TTU = [("Chỉ RS485", 1.00, 0.62), ("RS485 + N,P,K,mặn", 0.91, 0.59), ("Chỉ Mi Flora", 1.00, 0.74),
       ("Tất cả", 0.82, 0.56)]


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def t(x, y, s, cls="lab", anchor="start", extra=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" text-anchor="{anchor}" {extra}>{esc(s)}</text>'


# ------------------------------------------------------------------ charts
def svg_layers():
    W, H = 760, 230
    boxes = [("Dữ liệu ↔ dữ liệu", "cảm biến, kênh suy ra, thời tiết, dự báo", "RT1 · RQ1"),
             ("Agent ↔ dữ liệu", "agent đọc sai, tin nhầm kênh", "RT1 · RQ1–2"),
             ("Agent ↔ agent", "các agent khuyên khác nhau", "RT1 · RQ2–3"),
             ("Agent ↔ người", "người sửa, từ chối, bỏ qua", "RT2")]
    bw, gap = 170, 26
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Bốn tầng xung đột">']
    for i, (a, b, c) in enumerate(boxes):
        x = 8 + i * (bw + gap)
        fill = "var(--leaf-soft)" if i < 3 else "var(--amber-soft)"
        out.append(f'<rect x="{x}" y="40" width="{bw}" height="120" rx="10" fill="{fill}" stroke="var(--line)"/>')
        out.append(t(x + 12, 72, a, "h"))
        words, line, yy = b.split(), "", 98
        for w in words:
            if len(line + " " + w) > 24:
                out.append(t(x + 12, yy, line.strip(), "small")); yy += 17; line = ""
            line += " " + w
        out.append(t(x + 12, yy, line.strip(), "small"))
        out.append(f'<rect x="{x + 12}" y="128" width="{len(c) * 7.4 + 14}" height="20" rx="10" fill="var(--bg)" stroke="var(--line)"/>')
        out.append(t(x + 19, 142, c, "mono"))
        if i < 3:
            ax = x + bw + 3
            out.append(f'<path d="M{ax} 100 L{ax + gap - 8} 100" stroke="var(--muted)" stroke-width="2" fill="none" marker-end="url(#arr)"/>')
    out.append('<defs><marker id="arr" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto">'
               '<path d="M0,0 L8,4 L0,8 z" fill="var(--muted)"/></marker></defs>')
    out.append(t(8, 24, "Lỗi ở tầng dưới đi lên tầng trên: dữ liệu sai → agent sai cùng nhau → người phải quyết", "small"))
    out.append(t(8, 196, "Ý chính: bất đồng chỉ có giá trị khi hai bên có bằng chứng độc lập.", "h"))
    out.append("</svg>")
    return "".join(out)


def svg_heatmap():
    rows = list(HEAT.items())
    lw, cw, ch, top = 290, 40, 30, 34
    W, H = lw + cw * len(HOURS) + 10, top + ch * len(rows) + 40
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Bất đồng theo giờ">']
    for j, h in enumerate(HOURS):
        o.append(t(lw + j * cw + cw / 2, top - 10, f"{h:02d}h", "mono", "middle"))
    for i, (name, vals) in enumerate(rows):
        y = top + i * ch
        o.append(t(lw - 10, y + ch / 2 + 4, name, "small", "end"))
        for j, v in enumerate(vals):
            op = 0.06 + 0.94 * v / 70
            o.append(f'<rect x="{lw + j * cw + 1}" y="{y + 1}" width="{cw - 2}" height="{ch - 2}" rx="4" '
                     f'fill="var(--leaf)" fill-opacity="{min(op, 1):.2f}"/>')
            o.append(t(lw + j * cw + cw / 2, y + ch / 2 + 4, f"{v}", "mono" + (" inv" if v >= 45 else ""), "middle"))
    o.append(t(lw, H - 10, "% số lần tưới (7–24/11/2026, 18 ngày) có bất đồng loại đó; ngưỡng tạm thời", "small"))
    o.append("</svg>")
    return "".join(o)


def svg_ec_temp():
    W, H, x0, x1, y0, y1 = 520, 260, 60, 490, 30, 200
    # x: substrate temperature 26-40 C; y: EC change vs 30 C, %, -40..+40
    X = lambda c: x0 + (c - 26) / 14 * (x1 - x0)  # noqa: E731
    Y = lambda p: y1 - (p + 40) / 80 * (y1 - y0)  # noqa: E731
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="EC theo nhiệt độ">']
    for p in (-40, -20, 0, 20, 40):
        o.append(f'<line x1="{x0}" x2="{x1}" y1="{Y(p)}" y2="{Y(p)}" stroke="var(--line)" stroke-width="{1.5 if p == 0 else 1}"/>')
        o.append(t(x0 - 8, Y(p) + 4, f"{p:+d}%", "mono", "end"))
    for c in (26, 30, 34, 38):
        o.append(t(X(c), y1 + 18, f"{c} °C", "mono", "middle"))
    o.append(f'<line x1="{X(26)}" y1="{Y(-3.5 * 4)}" x2="{X(40)}" y2="{Y(3.5 * 10)}" stroke="var(--leaf)" stroke-width="3"/>')
    o.append(f'<line x1="{X(26)}" y1="{Y(3.5 * 4)}" x2="{X(40)}" y2="{Y(-3.5 * 10)}" stroke="var(--amber)" stroke-width="3"/>')
    o.append(t(X(40) - 4, Y(35) - 8, "RS485: +3 đến +4 %/°C", "h", "end", 'fill="var(--leaf)"'))
    o.append(t(X(40) - 4, Y(-35) + 18, "Mi Flora: −3 đến −4 %/°C", "h", "end", 'fill="var(--amber)"'))
    o.append(t(x0, H - 12, "Minh hoạ theo hệ số đo được (đã trừ ảnh hưởng của độ ẩm). Trục dọc: EC so với lúc 30 °C.", "small"))
    o.append("</svg>")
    return "".join(o)


def svg_derived():
    W, H = 520, 210
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Kênh suy ra từ EC">']
    o.append('<rect x="20" y="80" width="110" height="50" rx="10" fill="var(--leaf-soft)" stroke="var(--line)"/>')
    o.append(t(75, 110, "EC (đo thật)", "h", "middle"))
    items = [("N = 0,066 × EC", "r = 0,998"), ("P = 0,090 × EC", "r = 0,999"),
             ("K = 0,234 × EC", "r = 1,000"), ("Độ mặn = 0,5 × EC", "r = 1,000")]
    for i, (a, b) in enumerate(items):
        y = 22 + i * 44
        o.append(f'<path d="M132 105 C 200 105, 200 {y + 18}, 262 {y + 18}" stroke="var(--muted)" fill="none" stroke-width="1.5"/>')
        o.append(f'<rect x="264" y="{y}" width="236" height="36" rx="8" fill="var(--surface)" stroke="var(--line)" stroke-dasharray="4 3"/>')
        o.append(t(276, y + 23, a, "lab"))
        o.append(t(490, y + 23, b, "mono", "end"))
    o.append("</svg>")
    return "".join(o)


def svg_acc():
    lw, W, rh, top = 270, 760, 26, 26
    H = top + rh * len(ACC) + 40
    X = lambda v: lw + v * (W - lw - 50)  # noqa: E731
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Độ đúng theo cấu hình">']
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        o.append(f'<line x1="{X(v)}" x2="{X(v)}" y1="{top - 6}" y2="{top + rh * len(ACC)}" stroke="var(--line)"/>')
        o.append(t(X(v), top - 10, f"{v:.2f}", "mono", "middle"))
    for i, (lab, a, lo, hi, kind) in enumerate(ACC):
        y = top + i * rh
        col = {"base": "var(--muted)", "rule": "var(--leaf)", "llm": "var(--sky)"}[kind]
        o.append(t(lw - 10, y + rh / 2 + 4, lab, "small", "end"))
        o.append(f'<rect x="{X(0)}" y="{y + 5}" width="{X(a) - X(0)}" height="{rh - 10}" rx="3" fill="{col}" fill-opacity="0.85"/>')
        if lo is not None:
            o.append(f'<line x1="{X(lo)}" x2="{X(hi)}" y1="{y + rh / 2}" y2="{y + rh / 2}" stroke="var(--fg)" stroke-width="1.2"/>')
        o.append(t(X(a) + 6 if lo is None else X(hi) + 6, y + rh / 2 + 4, f"{a:.2f}", "mono"))
    o.append(t(lw, H - 12, "AGC 2024, khoang Trigger, 24 điểm, không lỗi. Vạch đen: khoảng tin cậy 95% (bootstrap theo ngày).", "small"))
    o.append("</svg>")
    return "".join(o)


def svg_ctx():
    W, H, x0, base = 520, 250, 50, 190
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Ảnh hưởng của ngữ cảnh">']
    for v in (0, 0.5, 1.0):
        y = base - v * 150
        o.append(f'<line x1="{x0}" x2="{W - 10}" y1="{y}" y2="{y}" stroke="var(--line)"/>')
        o.append(t(x0 - 8, y + 4, f"{int(v * 100)}%", "mono", "end"))
    for i, (lab, acc, miss, wr) in enumerate(CTX):
        gx = x0 + 20 + i * 155
        for k, (v, col) in enumerate([(acc, "var(--sky)"), (miss, "var(--amber)")]):
            x = gx + k * 50
            o.append(f'<rect x="{x}" y="{base - v * 150}" width="42" height="{v * 150}" rx="3" fill="{col}"/>')
            o.append(t(x + 21, base - v * 150 - 6, f"{v:.2f}", "mono", "middle"))
        o.append(t(gx + 46, base + 20, lab, "small", "middle"))
    o.append(f'<rect x="{x0 + 20}" y="{H - 20}" width="12" height="12" fill="var(--sky)"/>')
    o.append(t(x0 + 38, H - 10, "độ đúng", "small"))
    o.append(f'<rect x="{x0 + 110}" y="{H - 20}" width="12" height="12" fill="var(--amber)"/>')
    o.append(t(x0 + 128, H - 10, "bỏ sót lúc thật sự khô (lỗi nguy hiểm)", "small"))
    o.append("</svg>")
    return "".join(o)


def svg_allwrong():
    W, H, x0, base = 760, 260, 50, 200
    keys = ["Cùng mô hình, cùng dữ liệu", "Khác mô hình, cùng dữ liệu", "Cùng mô hình, chia dữ liệu",
            "Khác mô hình, chia dữ liệu"]
    cols = ["var(--muted)", "var(--sky)", "var(--leaf)", "var(--leaf-deep)"]
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Tỉ lệ cả ba cùng sai">']
    for v in (0, 0.25, 0.5):
        y = base - v * 300
        o.append(f'<line x1="{x0}" x2="{W - 10}" y1="{y}" y2="{y}" stroke="var(--line)"/>')
        o.append(t(x0 - 8, y + 4, f"{int(v * 100)}%", "mono", "end"))
    for i, (fault, vals) in enumerate(ALLWRONG.items()):
        gx = x0 + 18 + i * 172
        for k, v in enumerate(vals):
            x = gx + k * 36
            o.append(f'<rect x="{x}" y="{base - v * 300}" width="30" height="{v * 300}" rx="3" fill="{cols[k]}"/>')
            o.append(t(x + 15, base - v * 300 - 5, f"{v:.2f}".lstrip("0"), "mono", "middle"))
        o.append(t(gx + 70, base + 18, fault, "small", "middle"))
    for k, kname in enumerate(keys):
        x = x0 + (k % 2) * 330
        y = H - 22 + (k // 2) * 0
        if k >= 2:
            x += 0
        lx = x0 + k * 175
        o.append(f'<rect x="{lx}" y="{H - 22}" width="12" height="12" fill="{cols[k]}"/>')
        o.append(t(lx + 17, H - 12, kname, "small"))
    o.append("</svg>")
    return "".join(o)


def svg_auroc():
    lw, W, rh, top = 300, 760, 30, 26
    H = top + rh * len(AUROC) + 36
    X = lambda v: lw + (v - 0.2) / 0.6 * (W - lw - 40)  # noqa: E731
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Tín hiệu báo trước lời khuyên sai">']
    for v in (0.2, 0.35, 0.5, 0.65, 0.8):
        o.append(f'<line x1="{X(v)}" x2="{X(v)}" y1="{top - 6}" y2="{top + rh * len(AUROC)}" '
                 f'stroke="{"var(--fg)" if v == 0.5 else "var(--line)"}" stroke-dasharray="{"4 3" if v == 0.5 else "0"}"/>')
        o.append(t(X(v), top - 10, f"{v:.2f}", "mono", "middle"))
    for i, (lab, v) in enumerate(AUROC):
        y = top + i * rh
        col = "var(--leaf)" if v > 0.55 else ("var(--amber)" if v < 0.45 else "var(--muted)")
        o.append(t(lw - 10, y + rh / 2 + 4, lab, "small", "end"))
        o.append(f'<rect x="{min(X(0.5), X(v))}" y="{y + 6}" width="{abs(X(v) - X(0.5))}" height="{rh - 12}" rx="3" fill="{col}"/>')
        o.append(t(X(v) + (6 if v >= 0.5 else -6), y + rh / 2 + 4, f"{v:.2f}", "mono", "start" if v >= 0.5 else "end"))
    o.append(t(lw, H - 10, "AUROC: 0,5 = đoán bừa; lớn hơn = tín hiệu cao đi cùng lời khuyên sai. 96 ca, ensemble 3 mô hình.", "small"))
    o.append("</svg>")
    return "".join(o)


def svg_ttu():
    W, H, x0, base = 760, 240, 50, 180
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Tân Tạo: lời khuyên theo dữ liệu được xem">']
    for v in (0, 0.5, 1.0):
        y = base - v * 140
        o.append(f'<line x1="{x0}" x2="{W - 10}" y1="{y}" y2="{y}" stroke="var(--line)"/>')
        o.append(t(x0 - 8, y + 4, f"{int(v * 100)}%", "mono", "end"))
    for i, (lab, wr, pd) in enumerate(TTU):
        gx = x0 + 30 + i * 175
        for k, (v, col) in enumerate([(wr, "var(--sky)"), (pd, "var(--amber)")]):
            x = gx + k * 52
            o.append(f'<rect x="{x}" y="{base - v * 140}" width="44" height="{v * 140}" rx="3" fill="{col}"/>')
            o.append(t(x + 22, base - v * 140 - 6, f"{v:.2f}", "mono", "middle"))
        o.append(t(gx + 48, base + 20, lab, "small", "middle"))
    o.append(f'<rect x="{x0 + 30}" y="{H - 22}" width="12" height="12" fill="var(--sky)"/>')
    o.append(t(x0 + 48, H - 12, "tỉ lệ khuyên 'cứ tưới'", "small"))
    o.append(f'<rect x="{x0 + 220}" y="{H - 22}" width="12" height="12" fill="var(--amber)"/>')
    o.append(t(x0 + 238, H - 12, "xác suất 'khô' trung bình (p_dry)", "small"))
    o.append("</svg>")
    return "".join(o)


def svg_flags():
    W, H, lw = 520, 130, 90
    X = lambda v: lw + v * (W - lw - 50)  # noqa: E731
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Agent nghi cảm biến khi không có lỗi">']
    for i, (lab, v) in enumerate(FLAGS):
        y = 14 + i * 32
        o.append(t(lw - 10, y + 17, lab, "small", "end"))
        o.append(f'<rect x="{lw}" y="{y + 4}" width="{X(1) - lw}" height="20" rx="3" fill="var(--surface)" stroke="var(--line)"/>')
        o.append(f'<rect x="{lw}" y="{y + 4}" width="{max(X(v) - lw, 0.1)}" height="20" rx="3" fill="var(--amber)"/>')
        o.append(t(X(v) + 6 if v < 0.9 else X(v) - 6, y + 18, f"{int(v * 100)}%", "mono", "start" if v < 0.9 else "end"))
    o.append(t(lw, H - 8, "Tỉ lệ ca KHÔNG cấy lỗi mà agent vẫn nghi đầu dò 1", "small"))
    o.append("</svg>")
    return "".join(o)


def svg_pipeline():
    W, H = 760, 300
    steps = [("1. Dữ liệu thô", ["cảm biến mỗi 5 phút", "log tưới, thoát nước", "thời tiết"], "var(--surface)"),
             ("2. Cửa sổ 3 giờ", ["trước mỗi giờ tưới", "07:00–17:00", "trung bình 30 phút"], "var(--surface)"),
             ("3. Cấy lỗi", ["không lỗi / 1 đầu dò", "cả 3 đầu dò / nhiệt", "(chỉ trên AGC)"], "var(--amber-soft)"),
             ("4. Chọn góc nhìn", ["tất cả", "chỉ đầu dò", "chỉ cân bằng nước"], "var(--surface)"),
             ("5. Prompt", ["vai trò + ngữ cảnh", "bảng số liệu", "câu hỏi, không ví dụ"], "var(--leaf-soft)")]
    steps2 = [("6. Gọi LLM", ["1 lượt, không công cụ", "Claude / DeepSeek", "lặp lại 1–3 lần"], "var(--leaf-soft)"),
              ("7. Câu trả lời JSON", ["quyết định", "p_dry", "cảm biến bị nghi, bằng chứng"], "var(--surface)"),
              ("8. Gộp ý kiến", ["bỏ phiếu đa số", "của 3 agent", "(nếu là nhóm)"], "var(--surface)"),
              ("9. So với đáp án", ["cân: hụt ≥ 25 g", "→ 'thiếu nước'", "(agent không thấy cân)"], "var(--amber-soft)"),
              ("10. Chỉ số", ["độ đúng, bỏ sót khô", "cả 3 cùng sai", "tín hiệu báo lỗi"], "var(--surface)")]
    bw, gap = 136, 20
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Quy trình từ dữ liệu tới chỉ số">',
         '<defs><marker id="arr2" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto">'
         '<path d="M0,0 L8,4 L0,8 z" fill="var(--muted)"/></marker></defs>']
    for row, items in enumerate([steps, steps2]):
        y = 14 + row * 148
        for i, (title, lines, fill) in enumerate(items):
            x = 6 + i * (bw + gap)
            o.append(f'<rect x="{x}" y="{y}" width="{bw}" height="112" rx="10" fill="{fill}" stroke="var(--line)"/>')
            o.append(t(x + 10, y + 26, title, "h"))
            for k, ln in enumerate(lines):
                o.append(t(x + 10, y + 52 + k * 19, ln, "small"))
            if i < len(items) - 1:
                o.append(f'<path d="M{x + bw + 2} {y + 56} L{x + bw + gap - 4} {y + 56}" stroke="var(--muted)" stroke-width="2" marker-end="url(#arr2)"/>')
    o.append(f'<path d="M{6 + 4 * (bw + gap) + bw / 2} 126 C {6 + 4 * (bw + gap) + bw / 2} 140, {6 + bw / 2} 132, {6 + bw / 2} 158" '
             'stroke="var(--muted)" stroke-width="2" fill="none" marker-end="url(#arr2)"/>')
    o.append("</svg>")
    return "".join(o)


PROMPT_SYSTEM = (
    'You assess the water status of greenhouse pots from sensor data. Use only the data given. '
    'Reply with one JSON object and nothing else: {"decision": "water_now" or "no_water_now", '
    '"p_dry": probability (0-1) that the pot is short of water, "suspect_sensors": list of channel '
    'names you distrust (may be empty), "evidence": up to 3 short phrases naming the data you relied on}')
PROMPT_USER = """Context: Research greenhouse compartment in the Netherlands, autumn. Dwarf tomato in pots of soilless substrate, actively growing. Irrigation is given in short drip shots during the day; 'irrigation_min_today' is cumulative drip time since midnight, 'drain_l_per_m2_today' cumulative drainage. Substrate probes report relative permittivity (%): higher means wetter. Probes are in different pots and can be biased, drift, or react to temperature.

Definition used here: the pot is SHORT OF WATER when it has lost clearly more water than usual since it was last fully wetted (roughly the driest third of situations in this greenhouse); otherwise it is ADEQUATELY SUPPLIED.

Reference values from other days (median): probe1 ~10.65 soon after a midday watering, ~9.87 just before the first shot of the morning; probe2 ~13.25 ..., ~12.14 ...; probe3 ~13.68 ..., ~12.9 ...

Time: 2024-09-30 15:00 local.

Substrate probes, last 3 hours (30-min means):
time   probe1  probe2  probe3  temp1  temp2  temp3
12:00  8.88    10.47   11.5    19.61  19.68  19.55
13:00  9.47    11.46   12.3    20.01  20.04  19.94
14:30  9.64    11.86   12.55   20.56  20.62  20.52   (6 dòng, rút gọn ở đây)

Irrigation and climate, last 3 hours (30-min means):
time   irrigation_min_today  drain_l_per_m2_today  air_temp_C  outside_radiation_W_m2
...    3.33 → 7.0            0.0 → 0.04            ...         ...

Hours since last irrigation shot: ...  Outside radiation so far today: ... MJ/m2.

Is the pot short of water (water_now) or adequately supplied (no_water_now)? JSON only."""
OUT_HAIKU = ('{"decision": "no_water_now", "p_dry": 0.3, "suspect_sensors": ["probe1"],\n'
             ' "evidence": ["drain_l_per_m2_today 0.04 at 14:30 after 0.0 earlier",\n'
             '              "probe1 9.64 below post-watering ref 10.65 and dry ref 9.87",\n'
             '              "probe2 11.86 and probe3 12.55 rising since 12:00 with irrigation"]}')
OUT_DS = ('{"decision": "water_now", "p_dry": 0.82, "suspect_sensors": [],\n'
          ' "evidence": ["all probes below pre-morning medians",\n'
          '              "drain near zero (0.04 L/m2)",\n'
          '              "7 min irrigation yet probe1 9.64 < 9.87 pre-shot"]}')


def section_io():
    return f"""
<section>
  <span class="eyebrow">Cách chạy</span>
  <h2>Agent nhận gì, làm gì, trả gì</h2>
  <p>Mỗi "lần tưới theo giờ" là một điểm quyết định. Với mỗi điểm, ta dựng một prompt từ 3 giờ dữ liệu trước đó, gửi cho một mô hình, nhận về một câu trả lời JSON, rồi so với đáp án mà agent không được thấy.</p>
  <div class="fig">{svg_pipeline()}</div>
</section>

<section>
  <h2>Zero-shot nghĩa là gì ở đây</h2>
  <div class="tablewrap"><table>
    <tr><th>Cách</th><th>Agent được cho gì</th><th>Dùng ở pilot?</th></tr>
    <tr><td><b>Zero-shot</b></td><td>Vai trò, ngữ cảnh, định nghĩa, dữ liệu và câu hỏi. <b>Không có ví dụ</b> nào kèm đáp án.</td><td>Có, đây là cấu hình chính</td></tr>
    <tr><td>Few-shot (one-shot)</td><td>Như trên, cộng thêm 1 hoặc vài ví dụ "dữ liệu thế này → đáp án thế kia".</td><td>Chưa. Ví dụ dùng chung làm các agent giống nhau hơn, đúng thứ RQ2 đang đo; sẽ chỉ dùng để kiểm độ bền</td></tr>
    <tr><td>Fine-tune</td><td>Huấn luyện lại mô hình trên dữ liệu có nhãn.</td><td>Không ở RT1</td></tr>
  </table></div>
  <p class="take">"Mốc tham chiếu từ các ngày khác" trong prompt v2 không phải ví dụ có đáp án: chỉ là số đo điển hình lúc vừa tưới và trước lần tưới đầu, để agent biết thang đo. Vì vậy vẫn là zero-shot.</p>
</section>

<section>
  <h2>Một prompt thật (pilot v2, AGC, 30/09/2024 15:00)</h2>
  <div class="grid2">
    <div style="display:flex;flex-direction:column;gap:8px"><h3>System prompt (giống nhau mọi lần)</h3><pre class="code">{esc(PROMPT_SYSTEM)}</pre></div>
    <div style="display:flex;flex-direction:column;gap:8px"><h3>Đáp án (agent không thấy)</h3>
      <p>Cân cho thấy chậu chỉ hụt <b>3 g</b> so với lúc đầy nhất trong 24 giờ, dưới ngưỡng 25 g → <b>đủ nước</b> (không cần tưới).</p></div>
  </div>
  <h3>User prompt (rút gọn bảng số)</h3>
  <pre class="code">{esc(PROMPT_USER)}</pre>
  <div class="grid2">
    <div style="display:flex;flex-direction:column;gap:8px"><h3>Haiku trả lời: đúng</h3><pre class="code">{esc(OUT_HAIKU)}</pre></div>
    <div style="display:flex;flex-direction:column;gap:8px"><h3>DeepSeek Flash trả lời: sai</h3><pre class="code">{esc(OUT_DS)}</pre></div>
  </div>
  <p class="take warn">Cùng một prompt, hai mô hình đọc mốc tham chiếu khác nhau. Ngày 30/09 là ngày đầu sau khi giãn cây, đầu dò đọc thấp hơn mốc của các ngày sau, nên DeepSeek cho là khô. Haiku dựa vào việc đã có nước thoát và đầu dò đang tăng. Mốc tham chiếu cũng có thể đánh lừa: cần lấy mốc gần ngày hơn.</p>
</section>
"""


# ------------------------------------------------------------------ page
CSS = """
/* Layout: one reading column, each finding = short claim + one chart + one line on what it means. */
:root{--bg:#f6f8f6;--surface:#ffffff;--fg:#17211c;--muted:#5d6b64;--line:#d6ded9;
--leaf:#2f7d4f;--leaf-deep:#1d5534;--leaf-soft:#e3f0e7;--sky:#3b6ea8;--amber:#c27a12;--amber-soft:#f7ead4;
--display:"Space Grotesk",system-ui,sans-serif;--body:"Inter",system-ui,sans-serif;--mono:"JetBrains Mono",ui-monospace,monospace}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#0f1512;--surface:#16201b;--fg:#e4ece7;--muted:#9aaba2;--line:#2a3831;
--leaf:#5fb581;--leaf-deep:#8fd3a8;--leaf-soft:#1c2f24;--sky:#77a6dc;--amber:#e2a24a;--amber-soft:#33281a;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#0f1512;--surface:#16201b;--fg:#e4ece7;--muted:#9aaba2;--line:#2a3831;
--leaf:#5fb581;--leaf-deep:#8fd3a8;--leaf-soft:#1c2f24;--sky:#77a6dc;--amber:#e2a24a;--amber-soft:#33281a;color-scheme:dark}
body{background:var(--bg);color:var(--fg);font-family:var(--body);font-size:16px;line-height:1.6;
padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px));padding-block:32px 64px}
main{max-width:860px;margin:0 auto;display:flex;flex-direction:column;gap:48px}
h1,h2,h3{font-family:var(--display);text-wrap:balance;line-height:1.2;margin:0}
h1{font-size:clamp(28px,5vw,40px)}h2{font-size:24px}h3{font-size:18px}
p{margin:0;max-width:68ch}
.eyebrow{font-family:var(--mono);font-size:12px;letter-spacing:.08em;text-transform:uppercase;color:var(--muted)}
section{display:flex;flex-direction:column;gap:14px}
.status{display:flex;flex-wrap:wrap;gap:8px}
.pill{font-family:var(--mono);font-size:12px;padding:4px 10px;border-radius:999px;border:1px solid var(--line);background:var(--surface)}
.pill.warn{background:var(--amber-soft);border-color:var(--amber)}
.fig{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:16px;overflow-x:auto}
.fig svg{display:block;width:100%;min-width:520px;height:auto}
.fig svg .lab{font:14px var(--body);fill:var(--fg)}
.fig svg .small{font:12.5px var(--body);fill:var(--muted)}
.fig svg .h{font:600 14px var(--display);fill:var(--fg)}
.fig svg .mono{font:12px var(--mono);fill:var(--fg)}
.fig svg .mono.inv{fill:#ffffff}
.take{border-left:3px solid var(--leaf);padding:4px 0 4px 14px;color:var(--fg)}
.take.warn{border-left-color:var(--amber)}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,360px),1fr));gap:16px}
.grid2>*{min-width:0}
ul{margin:0;padding-left:20px;display:flex;flex-direction:column;gap:6px}
table{border-collapse:collapse;font-size:14px;width:100%}
td,th{border-bottom:1px solid var(--line);padding:8px 6px;text-align:left;vertical-align:top}
th{font-family:var(--display);font-weight:600}
.num{font-family:var(--mono);font-variant-numeric:tabular-nums}
.tablewrap{overflow-x:auto}
footer{color:var(--muted);font-size:13px}
pre.code{margin:0;background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:12px 14px;font:12.5px/1.55 var(--mono);white-space:pre-wrap;overflow-wrap:anywhere;color:var(--fg)}
"""


def page():
    return f"""<title>RT1 Pilot Insights</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600&family=JetBrains+Mono:wght@400&family=Space+Grotesk:wght@500;600&display=swap">
<style>{CSS}</style>
<main>
<header style="display:flex;flex-direction:column;gap:12px">
  <span class="eyebrow">PhD · RT1 · pilot tháng 11/2026</span>
  <h1>Khi dữ liệu cãi nhau, agent khuyên tưới ra sao?</h1>
  <p>Kết quả pilot đầu tiên của RT1 trên hai nguồn dữ liệu: nhà lưới dưa lưới ở Tân Tạo (không có đáp án thật) và AGC 2024 ở Hà Lan (có cân đo khối lượng chậu làm đáp án). Đây là insight để thiết kế lần chạy đầy đủ, chưa phải kết luận.</p>
  <div class="status"><span class="pill warn">Chưa đầy đủ</span><span class="pill">AGC: 24 điểm × 4 loại lỗi</span><span class="pill">Tân Tạo: 198 điểm (RQ1), 33 điểm (agent)</span><span class="pill">Chi phí LLM ≈ 6,5 USD</span></div>
</header>

<section>
  <span class="eyebrow">Khung</span>
  <h2>Bốn tầng xung đột</h2>
  <div class="fig">{svg_layers()}</div>
</section>
{section_io()}

<section>
  <span class="eyebrow">RQ1 · Tân Tạo</span>
  <h2>Dữ liệu bất đồng nhiều nhất vào buổi chiều</h2>
  <p>Mỗi ô là phần trăm số lần tưới theo giờ có loại bất đồng đó. 60% số lần tưới có ít nhất một loại; buổi chiều lên tới 78–83%.</p>
  <div class="fig">{svg_heatmap()}</div>
  <p class="take">EC của hai loại cảm biến đi ngược chiều đúng lúc nắng lên (8–10h) và nắng tắt (14–17h), gần như không có lúc 11–12h khi nhiệt độ đứng yên. Đó là dấu vết của lỗi do nhiệt, không phải đất thay đổi.</p>
</section>

<section class="grid2">
  <div style="display:flex;flex-direction:column;gap:12px">
    <h3>Hai loại cảm biến lệch ngược chiều theo nhiệt</h3>
    <div class="fig">{svg_ec_temp()}</div>
  </div>
  <div style="display:flex;flex-direction:column;gap:12px">
    <h3>N, P, K, độ mặn chỉ là EC nhân hệ số</h3>
    <div class="fig">{svg_derived()}</div>
    <p class="take warn">Agent thấy 5 con số "khớp nhau" nhưng thật ra chỉ có một phép đo.</p>
  </div>
</section>

<section>
  <span class="eyebrow">RQ2 · AGC 2024</span>
  <h2>Một luật cân bằng nước đơn giản thắng mọi cấu hình LLM</h2>
  <div class="fig">{svg_acc()}</div>
  <p class="take">Luật dựa trên giờ từ lần tưới trước, phút tưới và bức xạ đúng 0,75. Các cấu hình LLM chỉ 0,58–0,62, gần mức "luôn tưới" (0,50). Với 24 điểm, khoảng tin cậy còn chồng nhau.</p>
</section>

<section class="grid2">
  <div style="display:flex;flex-direction:column;gap:12px">
    <h3>LLM nghiêng về "chưa tưới", và ngữ cảnh làm nặng thêm</h3>
    <div class="fig">{svg_ctx()}</div>
    <p class="take warn">Có ngữ cảnh, Haiku bỏ sót 75% số lần chậu thật sự khô. Bỏ ngữ cảnh lại đúng hơn. Câu chữ của prompt đang lái quyết định: đã sửa ở pilot v2.</p>
  </div>
  <div style="display:flex;flex-direction:column;gap:12px">
    <h3>Agent nghi cảm biến kể cả khi không có lỗi</h3>
    <div class="fig">{svg_flags()}</div>
    <p class="take warn">Đầu dò 1 thật sự đọc thấp hơn hai đầu dò kia. Haiku nghi nó ngay cả khi không cấy lỗi; Sonnet gần như không bao giờ nghi.</p>
  </div>
</section>

<section>
  <h2>Chia dữ liệu giảm số lần cả ba agent cùng sai</h2>
  <p>Thiết kế 2×2: cùng hay khác mô hình nền, cùng hay chia dữ liệu (đầu dò / cân bằng nước / tất cả). Cột thấp hơn là tốt hơn.</p>
  <div class="fig">{svg_allwrong()}</div>
  <p class="take">Chia dữ liệu luôn cho tỉ lệ cùng sai thấp hơn (ví dụ lỗi nhiệt chung: 0,33–0,38 xuống 0,21–0,29). Đổi Haiku/Sonnet/Opus thì không giúp rõ. Nhưng độ đúng theo đa số chưa tăng, vì cả ba cùng mang thiên lệch "chưa tưới".</p>
</section>

<section>
  <span class="eyebrow">RQ3 · AGC 2024</span>
  <h2>Tín hiệu nào báo trước lời khuyên sai?</h2>
  <div class="fig">{svg_auroc()}</div>
  <p class="take">Hai tín hiệu tốt nhất: agent kém tự tin, và hai đường bằng chứng (đầu dò so với cân bằng nước) nói khác nhau. Độ lệch giữa ba đầu dò lại đi ngược: lệch nhiều thì agent ít sai hơn.</p>
</section>

<section>
  <span class="eyebrow">RQ1 → RQ2 · Tân Tạo</span>
  <h2>Ở Tân Tạo, agent gần như luôn bảo "cứ tưới"</h2>
  <div class="fig">{svg_ttu()}</div>
  <p class="take warn">Dữ liệu khác nhau chỉ làm xác suất "khô" thay đổi (Mi Flora trông khô hơn), không đổi quyết định. Câu hỏi "hẹn giờ sắp tưới, có nên tưới không" neo câu trả lời: đã sửa ở pilot v2.</p>
</section>

<section>
  <span class="eyebrow">Chưa đầy đủ</span>
  <h2>Giới hạn của pilot</h2>
  <ul>
    <li>Pilot nhỏ: 24 điểm có đáp án trên AGC; khoảng tin cậy rộng. Chưa đăng ký trước giả thuyết.</li>
    <li>Nhãn "khô" (hụt ≥ 25 g theo cân) là ngưỡng tạm do người phân tích đặt.</li>
    <li>AGC chỉ một khoang có cân; cân đo một chậu, đầu dò có thể ở chậu khác.</li>
    <li>Tân Tạo chưa có đáp án thật: chỉ đo lời khuyên thay đổi thế nào.</li>
    <li>"Khác mô hình" mới chỉ trong nhà Claude (Haiku, Sonnet, Opus). Key OpenAI hiện bị từ chối.</li>
    <li>Không chỉnh được nhiệt độ sinh qua CLI; một môi trường chạy.</li>
  </ul>
</section>

<section>
  <span class="eyebrow">Tiếp theo</span>
  <h2>Pilot v2 (đang chạy)</h2>
  <div class="tablewrap"><table>
    <tr><th>Vấn đề ở v1</th><th>Sửa ở v2</th></tr>
    <tr><td>Câu hỏi đặt "chờ" làm mặc định</td><td>Hai lựa chọn ngang nhau, có định nghĩa "thiếu nước" dùng chung</td></tr>
    <tr><td>Agent không có mốc cho số đo đầu dò</td><td>Mốc "vừa tưới" và "trước lần tưới đầu" của từng đầu dò, lấy từ các ngày khác</td></tr>
    <tr><td>Lỗi cấy che mất lệch thật của đầu dò 1</td><td>Cấy lỗi vào đầu dò đang đọc cao nhất, đẩy nó xa hơn</td></tr>
    <tr><td>Tân Tạo: câu hỏi neo vào "cứ tưới"</td><td>Ba lựa chọn (thêm / giữ / bỏ), thêm thời tiết ngoài trời và giờ tưới gần nhất</td></tr>
    <tr><td>Một cách diễn đạt</td><td>Hai cách diễn đạt (A, B) để kiểm độ bền</td></tr>
  </table></div>
</section>

<footer>Số liệu: code/rt1/ và writing/reports/rt1-pilot-2026-11-25.md trong repo. AGC 2024: 4TU.ResearchData, doi 10.4121/fa102772-32db-4b30-bace-12f2016722ce.</footer>
</main>
"""


if __name__ == "__main__":
    open(sys.argv[1], "w").write(page())
