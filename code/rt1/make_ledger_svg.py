"""Draws the Outcome Ledger framework as an animated SVG (SMIL; one day = one 12-second loop):
writing/figures/outcome-ledger-framework.svg. Vietnamese labels (overview figure for the candidate).
Static renderers show the hourly phase. Usage: python make_ledger_svg.py [v2]
v2 (29 Nov 2026, after Pilots D37-D38): the ledger rescales each party's number (logistic calibration), not only
weights it; the ask region is Chow's rule d < p < 1 - d with d set by the grower, not learned; the ledger keeps a
rolling window of one to three weeks; day one starts from the label-free rule with capped questions.
Output: outcome-ledger-framework-v2.svg."""
import sys
from pathlib import Path
from xml.sax.saxutils import escape as E

V2 = len(sys.argv) > 1 and sys.argv[1] == "v2"
W, H, DUR = 1500, (1016 if V2 else 990), "12s"
INK, MUTE, LINE, BG, CARD = "#1b2430", "#52606d", "#cfd6dd", "#f6f7f9", "#ffffff"
TEAL, BLUE, ORANGE, AMBER, RED = "#0b6e69", "#1d5fa8", "#d9722a", "#fdf1d3", "#b4391f"
o = []
A = o.append


def text(x, y, s, size=14, fill=INK, bold=False, anchor="start", extra=""):
    A(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}"{" font-weight=\"bold\"" if bold else ""} text-anchor="{anchor}"{extra}>{E(s)}</text>')


def anim(attr, values, key, discrete=True):
    return f'<animate attributeName="{attr}" dur="{DUR}" repeatCount="indefinite" values="{values}" keyTimes="{key}"{" calcMode=\"discrete\"" if discrete else ""}/>'


def token(path, colour, t0, t1, r=7):
    """A dot that travels along `path` between fractions t0 and t1 of the loop, hidden otherwise."""
    A(f'<circle r="{r}" fill="{colour}" opacity="0">'
      f'<animateMotion dur="{DUR}" repeatCount="indefinite" calcMode="linear" keyPoints="0;0;1;1" keyTimes="0;{t0};{t1};1" path="{path}"/>'
      f'<animate attributeName="opacity" dur="{DUR}" repeatCount="indefinite" calcMode="discrete" values="0;1;0" keyTimes="0;{t0};{t1}"/></circle>')


def arrow(x1, y, x2, colour=MUTE, w=2):
    d = 1 if x2 > x1 else -1
    A(f'<line x1="{x1}" y1="{y}" x2="{x2 - 9 * d}" y2="{y}" stroke="{colour}" stroke-width="{w}"/>')
    A(f'<polygon points="{x2},{y} {x2 - 10 * d},{y - 5} {x2 - 10 * d},{y + 5}" fill="{colour}"/>')


A(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Helvetica, Arial, sans-serif">')
A(f'<rect x="0" y="0" width="{W}" height="{H}" fill="{BG}"/>')
text(40, 48, "Framework Outcome Ledger: thực tế chấm mọi bên; sổ đọc lại con số của từng bên theo thành tích" if V2 else "Framework Outcome Ledger: thực tế chấm mọi bên, mức tin là thứ điểm số nói ra", 25 if not V2 else 23, bold=True)
if V2:
    A(f'<rect x="{W - 230}" y="26" width="190" height="28" rx="6" fill="{AMBER}" stroke="#d9982b"/>')
    text(W - 135, 45, "v2 · sửa theo D37–D38", 13.5, "#8a5a00", True, "middle")
text(40, 76, "Một vòng lặp là một ngày (sprint một ngày). Hình chạy lặp 12 giây: sáng đọc sổ → mỗi giờ nhận định → tối chấm điểm.", 15, MUTE)

# ---- phases (top strip); the active one is highlighted in turn
PH = [(250, "SÁNG · Đọc sổ", "Gạt cảm biến không còn khớp cân; tính lại", "mức tin; đặt vùng hỏi theo giá của người trồng", "0;0.333"),
      (610, "MỖI GIỜ · Nhận định", "Các bên nói; sổ đổi thành xác suất đã hiệu", "chỉnh; xa ngưỡng thì quyết, gần ngưỡng thì hỏi", "0.333;0.667"),
      (970, "TỐI · Chấm điểm", "Cân trả lời; mọi bên bị chấm;", "cuốn sổ dày thêm một ngày", "0.667;1")]
if V2:
    PH = [(250, "SÁNG · Đọc sổ", "Gạt cảm biến không còn khớp cân; học lại", "cách đọc con số của từng bên (1–3 tuần gần nhất)", "0;0.333"),
          (610, "MỖI GIỜ · Nhận định", "Các bên nói; sổ chỉnh thang rồi gộp thành p;", "hỏi người khi d < p < 1 − d, còn lại tự quyết", "0.333;0.667"),
          (970, "TỐI · Chấm điểm", "Cân trả lời; mọi bên bị chấm; sổ thêm", "một ngày, bỏ ngày cũ nhất (sổ biết quên)", "0.667;1")]
for i, (x, t, l1, l2, win) in enumerate(PH):
    a, b = win.split(";")
    vals = {0: f"#d9ecea;{CARD};{CARD}", 1: f"{CARD};#d9ecea;{CARD}", 2: f"{CARD};{CARD};#d9ecea"}[i]
    sw = {0: "3;1.5;1.5", 1: "1.5;3;1.5", 2: "1.5;1.5;3"}[i]
    A(f'<rect x="{x}" y="100" width="330" height="84" rx="10" fill="{"#d9ecea" if i == 1 else CARD}" stroke="{TEAL}" stroke-width="{3 if i == 1 else 1.5}">'
      + anim("fill", vals, "0;0.333;0.667") + anim("stroke-width", sw, "0;0.333;0.667") + "</rect>")
    text(x + 165, 127, t, 17, TEAL, True, "middle")
    text(x + 165, 149, l1, 12.5, MUTE, anchor="middle")
    text(x + 165, 166, l2, 12.5, MUTE, anchor="middle")
arrow(580, 142, 610, TEAL, 2.5)
arrow(940, 142, 970, TEAL, 2.5)
A(f'<path d="M1135,184 C1135,204 1100,204 775,204 C450,204 415,204 415,186" fill="none" stroke="{TEAL}" stroke-width="2" stroke-dasharray="6 5"/>')
A(f'<polygon points="415,184 410,195 420,195" fill="{TEAL}"/>')
A(f'<rect x="715" y="195" width="120" height="18" rx="4" fill="{BG}"/>')
text(775, 208, "ngày hôm sau", 12.5, TEAL, True, "middle")

# ---- parties (left), ledger (centre), reality and rules (right)
PX, PW, LX, LW, RX, RW = 40, 330, 590, 400, 1190, 270
ROWS = [("Cảm biến", "nói: “giá thể ướt chừng này”", "được nhận làm bằng chứng hay không", 0.85, 0.85, 0.20),
        ("Công cụ (luật, láng giềng, mô hình nhỏ)", "nói: “thiếu nước: có / không”", "công cụ nào được quyết", 0.55, 0.70, 0.70),
        ("Agent LLM", "nói: quyết định + xác suất tự nói", "lời nó nặng bao nhiêu", 0.45, 0.50, 0.50),
        ("Người vận hành", "nói: nhận, sửa, hoặc bác", "khi nào hỏi; nghe ai khi bất đồng", 0.60, 0.72, 0.72)]
if V2:
    ROWS[2] = ("Agent LLM", "nói: quyết định + xác suất tự nói", "con số của nó được đọc lại ra sao (chỉnh thang)", 0.45, 0.50, 0.50)
    ROWS[3] = ("Người vận hành", "nói: nhận, sửa, hoặc bác; độ đúng q", "hỏi khi min(p, 1−p) > d + (1 − q); nghe ai", 0.60, 0.72, 0.72)
Y0, RH, GAP = 262, 104, 14
A(f'<rect x="{LX}" y="{Y0 - 34}" width="{LW}" height="{4 * RH + 3 * GAP + 44}" rx="12" fill="{CARD}" stroke="{INK}" stroke-width="2"/>')
A(f'<rect x="{LX}" y="{Y0 - 34}" width="{LW}" height="30" rx="12" fill="{INK}"/><rect x="{LX}" y="{Y0 - 18}" width="{LW}" height="14" fill="{INK}"/>')
text(LX + LW / 2, Y0 - 13, "CUỐN SỔ: ai đã nói gì, thực tế ra sao, điểm bao nhiêu", 14, "#ffffff", True, "middle")
for i, (name, claim, decides, s0, s1, s2) in enumerate(ROWS):
    y = Y0 + i * (RH + GAP)
    yc = y + RH / 2
    A(f'<rect x="{PX}" y="{y}" width="{PW}" height="{RH}" rx="10" fill="{CARD}" stroke="{LINE}" stroke-width="1.5"/>')
    A(f'<rect x="{PX}" y="{y}" width="7" height="{RH}" fill="{BLUE}"/>')
    text(PX + 20, y + 28, name, 16, bold=True)
    text(PX + 20, y + 50, claim, 13, MUTE)
    text(PX + 20, y + 74, "điểm quyết định:", 11.5, TEAL, True)
    text(PX + 20, y + 91, decides, 12.5, INK)
    # claim arrow (party -> ledger) and trust arrow (ledger -> party)
    arrow(PX + PW + 6, yc - 12, LX - 6, BLUE)
    text((PX + PW + LX) / 2, yc - 19, "nhận định", 11.5, BLUE, anchor="middle")
    arrow(LX - 6, yc + 14, PX + PW + 6, TEAL)
    text((PX + PW + LX) / 2, yc + 31, "cách đọc + mức tin hôm nay" if V2 else "mức tin hôm nay", 11.5, TEAL, anchor="middle")
    token(f"M{LX - 6},{yc + 14} L{PX + PW + 6},{yc + 14}", TEAL, 0.04 + 0.03 * i, 0.22 + 0.03 * i)       # morning: trust goes out
    token(f"M{PX + PW + 6},{yc - 12} L{LX - 6},{yc - 12}", BLUE, 0.36 + 0.03 * i, 0.50 + 0.03 * i)      # hour: claims come in
    # ledger row with a score bar that changes in the evening
    A(f'<line x1="{LX + 14}" y1="{y - 6}" x2="{LX + LW - 14}" y2="{y - 6}" stroke="{LINE}" stroke-width="1"/>' if i else "")
    text(LX + 18, y + 26, name.split(" (")[0], 14, bold=True)
    text(LX + 18, y + 47, "đã nói  ·  thực tế  ·  đúng / sai", 12, MUTE)
    BW = LW - 150
    A(f'<rect x="{LX + 18}" y="{y + 60}" width="{BW}" height="16" rx="4" fill="#eceff3"/>')
    colour = RED if s2 < 0.3 else TEAL
    A(f'<rect x="{LX + 18}" y="{y + 60}" width="{BW * s1:.0f}" height="16" rx="4" fill="{TEAL}">'
      + anim("width", f"{BW * s0:.0f};{BW * s0:.0f};{BW * s2 if i == 0 else BW * s1:.0f};{BW * s2 if i == 0 else BW * s1:.0f}", "0;0.70;0.86;1", discrete=False)
      + (anim("fill", f"{TEAL};{TEAL};{RED};{RED}", "0;0.70;0.86;1") if i == 0 else "") + "</rect>")
    text(LX + 26 + BW, y + 73, "điểm", 12, MUTE)
    if i == 0:
        A(f'<text x="{LX + 18}" y="{y + 94}" font-size="12" fill="{RED}" font-weight="bold" opacity="0">{E("một đầu dò thôi khớp cân → sáng mai bị gạt")}'
          + anim("opacity", "0;1;0", "0;0.80;0.999") + "</text>")
# reality
A(f'<rect x="{RX}" y="{Y0}" width="{RW}" height="{2 * RH + GAP}" rx="12" fill="#fff3e6" stroke="{ORANGE}" stroke-width="2"/>')
text(RX + RW / 2, Y0 + 34, "THỰC TẾ", 18, ORANGE, True, "middle")
text(RX + RW / 2, Y0 + 60, "cân dưới chậu", 15, INK, anchor="middle")
text(RX + RW / 2, Y0 + 84, "(về sau: quả thu được)", 12.5, MUTE, anchor="middle")
for k, ln in enumerate(["Đến trễ: cuối ngày mới biết", "giờ nào chậu thật sự thiếu nước.", "", "Là bên duy nhất không ai", "trong hệ chấm lại được."]):
    text(RX + RW / 2, Y0 + 116 + k * 18, ln, 12.5, MUTE, anchor="middle")
yr = Y0 + RH + GAP / 2
arrow(RX - 6, yr, LX + LW + 6, ORANGE, 2.5)
text((RX + LX + LW) / 2, yr - 9, "kết quả thật", 12, ORANGE, True, "middle")
for k in range(3):
    token(f"M{RX - 6},{yr} L{LX + LW + 6},{yr}", ORANGE, 0.69 + 0.05 * k, 0.80 + 0.05 * k, 8)
# rules read from the ledger
y2 = Y0 + 2 * (RH + GAP)
A(f'<rect x="{RX}" y="{y2}" width="{RW}" height="{2 * RH + GAP}" rx="12" fill="{CARD}" stroke="{TEAL}" stroke-width="2"/>')
text(RX + RW / 2, y2 + 30, "LUẬT ĐỌC RA TỪ SỔ", 15, TEAL, True, "middle")
RULES = ["• cảm biến nào được nhận", "• công cụ nào được quyết", "• lời agent nặng bao nhiêu", "• vùng nào thì hỏi người", "• mâu thuẫn nào máy xử lý,", "  cái nào dành cho người"]
if V2:
    RULES = ["• cảm biến nào được nhận", "• con số mỗi bên đọc lại ra sao", "  (chỉnh thang, không chỉ trọng số)", "• mâu thuẫn nào máy xử lý,", "  cái nào dành cho người"]
for k, ln in enumerate(RULES):
    text(RX + 22, y2 + 58 + k * 22, ln, 13.5, INK)
if V2:
    text(RX + 22, y2 + 58 + 5 * 22 + 6, "Không học từ sổ: giá câu hỏi d,", 12.5, "#8a5a00", True)
    text(RX + 22, y2 + 58 + 6 * 22 + 2, "giá bỏ sót / tưới thừa: người trồng đặt", 12.5, "#8a5a00", True)
yq = y2 + RH + GAP / 2
arrow(LX + LW + 6, yq, RX - 6, TEAL, 2.5)
text((RX + LX + LW) / 2, yq - 9, "sáng: đọc sổ", 12, TEAL, True, "middle")
token(f"M{LX + LW + 6},{yq} L{RX - 6},{yq}", TEAL, 0.02, 0.16, 8)

# ---- bottom: the hourly decision on a number line with the ask region
by = Y0 + 4 * RH + 3 * GAP + 44
A(f'<rect x="40" y="{by}" width="{W - 80}" height="{210 if V2 else 184}" rx="12" fill="{CARD}" stroke="{LINE}" stroke-width="1.5"/>')
if V2:
    text(60, by + 30, "Mỗi giờ: sổ chỉnh thang và gộp các con số thành xác suất p. Hỏi người khi d < p < 1 − d (luật Chow); d là giá một câu hỏi, người trồng đặt.", 14, bold=True)
    text(60, by + 54, "agent tự nói · trung bình các LLM · phiếu các LLM · mô hình học máy  →  hồi quy logistic học mỗi sáng trên thành tích (chỉnh thang + gộp)  →  p", 12.5, MUTE)
else:
    text(60, by + 30, "Mỗi giờ: sổ đổi nhận định của các bên thành một xác suất thiếu nước đã hiệu chỉnh. Xa ngưỡng thì hệ tự quyết; gần ngưỡng thì agent chuyển cho người.", 14, bold=True)
NX0, NX1, NY = 330, 1170, by + 96
X = lambda v: NX0 + (NX1 - NX0) * v  # noqa: E731
A(f'<rect x="{NX0}" y="{NY - 9}" width="{NX1 - NX0}" height="18" rx="4" fill="#eceff3"/>')
LO, HI = (0.2, 0.8) if V2 else (0.35, 0.65)
A(f'<rect x="{X(LO)}" y="{NY - 9}" width="{X(HI) - X(LO)}" height="18" fill="{AMBER}" stroke="#d9982b" stroke-width="1.2"/>')
if V2:
    text(X(LO), NY - 14, "d = 0.2", 11.5, "#8a5a00", anchor="middle")
    text(X(HI), NY - 14, "1 − d = 0.8", 11.5, "#8a5a00", anchor="middle")
A(f'<line x1="{X(0.5)}" y1="{NY - 16}" x2="{X(0.5)}" y2="{NY + 16}" stroke="{MUTE}" stroke-dasharray="3 3"/>')
text(X(0.5), NY - 22, "vùng hỏi người (không cần học)" if V2 else "vùng hỏi người", 12.5, "#8a5a00", True, "middle")
text(X(0.0), NY + 34, "0 · chắc là đủ nước", 12, MUTE)
text(X(1.0), NY + 34, "chắc là thiếu nước · 1", 12, MUTE, anchor="end")
text(X(0.5), NY + 34, "ngưỡng 0.5 (dời được theo giá bỏ sót và tưới thừa)" if V2 else "ngưỡng (đặt theo giá bỏ sót và tưới thừa)", 12, MUTE, anchor="middle")
kt = "0;0.36;0.46;0.52;0.60;1"
A(f'<circle cx="{X(0.56):.0f}" cy="{NY}" r="10" fill="{BLUE}" stroke="#ffffff" stroke-width="2">'
  + anim("cx", f"{X(0.5):.0f};{X(0.5):.0f};{X(0.88):.0f};{X(0.88):.0f};{X(0.56):.0f};{X(0.56):.0f}", kt, discrete=False) + "</circle>")
for (bx, lab, sub, on, col, bg) in ((60, "Hệ tự quyết", "p = 0.88 → “tưới”", "0;0.46;0.53", TEAL, "#d9ecea"), (1200, "Hỏi người", "p = 0.56 → kèm bằng chứng", "0;0.60;0.667", "#8a5a00", AMBER)):
    a, b, c = on.split(";")
    A(f'<rect x="{bx}" y="{NY - 34}" width="240" height="68" rx="10" fill="{CARD}" stroke="{col}" stroke-width="1.5">'
      + anim("fill", f"{CARD};{bg};{CARD}", f"{a};{b};{c}") + anim("stroke-width", "1.5;3.5;1.5", f"{a};{b};{c}") + "</rect>")
    text(bx + 120, NY - 6, lab, 16, col, True, "middle")
    text(bx + 120, NY + 16, sub, 12.5, MUTE, anchor="middle")
if V2:
    text(60, by + 194, "Ngày 1–2 sổ còn trống: dùng luật không nhãn (chỉ số đầu dò < 0.5) và giới hạn số câu hỏi mỗi ngày; từ khoảng ngày thứ 3 sổ bắt đầu hơn luật (D37).", 13.5, "#8a5a00")
text(60, by + 168, "Agent vận hành vòng lặp (gom bằng chứng, chọn công cụ, viết câu hỏi, giải thích) nhưng không giữ sổ: bên bị chấm không thể là bên chấm.", 13.5, INK)
text(W - 60, H - 14, "Chấm xanh dương: nhận định · xanh lục: mức tin · cam: kết quả thật. Mở bằng trình duyệt hoặc bản xem trước của VS Code để thấy chuyển động.", 12, MUTE, anchor="end")
A("</svg>")
out = Path(__file__).resolve().parents[2] / "writing" / "figures" / ("outcome-ledger-framework-v2.svg" if V2 else "outcome-ledger-framework.svg")
out.write_text("\n".join(x for x in o if x))
print("ok", out.name, len(o))
