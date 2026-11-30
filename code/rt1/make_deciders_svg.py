from pathlib import Path

W = 1500
rows = [
    ("Mốc: đoán theo giờ", "Không nhìn cảm biến. Hỏi: giờ này ở các ngày", "trước, chậu thường thiếu nước hay không?", (0, 1, 0), 65.6, 52.4, 82.6),
    ("Luật đầu dò, ngưỡng học", "Tính chỉ số đầu dò (0 = khô, 1 = ướt). Thiếu nước", "nếu chỉ số &lt; ngưỡng; ngưỡng học từ kết quả cân.", (1, 1, 0), 70.4, 59.3, 86.0),
    ("Luật “chỉ số &lt; 0.5”", "Cùng chỉ số đó, ngưỡng cố định 0.5: chậu gần", "mức khô hơn mức ướt thì coi là thiếu nước.", (1, 0, 0), 71.7, 61.4, 86.4),
    ("Agent LLM, không dùng cân", "LLM đọc bảng số đo 3 giờ và tự suy luận.", "Không được xem ca cũ, không có ngưỡng học.", (1, 0, 1), 71.1, 67.4, 80.3),
    ("Bỏ phiếu 4 láng giềng", "Tìm 4 giờ quá khứ có số đo giống nhất,", "rồi theo đa số kết quả cân của 4 giờ đó.", (1, 1, 0), 76.9, 77.9, 81.9),
    ("Mô hình học máy", "Gradient boosting học từ 7 đặc trưng và", "kết quả cân của các ngày trước, học lại mỗi sáng.", (1, 1, 0), 76.5, 71.0, 86.6),
    ("Agent SYS đầy đủ", "LLM đọc số đo + 8 ca cũ giống nhất kèm kết quả", "cân + kết luận hai luật; phân vân thì 3 LLM bỏ phiếu.", (1, 1, 1), 76.8, 75.4, 83.5),
]
INK, MUTE, LINE, BG, CARD = "#1f2933", "#52606d", "#cbd2d9", "#f7f8fa", "#ffffff"
ACC, REC, PRE = "#0b6e69", "#e07b39", "#7b8794"
o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="1050" viewBox="0 0 {W} 1050" font-family="Helvetica, Arial, sans-serif">',
     f'<rect x="0" y="0" width="{W}" height="1050" fill="{BG}"/>',
     f'<text x="40" y="48" font-size="26" font-weight="bold" fill="{INK}">Bảy cách ra quyết định tưới, và mỗi cách đúng tới đâu</text>',
     f'<text x="40" y="76" font-size="15" fill="{MUTE}">Trigger, AGC 2024 · 247 giờ quyết định trên 24 ngày phát triển · 58.7% số giờ là thiếu nước · quyết định bắt buộc, không hỏi người</text>']


def box(x, y, w, h, t1, t2=None, fill=CARD):
    s = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" stroke="{LINE}" stroke-width="1.5"/>']
    if t2:
        s.append(f'<text x="{x + w / 2}" y="{y + h / 2 - 4}" font-size="15" font-weight="bold" fill="{INK}" text-anchor="middle">{t1}</text>')
        s.append(f'<text x="{x + w / 2}" y="{y + h / 2 + 16}" font-size="13" fill="{MUTE}" text-anchor="middle">{t2}</text>')
    else:
        s.append(f'<text x="{x + w / 2}" y="{y + h / 2 + 5}" font-size="15" font-weight="bold" fill="{INK}" text-anchor="middle">{t1}</text>')
    return s


def arrow(x1, y, x2):
    return [f'<line x1="{x1}" y1="{y}" x2="{x2 - 9}" y2="{y}" stroke="{MUTE}" stroke-width="2"/>',
            f'<polygon points="{x2},{y} {x2 - 10},{y - 5} {x2 - 10},{y + 5}" fill="{MUTE}"/>']


# top strip: what every decider does
y0 = 100
o += box(40, y0, 330, 64, "Mỗi giờ, từ 07h đến 17h", "số đo 3 giờ gần nhất: 3 đầu dò, tưới, nước thoát")
o += arrow(370, y0 + 32, 420)
o += box(420, y0, 250, 64, "Một trong bảy cách dưới đây", "chỉ được dùng dữ liệu các ngày trước")
o += arrow(670, y0 + 32, 720)
o += box(720, y0, 230, 64, "“Tưới” hoặc “chưa tưới”", "một quyết định cho giờ đó")
o += arrow(950, y0 + 32, 1000)
o += box(1000, y0, 460, 64, "Cân chậu chấm đúng hay sai", "thiếu nước = hụt từ 25 g so với đỉnh trọng lượng 24 giờ")

# header of the table
yh = 205
XN, XU, XB = 40, 560, 800
o.append(f'<text x="{XN + 16}" y="{yh}" font-size="13" font-weight="bold" fill="{MUTE}">CÁCH LÀM</text>')
for i, lab in enumerate(("Cảm biến", "Kết quả cân", "LLM")):
    o.append(f'<text x="{XU + 36 + i * 76}" y="{yh}" font-size="13" font-weight="bold" fill="{MUTE}" text-anchor="middle">{lab}</text>')
o.append(f'<text x="{XU + 112}" y="{yh - 20}" font-size="13" font-weight="bold" fill="{MUTE}" text-anchor="middle">DÙNG GÌ</text>')
o.append(f'<text x="{XB}" y="{yh}" font-size="13" font-weight="bold" fill="{MUTE}">KẾT QUẢ (%)</text>')
BW = 440
for v in (0, 25, 50, 75, 100):
    xx = XB + 150 + BW * v / 100
    o.append(f'<text x="{xx}" y="{yh}" font-size="12" fill="{MUTE}" text-anchor="middle">{v}</text>')

RH, y = 96, 220
for k, (name, l1, l2, use, acc, rec, pre) in enumerate(rows):
    group = "#eef6f5" if use[1] and k >= 4 else CARD
    o.append(f'<rect x="{XN}" y="{y}" width="{W - 80}" height="{RH - 10}" rx="8" fill="{group}" stroke="{LINE}" stroke-width="1.2"/>')
    o.append(f'<text x="{XN + 16}" y="{y + 28}" font-size="17" font-weight="bold" fill="{INK}">{k + 1}. {name}</text>')
    o.append(f'<text x="{XN + 16}" y="{y + 50}" font-size="13.5" fill="{MUTE}">{l1}</text>')
    o.append(f'<text x="{XN + 16}" y="{y + 68}" font-size="13.5" fill="{MUTE}">{l2}</text>')
    for i, u in enumerate(use):
        cx = XU + 36 + i * 76
        if u:
            o.append(f'<circle cx="{cx}" cy="{y + 43}" r="11" fill="{INK}"/>')
        else:
            o.append(f'<circle cx="{cx}" cy="{y + 43}" r="10" fill="none" stroke="{LINE}" stroke-width="2"/>')
    for v in (0, 25, 50, 75, 100):
        xx = XB + 150 + BW * v / 100
        o.append(f'<line x1="{xx}" y1="{y + 8}" x2="{xx}" y2="{y + RH - 18}" stroke="{LINE}" stroke-width="1"/>')
    for j, (lab, val, col) in enumerate((("Đúng chung", acc, ACC), ("Bắt được thiếu nước", rec, REC), ("Nói tưới mà đúng", pre, PRE))):
        yy = y + 12 + j * 23
        o.append(f'<text x="{XB + 142}" y="{yy + 13}" font-size="12.5" fill="{MUTE}" text-anchor="end">{lab}</text>')
        o.append(f'<rect x="{XB + 150}" y="{yy}" width="{BW * val / 100:.1f}" height="17" rx="3" fill="{col}"/>')
        o.append(f'<text x="{XB + 150 + BW * val / 100 + 8:.1f}" y="{yy + 13}" font-size="13" font-weight="bold" fill="{INK}">{val:.1f}</text>')
    y += RH
    if k == 3:
        o.append(f'<line x1="{XN}" y1="{y - 5}" x2="{W - 40}" y2="{y - 5}" stroke="{MUTE}" stroke-width="1.5" stroke-dasharray="6 5"/>')

# notes
yn = y + 22
o.append(f'<circle cx="{XN + 12}" cy="{yn - 5}" r="8" fill="{INK}"/><text x="{XN + 28}" y="{yn}" font-size="13.5" fill="{MUTE}">có dùng</text>')
o.append(f'<circle cx="{XN + 110}" cy="{yn - 5}" r="7" fill="none" stroke="{LINE}" stroke-width="2"/><text x="{XN + 126}" y="{yn}" font-size="13.5" fill="{MUTE}">không dùng</text>')
o.append(f'<rect x="{XN + 230}" y="{yn - 14}" width="26" height="16" rx="3" fill="#eef6f5" stroke="{LINE}"/><text x="{XN + 264}" y="{yn}" font-size="13.5" fill="{MUTE}">nhóm đạt mức cao nhất (khoảng 77% đúng): cả ba đều cần kết quả cân của chính khoang đó</text>')
notes = ["Ba điều rút ra:  (1) Agent LLM không hơn cách bằng code ở nhóm nào: cách 4 ngang cách 3, cách 7 ngang cách 5 và 6.",
         "(2) Có kết quả cân thì bắt thêm được khoảng 10–15 điểm giờ thiếu nước; tỉ lệ “nói tưới mà đúng” gần như không đổi.",
         "(3) Mọi cách đều dè dặt: ít tưới thừa, nhưng bỏ sót nhiều giờ thiếu nước. Chênh 1–3 điểm giữa hai dòng không nên coi là thật (247 giờ)."]
for i, n in enumerate(notes):
    o.append(f'<text x="{XN}" y="{yn + 34 + i * 23}" font-size="14.5" fill="{INK}">{n}</text>')
o.append(f'<text x="{XN}" y="{yn + 34 + 3 * 23 + 6}" font-size="12.5" fill="{MUTE}">Agent: trung bình 3 seed. Nguồn: code/rt1/metrics_table.py, data/agc2024/rt1_opt/metrics_table/metrics_table_trigger_dev.csv. Kết quả thăm dò trên ngày phát triển.</text>')
o.append("</svg>")
Path("writing/figures/rt1-deciders-explained.svg").write_text("\n".join(o))
print(yn + 34 + 3 * 23 + 6)
