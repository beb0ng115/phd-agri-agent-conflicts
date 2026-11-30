"""Draws the research funnel (top-down, from the industry to the outputs) as writing/figures/research-funnel.svg.
Vietnamese labels: the figure is for the candidate's own overview. Usage: python make_funnel_svg.py"""
from pathlib import Path
from xml.sax.saxutils import escape as E

LEVELS = [
    ("1", "Ngành", "Nông nghiệp và nước ở Đồng bằng sông Cửu Long",
     ["Nông trại nhỏ tưới theo lịch cố định (mỗi giờ, 07h–17h).", "Tưới thừa thì tốn nước và phân; tưới thiếu thì cây chịu stress."]),
    ("2", "Xu hướng", "Cảm biến rẻ + IoT + agent LLM = “cố vấn tưới bằng AI”",
     ["Dựng thì dễ, nhưng ba bài tổng quan 2026 đều nói: thiếu bằng chứng trên quyết định thật,", "thiếu so sánh công bằng với luật đơn giản, chưa ai đo việc hỏi người."]),
    ("3", "Vấn đề", "Khi dữ liệu, agent và người bất đồng thì tin ai?",
     ["Bốn tầng xung đột: dữ liệu–dữ liệu, agent–dữ liệu, agent–agent, agent–người.", "Ý chính: bất đồng chỉ có giá trị khi hai bên có bằng chứng độc lập."]),
    ("4", "Bài toán", "Một quyết định cụ thể: giờ này tưới, chưa tưới, hay hỏi người",
     ["Cây trồng chậu trong nhà màng; đầu vào là số đo 3 giờ gần nhất.", "Nhãn do ta tự định nghĩa từ số đo cân: chậu hụt từ 25 g so với đỉnh 24 giờ là “thiếu nước” (ngưỡng tạm thời)."]),
    ("5", "Câu hỏi", "RQ1 bằng chứng dẫn sai ở đâu · RQ2 agent kiểm nhau có giúp không · RQ3 khi nào hỏi người",
     ["RT1 (ba câu trên, không cần người tham gia) → RT2 (người vận hành: giá một câu hỏi,", "khi nào bác lời khuyên, ai đúng) → RT3 (mùa khác, site khác, phần cứng biên)."]),
    ("6", "Dữ liệu", "Bốn chặng dữ liệu, mỗi chặng dựa vào chặng trước (chi tiết ở dải bên dưới)",
     ["TTU vòng 1 (dữ liệu của mình, chưa có cân) → AGC 2024 (dữ liệu công khai, có cân do đội thi tự lắp)", "→ TTU vòng 2 (có cân, lắp theo bài học từ AGC) → TTU vòng 3 (có người vận hành)."]),
    ("7", "Thiết kế thí nghiệm", "Khám phá → đăng ký trước → xác nhận",
     ["Chạy online: mỗi ngày chỉ dùng các ngày trước. Ngày chẵn để phát triển, ngày lẻ để kiểm định một lần.", "Đối chứng bắt buộc: mốc theo giờ, luật, bỏ phiếu láng giềng, mô hình nhỏ, nhãn xáo, 3 seed, bơm lỗi."]),
    ("8", "Hệ thống AI", "Vòng tư vấn theo giai đoạn, có kiểm toán",
     ["Nhận nguồn dữ liệu → bộ quyết định theo lượng nhãn (luật / láng giềng / mô hình / agent LLM)", "→ hiệu chỉnh ngoài LLM → vùng hỏi người → người quyết. LLM: giải thích và đối thoại (RT2)."]),
    ("9", "Kết quả đến nay", "AGC 2024, 1.037 giờ có nhãn: 37 vòng + kiểm định + 32 pilot",
     ["Agent LLM = bỏ phiếu láng giềng = mô hình nhỏ (sai 23%). Bỏ 4 ngày gần như không tưới thì chưa cách nào tách khỏi mốc theo giờ.", "Hiệu chỉnh + hỏi người giảm nửa chi phí trên ngày chưa thấy (0.335 → 0.168). Sáu LLM sai cùng nhau. Chỉ một khoang dùng được."]),
    ("10", "Đầu ra", "Bài báo P1–P4, công thức cho người trồng, bộ benchmark mở",
     ["Nhận cảm biến trong 5 ngày đầu · cân chậu 2 lần mỗi ngày · dùng bộ quyết định đơn giản", "· để hệ hỏi khi không chắc · đặt ngưỡng theo giá của hai kiểu lỗi."]),
]
W, TOP, RH, GAP = 1560, 120, 80, 8
CX, W0, W1 = 330, 600, 250                       # funnel centre, top width, bottom width
COL = ["#0d4f4b", "#0f5a55", "#11655f", "#14716a", "#177d75", "#1a8a82", "#2a968c", "#3ea296", "#56aea1", "#70baad"]
INK, MUTE, BG = "#1b2430", "#52606d", "#f6f7f9"
H = TOP + len(LEVELS) * (RH + GAP) + 70 + 520
o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Helvetica, Arial, sans-serif">',
     f'<rect x="0" y="0" width="{W}" height="{H}" fill="{BG}"/>',
     f'<text x="40" y="46" font-size="26" font-weight="bold" fill="{INK}">{E("Phễu nghiên cứu: từ ngành nông nghiệp xuống tới hệ thống AI và đầu ra")}</text>',
     f'<text x="40" y="74" font-size="15" fill="{MUTE}">{E("Đọc từ trên xuống: mỗi tầng thu hẹp tầng trên thành một thứ làm được và đo được. Bên phải là nội dung cụ thể của tầng đó trong luận án.")}</text>',
     f'<text x="{CX}" y="104" font-size="13" font-weight="bold" fill="{MUTE}" text-anchor="middle">RỘNG</text>']
n = len(LEVELS)
for i, (num, tag, title, lines) in enumerate(LEVELS):
    y = TOP + i * (RH + GAP)
    wa = W0 - (W0 - W1) * i / n
    wb = W0 - (W0 - W1) * (i + 1) / n
    o.append(f'<polygon points="{CX - wa / 2:.1f},{y} {CX + wa / 2:.1f},{y} {CX + wb / 2:.1f},{y + RH} {CX - wb / 2:.1f},{y + RH}" fill="{COL[i]}"/>')
    o.append(f'<text x="{CX}" y="{y + RH / 2 - 4}" font-size="19" font-weight="bold" fill="#ffffff" text-anchor="middle">{E(tag)}</text>')
    o.append(f'<text x="{CX}" y="{y + RH / 2 + 18}" font-size="13" fill="#e6f2f0" text-anchor="middle">{E("tầng " + num)}</text>')
    # connector and detail block
    x0 = CX + (wa + wb) / 4 + 6
    o.append(f'<line x1="{x0:.1f}" y1="{y + RH / 2}" x2="676" y2="{y + RH / 2}" stroke="{COL[i]}" stroke-width="2"/>')
    o.append(f'<rect x="676" y="{y}" width="{W - 676 - 40}" height="{RH}" rx="8" fill="#ffffff" stroke="#d9dee4" stroke-width="1.2"/>')
    o.append(f'<rect x="676" y="{y}" width="6" height="{RH}" fill="{COL[i]}"/>')
    o.append(f'<text x="696" y="{y + 24}" font-size="16.5" font-weight="bold" fill="{INK}">{E(title)}</text>')
    for k, ln in enumerate(lines):
        o.append(f'<text x="696" y="{y + 45 + k * 19}" font-size="13.5" fill="{MUTE}">{E(ln)}</text>')
yb = TOP + n * (RH + GAP)
o.append(f'<text x="{CX}" y="{yb + 12}" font-size="13" font-weight="bold" fill="{MUTE}" text-anchor="middle">HẸP</text>')
o.append(f'<text x="40" y="{yb + 44}" font-size="13" fill="{MUTE}">{E("Tầng 1–3 là vì sao; tầng 4–5 là hỏi gì; tầng 6–8 là làm thế nào; tầng 9–10 là được gì. Số liệu ở tầng 9 là kết quả thăm dò trên một bộ dữ liệu công khai, trừ con số 0.335 → 0.168 đã đăng ký trước.")}</text>')
# ---- data strip: four stages, each built on the one before ----
STAGES = [
    ("TTU vòng 1", "19/9/2026 → nay · dữ liệu của chính mình", "#0f5a55", [
        ("Là gì", "Nhà màng dưa lưới ở ĐH Tân Tạo (Long An). 5 chậu xơ dừa, mỗi chậu một cảm biến (2 RS485 8-trong-1, 3 Mi Flora), nhiệt ẩm trong nhà, thời tiết công khai. Khoảng 737.000 số đo. Tưới hẹn giờ 11 lần mỗi ngày."),
        ("Thiếu", "Không có cân, nên không biết một lời khuyên tưới là đúng hay sai."),
        ("Đã làm", "Đo các bất đồng trong dữ liệu: N-P-K chỉ là hàm của EC; Mi Flora đọc ướt hơn khi nóng; trong nhà nóng hơn thời tiết công khai 9–12 °C. Bơm lỗi để thử các phương pháp kiểm cảm biến."),
        ("Đưa sang chặng sau", "Câu hỏi nghiên cứu, và lý do phải có đáp án vật lý.")]),
    ("AGC 2024", "dữ liệu công khai, Hà Lan · 26/9–20/11/2024", "#167c75", [
        ("Là gì", "Cuộc thi nhà kính tự động: cà chua lùn trong chậu, số đo mỗi 5 phút, mỗi khoang 3 đầu dò, có nhật ký tưới. Hai đội tự lắp cân: 1.037 giờ quyết định có nhãn."),
        ("Vì sao dùng", "Nó có thứ TTU vòng 1 thiếu: cân. Cùng kiểu bài toán (chậu, đầu dò, tưới)."),
        ("Giới hạn", "AGC không định nghĩa “thiếu nước”: nhãn là của ta, ngưỡng 25 g tạm thời. Đội Trigger tưới theo chính cái cân đó. 4 ngày gần như không tưới chứa 21% nhãn thiếu nước."),
        ("Đã làm", "Toàn bộ việc phát triển và thử phương pháp: 37 vòng trên ngày chẵn, một lần kiểm định đăng ký trước trên ngày lẻ, 32 pilot. Kiểm toán dữ liệu: chỉ một khoang (Trigger) có đầu dò đi theo chậu trên cân."),
        ("Đưa sang chặng sau", "Thiết kế vòng tư vấn, ba giả thuyết H1–H3, và bài học lắp đặt.")]),
    ("TTU vòng 2", "vụ tới, dự kiến đầu 2027 · xác nhận", "#2a968c", [
        ("Là gì", "Lắp lại nhà màng theo bài học từ AGC: cân và đầu dò trên cùng một chậu (3 chậu, một chậu kín không cây); phép nhận cảm biến trong 5 ngày đầu; cân tay 2 lần mỗi ngày ở các chậu khác; ngưỡng nhãn chốt với người hướng dẫn nông học; có ngày để khô theo kế hoạch."),
        ("Vai trò", "Dữ liệu mới, thu sau khi đã đăng ký giả thuyết. Chỉ chấm một lần."),
        ("Sẽ làm", "Chạy mọi nhánh (lịch tưới của trại, luật, láng giềng, mô hình, agent LLM, có và không hỏi người) với 3 seed, cộng bàn thử mâu thuẫn nhân tạo."),
        ("Đưa sang chặng sau", "Vòng tư vấn đã được xác nhận hay bác bỏ, cho bài P1.")]),
    ("TTU vòng 3", "2028 · có người vận hành · cần duyệt đạo đức", "#56aea1", [
        ("Là gì", "Tư vấn trực tiếp cho hai người vận hành nhà màng trong ít nhất một vụ. Hệ chỉ khuyên, người quyết."),
        ("Ghi lại", "Mỗi lời khuyên, bằng chứng được cho xem, người nhận / sửa / bác, thời gian trả lời, lý do."),
        ("Sẽ làm", "Đo giá thật của một câu hỏi; khi nào và vì sao người bác lời khuyên; sau đó ai đúng (so với cân); lời giải thích do LLM viết có đổi gì không."),
        ("Đưa sang chặng sau", "RT2 (bài P2, P3); rồi RT3: mùa khác, site khác, phần cứng biên.")]),
]


def wrap(s, n):
    out, cur = [], ""
    for w in s.split():
        if len(cur) + len(w) + 1 > n and cur:
            out.append(cur); cur = w
        else:
            cur = (cur + " " + w).strip()
    return out + [cur]


ys = yb + 78
o.append(f'<text x="40" y="{ys}" font-size="21" font-weight="bold" fill="{INK}">{E("Dữ liệu: bốn chặng, mỗi chặng dựa vào chặng trước")}</text>')
o.append(f'<text x="40" y="{ys + 22}" font-size="14" fill="{MUTE}">{E("Quy tắc xuyên suốt: dữ liệu dùng để nghĩ ra giả thuyết thì không dùng để kiểm giả thuyết đó.")}</text>')
BW, BG2, BH, X0 = 352, 24, 400, 40
for i, (name, sub, col, rows) in enumerate(STAGES):
    x = X0 + i * (BW + BG2)
    yy = ys + 40
    o.append(f'<rect x="{x}" y="{yy}" width="{BW}" height="{BH}" rx="10" fill="#ffffff" stroke="#d9dee4" stroke-width="1.2"/>')
    o.append(f'<rect x="{x}" y="{yy}" width="{BW}" height="46" rx="10" fill="{col}"/><rect x="{x}" y="{yy + 30}" width="{BW}" height="16" fill="{col}"/>')
    o.append(f'<text x="{x + 14}" y="{yy + 21}" font-size="17" font-weight="bold" fill="#ffffff">{E(name)}</text>')
    o.append(f'<text x="{x + 14}" y="{yy + 38}" font-size="11.5" fill="#e6f2f0">{E(sub)}</text>')
    ty = yy + 66
    for lab, txt in rows:
        o.append(f'<text x="{x + 14}" y="{ty}" font-size="11" font-weight="bold" fill="{col}" letter-spacing="0.6">{E(lab.upper())}</text>')
        ty += 15
        for ln in wrap(txt, 56):
            o.append(f'<text x="{x + 14}" y="{ty}" font-size="12.2" fill="{INK}">{E(ln)}</text>')
            ty += 15.5
        ty += 7
    if i < len(STAGES) - 1:
        ax = x + BW + 3
        o.append(f'<line x1="{ax}" y1="{yy + 23}" x2="{ax + BG2 - 10}" y2="{yy + 23}" stroke="{MUTE}" stroke-width="2.5"/>')
        o.append(f'<polygon points="{ax + BG2 - 4},{yy + 23} {ax + BG2 - 13},{yy + 17} {ax + BG2 - 13},{yy + 29}" fill="{MUTE}"/>')
o.append("</svg>")
Path(__file__).resolve().parents[2].joinpath("writing/figures/research-funnel.svg").write_text("\n".join(o))
print("ok", H)
