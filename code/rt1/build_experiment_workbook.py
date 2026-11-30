"""Build results/rt1/rt1-experiments.xlsx: every experiment of RT1 as one row - the software practice, its farm
translation, the control, the result, the decision, the number of LLM calls and the spend.

Sources (nothing is typed in by hand except the short Vietnamese summaries in CURATED below):
  - writing/reports/rt1-optimization-log.md  -> sheet "Nhat ky day du" (parsed by parse_log.py)
  - data/agc2024/**/calls*.jsonl, results.jsonl -> sheet "Lan goi LLM" (one line per call in the logs)
Usage: python build_experiment_workbook.py
"""
import collections
import json
import re
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

sys.path.insert(0, str(Path(__file__).parent))
import parse_log as PL  # noqa: E402
import writeups as WU  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "agc2024"
OUT = ROOT / "results" / "rt1" / "rt1-experiments.xlsx"

G = {"A": "A. Mốc nền và bộ quyết định", "B": "B. Hiệu chỉnh và hỏi người", "C": "C. Quy trình sprint (kế hoạch, tiêu chí, retrospective, spec)",
     "D": "D. Kiểm thử và kiểm toán", "E": "E. Độc lập giữa các bên", "F": "F. Dữ liệu, cảm biến và nhãn", "G": "G. Nhãn thưa và truy hồi", "H": "H. So với bài đã công bố"}
# id: (group, software practice, farm translation, control, main result, decision, note, kind of evidence)
X, PRE = "thăm dò", "đăng ký trước"
CURATED = {
 "Iter 1": ("A", "Đặt mốc nền trước khi tối ưu", "So agent SYS với luật và mô hình nhỏ trên cùng các giờ", "Hai luật tay, logistic, k-NN, gradient boosting (GB)", "Chi phí d=0.2: GB + hỏi người 0.235; GB 0.285; SYS 0.312", "Mốc nền", "SYS thắng hai luật, thua mô hình nhỏ", X),
 "Iter 2": ("B", "Chuyển cấp (escalation) cho chuyên gia", "Thay người bằng một LLM mạnh hơn ở các giờ khó", "Hỏi người (giả lập luôn đúng): 0.235", "Chuyên gia AI sai 0.438 trong vùng khó (GB 0.419); chi phí 0.280–0.290", "Loại", "", X),
 "Iter 3": ("A", "Cho agent dùng công cụ (tool use)", "Agent được xem xác suất của mô hình học máy", "SYS 0.312", "0.328; bỏ sót tăng 0.20 → 0.29", "Loại", "", X),
 "Iter 4": ("A", "Bộ điều phối (orchestrator)", "Mô hình quyết khi chắc; agent chỉ xử lý vùng giữa", "SYS 0.312", "0.261; bỏ sót 0.20 → 0.31", "Không nâng cấp", "Chi phí tốt hơn nhưng vượt ngưỡng bỏ sót", X),
 "Iter 5": ("A", "Phân tích lỗi rồi bổ sung ngữ cảnh", "Cho agent biết tỉ lệ nền theo khoang và theo giờ", "SYS 0.312", "0.329; bỏ sót +0.12", "Loại", "", X),
 "Iter 6": ("B", "Hiệu chỉnh ngoài mô hình (post-hoc calibration)", "Hồi quy logistic online trên đầu ra của agent và của mô hình", "SYS thô 0.306; GB + hỏi người 0.238", "Hiệu chỉnh agent + mô hình, có hỏi: 0.213", "Giữ", "Ứng viên tốt nhất; về sau được xác nhận", X),
 "Iter 7": ("D", "Kiểm định thống kê và phân tích độ nhạy", "Bootstrap theo khối ngày; đổi tỉ lệ giá bỏ sót : tưới thừa", "—", "Agent, mô hình và ghép hai bên không tách được nhau; SYS thô tệ hơn ở mọi tỉ lệ giá", "Phân tích", "", X),
 "Iter 8": ("A", "Thử lại sau (retry)", "Chờ 15–30 phút rồi xem lại ở giờ khó", "Quyết ngay: lỗi 0.419 trong vùng khó", "Sau 15 phút 0.438; sau 30 phút 0.486; chi phí 0.246–0.271 so với 0.235", "Loại", "", X),
 "Iter 9": ("B", "Phân tích giá trị thông tin", "Một phép kiểm nhanh độc lập phải đúng bao nhiêu thì đáng", "Không hỏi 0.285; người quyết 0.178", "Kiểm nhanh giá 0.05: đúng 90% → 0.150; đúng 70% → 0.262", "Phân tích", "", X),
 "Iter 10": ("A", "Hồ sơ cấu hình theo đơn vị (profile)", "Hồ sơ cách tưới của từng đội đưa vào prompt", "SYS 0.312", "0.297; −0.015 [−0.048, +0.019]", "Không nâng cấp", "Khoảng tin cậy chứa 0", X),
 "Iter 11": ("B", "Profile + hiệu chỉnh", "Hồ sơ đội cộng hiệu chỉnh ngoài LLM", "Iter 6 (0.213)", "Không hơn Iter 6", "Loại", "", X),
 "Iter 12": ("D", "Tài liệu hoá (bảng ablation)", "Bảng tóm tắt từng thành phần đã thử", "—", "Không chạy thí nghiệm", "Ghi chép", "", X),
 "Iter 13": ("B", "Tinh chỉnh tham số vận hành online", "Độ rộng vùng hỏi chọn lại mỗi ngày theo giá câu hỏi", "Vùng cố định 0.35–0.65: 0.216", "d=0.2: 0.169 (hỏi 55%); d=0.35: không lợi", "Giữ", "", X),
 "Extended test": ("B", "Kiểm thử trên dữ liệu để riêng (holdout)", "Chấm lần đầu trên ngày lẻ, hai agent chính (Mistral, Qwen)", "SYS thô 0.335 (Mistral), 0.374 (Qwen)", "Hiệu chỉnh + hỏi: 0.168–0.184 (Mistral); 0.184–0.204 (Qwen)", "Xác nhận", "Lần chấm ngày lẻ đầu tiên", X),
 "Iter 14": ("C", "Policy as code + CI", "Agent viết luật tưới thành code; bộ kiểm tự động chấm và gác cổng phát hành", "Mô hình học máy: AUROC 0.794, chi phí 0.204", "Luật của agent: AUROC 0.735–0.736; chi phí 0.178–0.188", "Loại", "Giữ làm biến thể rẻ, đọc được", X),
 "Iter 15": ("C", "Code review + cổng trên dữ liệu để riêng", "Agent thứ hai duyệt luật; cổng chấm trên ngày tác giả chưa thấy", "Iter 14", "AUROC 0.70–0.74 so với 0.79 của mô hình", "Loại", "", X),
 "Iter 16": ("C", "Agent thiết kế, code ước lượng (feature CI)", "Agent đề xuất đặc trưng; code khớp số; cổng phát hành", "Mô hình không có đặc trưng của agent", "Tốt nhất 0.165; không tách khỏi 0.169", "Không nâng cấp", "Iter 35 hạ cấp tiếp", X),
 "Iter 17": ("C", "Luồng agentic đầy đủ (gọi công cụ theo nhu cầu)", "Agent tự truy vấn dữ liệu, chạy luật, chạy mô hình", "SYS: AUROC 0.774, chi phí 0.181", "AUROC 0.707; chi phí 0.206", "Loại", "", X),
 "Iter 18": ("C", "Lập kế hoạch trước (plan first)", "Kế hoạch buổi sáng cho từng giờ; lệch kế hoạch thì kiểm", "Bảng trung vị theo giờ, không agent: AUROC 0.766", "Kế hoạch của agent: AUROC 0.751–0.774", "Loại", "", X),
 "Iter 19": ("C", "Retrospective hằng ngày lưu thành bộ nhớ", "Bài học cuối ngày đưa vào kế hoạch hôm sau", "Kế hoạch không có retrospective: Brier 0.225", "Brier 0.224; −0.0008 [−0.0030, +0.0006]", "Loại", "", X),
 "Iter 20": ("C", "Tiêu chí chấp nhận (AC) + luồng thực thi riêng", "Mỗi giờ một tiêu chí kiểm được bằng code; đạt thì theo kế hoạch, không đạt thì gọi agent", "SYS 0.325; tiêu chí thống kê không agent 0.336", "Kế hoạch giải quyết 30–41% số giờ; cả luồng 0.305–0.316", "Không nâng cấp", "Không có khoảng tin cậy", X),
 "Iter 21": ("C", "Sprint planning theo nhóm", "Ba vai agent (nhà nông học → kỹ sư → QA) lập kế hoạch ngày", "Một agent lập kế hoạch: lỗi 0.235 trên giờ giải quyết", "Nhóm: giải quyết 41–52% số giờ nhưng sai 0.351; cả luồng 0.355 so với 0.305", "Loại", "", X),
 "Iter 22": ("C", "Definition of Done (cổng phát hành)", "Tiêu chí chỉ được dùng nếu trong quá khứ đạt ≥ 3 lần và đúng ≥ 85%", "Không cổng: lỗi 0.24–0.35 trên giờ giải quyết", "Có cổng: 0.13–0.23; độ phủ 30–52% → 12–16%", "Giữ một phần", "Iter 26–27 cho thấy lợi ích là hiệu ứng tỉ lệ nền", X),
 "Iter 23": ("C", "Agent thực thi biết kế hoạch", "Ghi chú kế hoạch và tiêu chí nào trượt đưa vào prompt mỗi giờ", "SYS 0.181; Iter 13: 0.169", "0.185; ghép mô hình 0.178 (+0.008 [−0.011, +0.026])", "Loại", "", X),
 "Iter 24": ("C", "Sprint review bằng code: backlog có thành tích", "Tiêu chí tích luỹ qua các ngày, kèm thành tích đúng sai", "SYS mọi giờ 0.325", "Mistral 0.281; −0.044 [−0.071, −0.019]", "Sửa kết luận", "Ban đầu giữ; rút lại sau Iter 26–27", X),
 "Iter 25": ("C", "Backlog trong hệ đã hiệu chỉnh", "Ghép backlog vào chỉ số chi phí chính", "Iter 13: 0.169", "Không thêm gì ở d=0.2", "Không nâng cấp", "", X),
 "Iter 26": ("D", "Kiểm toán bằng placebo và kiểm thử đột biến (mutation)", "Xáo nhãn trong thành tích của tiêu chí; đổi hằng số trong tiêu chí", "Cổng gốc −0.044", "Nhãn xáo: −0.033 [−0.048, −0.017]", "Sửa kết luận", "Lợi ích của cổng chủ yếu là hiệu ứng tỉ lệ nền", X),
 "Iter 27": ("D", "Đối chứng không dùng agent; đánh giá tiến dần", "Thay tiêu chí của agent bằng đa số theo giờ", "Backlog của agent 0.281", "Không agent: 0.285", "Sửa kết luận", "Tiêu chí do agent viết không thêm gì", X),
 "Iter 28": ("D", "Kiểm độ ổn định theo seed; lấy nhiều mẫu rồi chọn", "SYS seed 1–3; nhiều bản kế hoạch; bỏ đầu dò", "—", "Chi phí 0.312 / 0.318 / 0.311; 22% ca đổi kết quả giữa các seed; bỏ đầu dò 0.339", "Phân tích", "Lấy nhiều mẫu kế hoạch: loại", X),
 "Iter 29": ("D", "Kiểm rò rỉ prompt; kiểm toán quyết định hỏi người", "Prompt có lộ nhãn không; nếu người chỉ đúng q% thì sao", "Không hỏi 0.290", "Người đúng 100%: 0.169; 90%: 0.236; 80%: 0.282. 42% câu hỏi rơi vào ca hệ sẽ sai", "Giữ", "Giới hạn của kết quả hỏi người", X),
 "Iter 30": ("B", "Kanban: giới hạn việc đang làm (WIP)", "Người vận hành chỉ nhận K câu hỏi mỗi ngày; giữ suất cho giờ kém chắc nhất", "K=2: tới trước 0.261; ngẫu nhiên 0.284; không hỏi 0.287", "K=2, giữ suất: 0.244", "Giữ", "Được xác nhận ở H5", X),
 "Iter 31": ("C", "Sprint ngắn hơn; ngân sách lỗi", "Lập lại kế hoạch lúc 12h; ngưỡng theo ngân sách giờ khô bị bỏ sót", "Kế hoạch sáng 0.327 (Mistral), 0.319 (Qwen); không agent 0.307", "Kế hoạch trưa 0.323 (Mistral), 0.335 (Qwen)", "Loại", "Ngân sách lỗi giữ làm cách báo cáo", X),
 "Iter 32": ("F", "Gộp nguồn sự thật (merge)", "Gộp bản ghi của hai đội; mô hình theo giai đoạn cây", "Chỉ dữ liệu của mình: 0.286", "Gộp thô 0.311 (+0.025 [−0.018, …])", "Loại", "", X),
 "Iter 33": ("C", "Kiểm tuân thủ kế hoạch", "Agent có làm theo ghi chú kế hoạch không", "Không ghi chú: đồng ý 68.4%", "Có ghi chú: 77.2% (khi tiêu chí đạt)", "Phân tích", "Giải thích kết quả trống của Iter 23", X),
 "Iter 34": ("E", "Giao diện cho agent; thiết kế truy hồi; agent đơn bằng chứng", "Gói bằng chứng rút gọn; bộ nhớ lọc theo ngày hoặc 16 ca; agent chỉ thấy một đường bằng chứng", "SYS ba seed 0.311–0.318", "Rút gọn 0.342; bộ nhớ 0.302–0.305", "Giữ một phần", "Rút gọn: loại; bộ nhớ: chưa xác lập", X),
 "Iter 35": ("D", "Đối chứng đặc trưng ngẫu nhiên", "Thay đặc trưng của agent bằng đặc trưng ngẫu nhiên qua cùng cổng", "Ngẫu nhiên: 0.261–0.298", "Đặc trưng của agent: 0.279–0.290", "Sửa kết luận", "Hạ cấp Iter 16", X),
 "Iter 36": ("F", "Dịch giữa hai nguồn sự thật", "Agent viết phép quy đổi giữa cách tưới của hai đội", "Chỉ dữ liệu của mình", "Mọi phép dịch +0.015 đến +0.028 (tệ hơn)", "Loại", "", X),
 "Iter 37": ("C", "Spec-driven development", "Đặc tả vụ mùa → kế hoạch ngày (Gemini)", "Không spec 0.288; tài liệu giả 0.290; không agent 0.285", "Có spec: 0.301", "Loại", "", X),
 "VALIDATION": ("B", "Đăng ký trước, chấm một lần", "Bảy giả thuyết H1–H7 trên ngày lẻ", "SYS thô 0.335", "H1: 0.168, −0.167 [−0.234, −0.103]. H2–H5 đạt; H6 một phần; H7 không đạt", "Xác nhận", "Gộp cả Agrifusion", PRE),
 "Iter 37b": ("C", "Spec-driven development, nhánh Mistral", "Như Iter 37, với Mistral", "Không agent 0.285", "Có spec: 0.279", "Loại", "Không qua được cổng tỉ lệ nền", X),
 "Pilot D1": ("D", "Kiểm thử biến hình (metamorphic)", "Đổi số đo theo hướng đã biết; đếm lần agent vi phạm", "Mức tự tin của agent", "Vi phạm 17% / 17% / 42%; không báo trước được lỗi", "Loại", "", X),
 "Pilot D13": ("A", "Ràng buộc bất biến", "Ép mô hình đơn điệu theo vật lý", "Mô hình không ràng buộc 0.279", "0.294–0.309", "Loại", "", X),
 "Pilot D7": ("B", "Giá trị của từng thông tin thêm", "Kênh nào đáng hỏi thêm", "Cả ba kênh", "Chỉ đầu dò ≈ cả ba kênh", "Loại", "", X),
 "VALIDATION ACROSS MODELS": ("E", "Lặp lại với nhiều nhà cung cấp", "Sáu LLM làm agent chính, ngày lẻ", "Mô hình học máy: đúng 0.737", "Hiệu chỉnh giúp 6/6; agent thêm cho mô hình 0/6; độ chính xác thô 0.59–0.66", "Xác nhận", "Lặp lại, không phải dữ liệu mới", PRE),
 "Pilot D10": ("E", "Đa dạng N phiên bản", "Sáu LLM có sai ở cùng giờ không", "Nếu độc lập: 0.2%", "Cùng sai 15.5%; P(sai | bên kia sai) 0.75 so với nền 0.35", "Giữ", "Phát hiện", X),
 "Pilot D9": ("D", "Bơm lỗi; cờ trạng thái bắt buộc", "Đầu dò đứng, lệch; nhật ký tưới đứng", "Phép kiểm bằng code: bắt lỗi đứng 100%", "Agent nhận ra 1–18%", "Giữ", "Giữ phép kiểm bằng code", X),
 "Pilot D8": ("D", "Chọn ca kiểm thử chủ động", "Cân giờ nào để biết tỉ lệ sai của hệ", "Ngẫu nhiên: 40 lần cân ≈ ±0.05", "Chọn theo mô hình thay thế: tệ hơn ngẫu nhiên", "Loại", "", X),
 "Pilot D14": ("F", "Tính hợp lệ của phép đo (oracle)", "Nhãn có học được ngoài giờ trong ngày không", "Mốc đoán theo giờ", "Trigger: có, ở mọi ngưỡng; Agrifusion: không", "Giữ", "", X),
 "Pilot D15": ("F", "Đọc kết quả theo từng đơn vị", "Các so sánh chính, tách theo khoang", "Trigger: mốc 0.364 / 0.374; mô hình 0.257 / 0.290", "Trigger: SYS 0.229 / 0.243", "Giữ", "Sửa cách đọc kết quả gộp", X),
 "Pilot D16": ("A", "Đổi mô hình chính", "Gemini làm agent chính trên Trigger", "SYS (Mistral) 0.215", "0.219–0.233", "Loại", "", X),
 "Pilot D17": ("A", "Chuẩn hoá đầu vào", "Gộp ba đầu dò thành trung bình / thấp / cao", "SYS ba seed 0.229", "0.244; +0.015 [−0.004, +0.032]", "Loại", "", X),
 "Pilot D4": ("B", "Hỏi lại khi các mẫu bất đồng", "Hỏi người khi ba lần chạy cho kết quả khác nhau", "Ngẫu nhiên 0.222; hiệu chỉnh 0.175; xác suất agent tự nói 0.251", "0.188", "Giữ một phần", "Giữ phát hiện, loại cơ chế (tốn gấp 3 lần gọi)", X),
 "Pilot D11": ("D", "Phát hiện suy giảm (change-point)", "Bắt cảm biến trôi từ chuỗi số đo", "Dải ±3 sd: bắt 55% bước 2 sd", "41%; trễ 2–3 ngày", "Loại", "", X),
 "Pilot D2": ("D", "Phát hiện kiểm thử chập chờn (flaky)", "Quyết định có lật khi thêm nhiễu cảm biến không", "Biên |p − 0.5|: 0.211", "0.213–0.230", "Loại", "Giữ làm chỉ số độ bền", X),
 "Pilot D3": ("B", "Ngân sách lỗi, cảnh báo cháy nhanh (SRE)", "Lỗi mấy ngày gần đây tăng thì nới vùng hỏi", "Vùng cố định: 0.1692", "0/18 cấu hình thắng; tương quan lỗi giữa hai ngày −0.01", "Loại", "", X),
 "Pilot D12": ("D", "Quy lỗi theo chặng", "Lỗi thuộc bằng chứng, xử lý mâu thuẫn, hay bộ quyết định", "“Luôn đổ cho cảm biến”", "63–70% lỗi agent ở giờ cả hai đường sai; agent sai 0.06 khi cả hai đúng", "Giữ", "Bảng chẩn đoán", X),
 "Pilot D6": ("D", "Postmortem → kiểm thử hồi quy", "Ca sai lớn thành ca bắt buộc phải qua", "Trọng số ngẫu nhiên 0.235; phát hành hằng ngày 0.285", "Trọng số ca sai 0.231; cổng phát hành 0.301", "Loại", "", X),
 "Pilot D18": ("E", "Giải xung đột theo lịch sử bên thắng", "Hai đường bằng chứng mâu thuẫn: theo bên từng đúng", "Agent 0.435", "0.48–0.52; chỉ có 23 giờ", "Loại", "", X),
 "Pilot D19": ("D", "Bơm lỗi tạo mâu thuẫn", "Làm lệch đầu dò trên giờ hai đường đang đồng thuận", "Cùng giờ, không lỗi: 0.194", "0.419; hỏi người 5.5% → 1.8%", "Giữ", "Bàn thử 217 ca", X),
 "Pilot D20": ("B", "Chuyển cấp theo luật viết bằng code", "Hỏi khi hai đường mâu thuẫn hoặc agent khác mô hình", "Không hỏi 0.215", "0.166 (hỏi 26%); ở d=0.35 không lợi", "Sửa kết luận", "D21 cho thấy không hơn dải hiệu chỉnh", X),
 "Pilot D21": ("B", "So hai chính sách dưới lỗi bơm", "Dải hiệu chỉnh so với luật code, 0 / 10 / 30% giờ có lỗi", "Luật code 0.172 / 0.175 / 0.180", "Dải hiệu chỉnh 0.154 / 0.163 / 0.179", "Giữ", "Giữ dải hiệu chỉnh", X),
 "Pilot D22": ("F", "Kiểm toán code: rò rỉ tương lai, khoảng giá trị", "Tham chiếu đầu dò dùng cả ngày sau; chỉ số có hợp lệ không", "Bản chạy gốc", "Trigger không đổi (0.215 → 0.227); chỉ số Agrifusion suy biến ở 10% số giờ", "Giữ", "Sửa pipeline", X),
 "Pilot D23": ("F", "Sửa lỗi rồi kiểm lại", "Chỉ số đầu dò mới: chỉ dùng quá khứ, bỏ đầu dò yếu", "Mốc đoán theo giờ 0.363 (Agrifusion)", "Agrifusion vẫn 0.392–0.500", "Giữ", "Giữ chỉ số mới; lỗi chỉ số không phải nguyên nhân", X),
 "Pilot D24": ("F", "Definition of Ready: kiểm thử chấp nhận cho nguồn dữ liệu", "Nhận từng đầu dò trong 5 ngày đầu", "Giá trị về sau của từng đầu dò", "Tương quan với cân: Trigger 0.91–0.92; Agrifusion 0.13–0.36", "Giữ", "", X),
 "Pilot D25": ("F", "Kiểm thử chấp nhận trên nhiều đơn vị", "Phép kiểm không cần cân trên 5 khoang", "Trigger và Agrifusion (đã biết đáp án)", "9/15 đầu dò đạt; 2/5 khoang đạt cả ba", "Giữ một phần", "Giữ cổng đầu; không nhận phép thay thế cho cân", X),
 "Pilot D26": ("A", "Mốc nền sạch, ba seed", "SYS trên Trigger với chỉ số đã sửa", "Mô hình 0.235; mốc 0.344", "SYS 0.231 (0.227 / 0.231 / 0.235)", "Mốc nền", "", X),
 "Pilot D27": ("A", "Ablation: bỏ từng thành phần", "Bỏ ngưỡng công cụ; bỏ bộ nhớ ca cũ", "SYS đầy đủ 0.231", "Chỉ bộ nhớ 0.227; chỉ công cụ 0.291; không gì từ cân 0.300", "Sửa kết luận", "Rút câu “khởi động nguội”", X),
 "Pilot D28": ("A", "Đối chứng tối giản, không LLM", "Bỏ phiếu láng giềng trên chính bộ nhớ của agent", "Agent 0.227", "k=4: 0.231; k=8: 0.235; k=16: 0.287", "Giữ", "LLM không thêm gì cho quyết định", X),
 "Pilot D29": ("G", "Ngân sách dữ liệu có nhãn", "Mỗi ngày chỉ cân m giờ", "Cân mọi giờ: 0.231", "m = 0.25 / 1 / 2 / 3 / 5: 0.424 / 0.305 / 0.279 / 0.260 / 0.245", "Giữ", "", X),
 "Pilot D30": ("G", "Giá trị mặc định rồi học dần", "Quyết định không-nhãn của agent tính như 2 phiếu thêm", "Bỏ phiếu một mình 0.424 / 0.305 / 0.260 / 0.231", "0.305 / 0.285 / 0.256 / 0.211 (m = 0.25 / 1 / 3 / mọi giờ)", "Giữ", "Quy tắc không hối tiếc; placebo cho kết quả gần bằng từ m = 2", X),
 "Pilot D31": ("G", "Kiểm lại một kết quả đẹp", "0.211 có phải do dịch ngưỡng không", "Ngưỡng 0.5: k-NN 0.235; mô hình 0.235", "Ngưỡng thấp: k-NN 0.211; mô hình 0.202", "Sửa kết luận", "0.211 là hiệu ứng ngưỡng", X),
 "Pilot D32": ("A", "Đối chứng không nhãn", "Agent không nhãn so với luật không nhãn", "Luật chỉ số < 0.5: 0.283", "Agent không nhãn, ba seed: 0.289", "Sửa kết luận", "Agent không hơn một luật một dòng", X),
 "Pilot D33": ("G", "Chọn kiểm thử (test selection)", "Nên cân vào giờ nào", "Ngẫu nhiên 0.302 / 0.277 / 0.262 (m = 1 / 2 / 3)", "Giờ cố định 0.287 / 0.247 / 0.259; phân vân thì cân ngay 0.413", "Giữ một phần", "Loại chọn giờ thông minh; giữ giờ cố định", X),
 "Pilot D34": ("F", "Đọc tài liệu gốc để kiểm giả định", "Nhãn từ cân có phải đáp án của AGC không", "Bảng nền trên mọi giờ", "Nhãn do mình đặt; bỏ 4 ngày ít tưới: −0.056 đến −0.061, khoảng chứa 0", "Sửa kết luận", "", X),
 "Pilot D35": ("F", "Đối chiếu dữ liệu với tài liệu", "Kênh phút tưới có đúng là nước vào chậu trên cân không", "Số trong bài báo", "Kênh × 20 mL = 1.6–2.3 lần số trong bài; 34% lần tưới làm cân tăng ≥ 8 g", "Giữ", "Ghi làm giới hạn", X),
 "External benchmark E1": ("H", "Benchmark đã công bố, giao thức chốt trước", "Chạy hệ của mình trên dữ liệu của An và cộng sự (2026)", "Bài báo: đúng 0.7258; chi phí 0.2565 (d=0.35)", "Của mình: 0.5806; 0.3145", "Thua", "Một lần thử, đã chốt trước", "chốt trước"),
 "Pilot D36": ("A", "Mốc từ thực hành chuyên nghiệp", "Luật tổng bức xạ của nhà kính thương mại", "Mốc đoán theo giờ 0.344", "0.538; kèm điều kiện khoảng cách tưới: 0.336", "Loại", "Loại cho nhãn này; nhãn lệch với thực hành", X),
 "Pilot D37": ("G", "Đường cong khởi động (warm-up)", "Chỉ cho bộ quyết định n ngày dữ liệu cân gần nhất, cùng giờ kiểm", "Luật không nhãn 0.305", "1 ngày 0.293; 2 ngày 0.213; 3 ngày 0.178; cả mùa 0.241", "Giữ", "Sổ nên giữ 1–3 tuần; tuần đầu dải hỏi hỏi mọi giờ", X),
 "Pilot D38": ("B", "Thuật toán kinh điển cho lớp hỏi người", "Hedge, trung bình, luật Chow, conformal, learning to defer trên cùng bốn con số", "Của mình 0.154 / 0.189 (d=0.2 / 0.35)", "Luật Chow 0.156 / 0.189; Hedge 0.184–0.196; trung bình 0.193", "Giữ", "Dải hỏi không phải đóng góp; hiệu chỉnh logistic là chỗ tạo khác biệt", X),
 "Pilot D39": ("H", "Phương pháp đã công bố, chạy trên dữ liệu của mình", "Cổng mâu thuẫn của An và cộng sự (2026), chuyển sang Trigger", "Của mình 0.154 / 0.189", "Của họ 0.186 / 0.241; +0.032 [+0.001, +0.064]", "Giữ", "Bản chuyển do mình viết, không phải code nguyên văn", X),
 "Pilot D41": ("F", "Phân tích độ nhạy của nhãn", "Đổi ngưỡng nhãn 15–35 g, chấm lại mọi bộ quyết định", "Ngưỡng 25 g", "k-NN hơn đoán theo giờ ở 22–35 g; framework chi phí 0.14–0.20 ở mọi ngưỡng", "Giữ", "SYS chỉ được chấm lại (bộ nhớ theo 25 g)", X),
 "Pilot D42": ("F", "Gỡ thiên lệch của phép thử độ nhạy", "Chạy lại SYS với nhãn ở từng ngưỡng; framework có và không có SYS", "D41", "SYS chạy lại sai 0.22–0.26; framework như nhau có hay không có SYS (±0.012)", "Giữ", "2.40 USD", X),
 "Pilot D43": ("G", "Đường cong khởi động theo từng ngày", "1 đến 21 ngày dữ liệu cân, cùng giờ kiểm", "Luật không nhãn 0.305", "Hơn rõ từ ngày 3 ở mọi ngày đến 21; ổn định từ ngày 6, ít lỗi hơn 34–38%", "Giữ", "Tuần đầu mô hình quá tự tin, hỏi người quá ít", X),
 "Pilot D40": ("A", "Mốc nông học chuẩn", "Cân bằng nước FAO-56 của chậu, hiệu chỉnh trên cân", "Mốc đoán theo giờ 0.344", "0.344; ET từ lần tưới trước hoặc lâu không tưới: 0.271", "Loại", "Mô hình giải thích 4% thay đổi trọng lượng theo giờ", X),
}
SPEND_OVERRIDE = {"VALIDATION": 2.22, "Iter 37b": 0.05}


def spend_of(r):
    if r["id"] in SPEND_OVERRIDE:
        return SPEND_OVERRIDE[r["id"]]
    txt = next((v for k, v in r.items() if k.lower().startswith("spend")), "")
    m = re.search(r"([0-9]+(?:\.[0-9]+)?) USD", txt)
    return float(m.group(1)) if m else 0.0


def field(r, *names):
    out = [v for k, v in r.items() if any(k.lower().startswith(n.lower()) for n in names)]
    return "\n".join(out)


# ---------------------------------------------------------------- LLM call logs
def owner(rel, cfg):
    f = rel.split("/")
    top = f[0]
    if top in ("rt1", "rt1_v2", "rt1_spec", "rt1_studio", "rt1_pipeline", "rt1_real"):
        return "Trước vòng lặp (pilot 25–26/11)"
    if top == "rt1_system":
        return "Iter 1"
    if top == "rt1_ext":
        return "Extended test"
    sub = f[1] if len(f) > 2 else ""
    if sub == "":
        m = {"expert": "Iter 2", "SYS + model tool": "Iter 3", "SYS + base rate": "Iter 5", "SYS + team profile": "Iter 10", "SYS seed2": "Iter 28", "SYS seed3": "Iter 28",
             "SYS - probes": "Iter 28", "SYS compact": "Iter 34", "SYS mem datefilter": "Iter 34", "SYS mem k16 self": "Iter 34"}
        return m.get(cfg, "Iter 2–13 (khác)")
    m = {"agentic": "Iter 17", "policy_ci": "Iter 14", "policy_ci_hb": "Iter 15", "policy_ci_hbrev": "Iter 15", "feature_ci": "Iter 16", "morning_plan": "Iter 18",
         "morning_plan_retro": "Iter 19", "plan_exec": "Iter 20", "plan_team": "Iter 21", "exec_agent": "Iter 23", "plan_samples": "Iter 28", "plan_midday": "Iter 31",
         "views": "Iter 34", "translate_sot": "Iter 36", "validation": "VALIDATION", "validation_models": "VALIDATION ACROSS MODELS", "metamorphic": "Pilot D1",
         "fault_injection": "Pilot D9", "trigger_gemini": "Pilot D16", "trigger_agg": "Pilot D17", "created_conflicts": "Pilot D19", "tau_sys_rerun": "Pilot D42"}
    if sub == "spec_layer":
        return "Iter 37" if "gemini" in rel else "Iter 37b"
    if sub == "past_refs":
        return "Pilot D26" if "seed" in cfg else "Pilot D22"
    if sub == "cold_start":
        return "Pilot D32" if "seed" in cfg else "Pilot D27"
    return m.get(sub, "(chưa gán)")


def call_rows():
    rows = []
    for f in sorted(DATA.rglob("*.jsonl")):
        rel = str(f.relative_to(DATA))
        if "prompts" in rel or rel.startswith("raw/") or rel.endswith("cases.jsonl"):
            continue
        agg = collections.OrderedDict()
        per_case_keys = any(s in rel for s in ("agentic", "fault_injection", "metamorphic"))
        for line in open(f):
            try:
                r = json.loads(line)
            except Exception:  # noqa: BLE001
                continue
            k = str(r.get("key", "")).split("|")
            cfg = "(theo từng ca)" if per_case_keys else (k[1] if len(k) >= 3 else (k[0] if len(k) > 1 else "(không có khoá)"))
            a = agg.setdefault(cfg, {"n": 0, "cost": 0.0, "cases": set(), "models": set()})
            a["n"] += 1
            a["cost"] += float(r.get("cost") or 0)
            a["cases"].add(k[0])
            if r.get("model"):
                a["models"].add(str(r["model"]).replace("or:", "").split("#")[0].split("@")[0])
        has_prompts = Path(str(f) + ".prompts.jsonl").exists()
        for cfg, a in agg.items():
            rows.append([owner(rel, cfg), rel, cfg, a["n"], len(a["cases"]), round(a["cost"], 4), ", ".join(sorted(a["models"])) or "không ghi trong log (xem script)",
                         "có" if has_prompts else "không (dựng lại từ code)"])
    return rows


# ---------------------------------------------------------------- workbook
ARIAL = Font(name="Arial", size=10)
BOLD = Font(name="Arial", size=10, bold=True, color="FFFFFF")
HEAD = PatternFill("solid", fgColor="1F4E5F")
WRAP = Alignment(wrap_text=True, vertical="top")
FILL = {"Giữ": "D9EAD3", "Xác nhận": "B6D7A8", "Giữ một phần": "FFF2CC", "Không nâng cấp": "F3F3F3", "Loại": "F4CCCC", "Sửa kết luận": "FCE5CD", "Thua": "EA9999",
        "Mốc nền": "D0E0E3", "Phân tích": "EDEDED", "Ghi chép": "EDEDED"}


def sheet(wb, name, header, rows, widths, freeze="A2"):
    ws = wb.create_sheet(name)
    ws.append(header)
    for r in rows:
        ws.append(r)
    for c in range(1, len(header) + 1):
        cell = ws.cell(row=1, column=c)
        cell.font, cell.fill, cell.alignment = BOLD, HEAD, Alignment(wrap_text=True, vertical="center")
        ws.column_dimensions[get_column_letter(c)].width = widths[c - 1]
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.font, cell.alignment = ARIAL, WRAP
    ws.freeze_panes = freeze
    ws.auto_filter.ref = ws.dimensions
    ws.row_dimensions[1].height = 32
    return ws


def main():
    E = PL.entries()
    calls = call_rows()
    wb = Workbook()
    wb.remove(wb.active)

    # 1 README
    ws = wb.create_sheet("Đọc trước")
    lines = [
        ("RT1 – bảng mọi thí nghiệm: thực hành phần mềm → dịch sang nông trại → đối chứng → kết quả", True),
        ("Dữ liệu: Autonomous Greenhouse Challenge 2024 (công khai); giờ quyết định 07–17h; nhãn “thiếu nước” do nhóm tự định nghĩa từ số đo cân (ngưỡng tạm thời 25 g).", False),
        ("Sheet “Thực hành → Kết quả”: mỗi dòng một thí nghiệm. Các cột tiếng Việt là tóm tắt viết tay; số lần gọi LLM được tính bằng công thức từ sheet “Lần gọi LLM”.", False),
        ("Sheet “Nhật ký đầy đủ”: trích tự động từ writing/reports/rt1-optimization-log.md (tiếng Anh, nguyên văn): câu hỏi, thay đổi, kết quả, chi tiêu, quyết định, lưu ý.", False),
        ("Sheet “Lần gọi LLM”: đếm tự động từ các file log (mỗi dòng log là một lần gửi prompt): số lần gọi, số ca khác nhau, USD, mô hình, có lưu prompt đầy đủ hay không.", False),
        ("Sheet “Bản đồ phân xử” và “Giải phẫu agent”: hai bảng luật của framework (ai xử lý mâu thuẫn nào; mẫu thiết kế agent nào giúp, không thêm gì, gây hại).", False),
        ("Sheet “Tổng hợp”: các tổng tính bằng công thức.", False),
        ("Cách đọc con số: nếu không ghi khác, số là tỉ lệ sai hoặc chi phí (sai + d × tỉ lệ hỏi người, d = 0.2), càng thấp càng tốt; [a, b] là khoảng tin cậy 95% bootstrap theo khối ngày.", False),
        ("Loại bằng chứng: “đăng ký trước” = giả thuyết chốt trước, chấm một lần trên ngày chưa dùng; “thăm dò” = trên ngày phát triển, chỉ để sinh giả thuyết.", False),
        ("Giới hạn: một bộ dữ liệu công khai; từ Pilot D14 trở đi chỉ khoang Trigger được coi là hợp lệ; nhiều kết quả sớm gộp cả khoang Agrifusion. Xem cột “Ghi chú” và các dòng “Sửa kết luận”.", False),
        ("Chi tiêu: cột USD lấy từ dòng “Spend” của nhật ký. Tổng USD trong sheet “Lần gọi LLM” lớn hơn vì gồm cả các pilot trước vòng lặp và một số lần gọi được dùng lại (cache) giữa các thí nghiệm.", False),
        ("Dựng lại file này: python code/rt1/build_experiment_workbook.py", False),
    ]
    for i, (t, b) in enumerate(lines, 1):
        c = ws.cell(row=i, column=1, value=t)
        c.font = Font(name="Arial", size=12 if b else 10, bold=b)
        c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.column_dimensions["A"].width = 150

    # 2 curated
    n_calls = len(calls) + 1
    rows = []
    for i, r in enumerate(E, 2):
        cu = CURATED.get(r["id"])
        if cu is None:
            cu = ("?", "", "", "", "", "", "chưa có tóm tắt", "")
        rows.append([i - 1, r["id"], r["date"], G.get(cu[0], cu[0]), cu[1], cu[2], cu[3], cu[4], cu[5], cu[6], cu[7],
                     f"=SUMIFS('Lần gọi LLM'!$D$2:$D${n_calls},'Lần gọi LLM'!$A$2:$A${n_calls},B{i})", spend_of(r), r["title"]])
    hdr = ["STT", "Mã thí nghiệm", "Ngày", "Nhóm", "Thực hành phần mềm / nguồn ý tưởng", "Dịch sang nông trại", "Đối chứng (và số của đối chứng)", "Kết quả chính",
           "Quyết định", "Ghi chú", "Loại bằng chứng", "Số lần gọi LLM (số prompt gửi đi)", "USD (theo nhật ký)", "Tên trong nhật ký (tiếng Anh)"]
    ws2 = sheet(wb, "Thực hành → Kết quả", hdr, rows, [5, 16, 11, 26, 34, 44, 40, 52, 15, 36, 14, 14, 11, 50], freeze="C2")
    for row in ws2.iter_rows(min_row=2):
        d = row[8]
        if d.value in FILL:
            d.fill = PatternFill("solid", fgColor=FILL[d.value])
        row[11].number_format = "#,##0"
        row[12].number_format = "0.00"

    # 3 full log
    rows = []
    for r in E:
        rows.append([r["id"], r["date"], r["title"], field(r, "Why", "Question", "Hypothes", "Idea from", "Source", "Requested", "No hypothesis", "Block plan", "Plan for", "User directi"),
                     field(r, "Control", "Farm analogue"), field(r, "Change", "Protocol", "Second prima"), field(r, "Result", "Dev result", "Results per", "Our result", "Published numbers", "Reference ro", "What stands", "What does no", "What the paper"),
                     field(r, "Spend"), field(r, "Decision", "Verdict"), field(r, "Thinking", "What this te", "Reading the", "Consequence"), field(r, "Caveat", "Limits", "Note")])
        if not rows[-1][6] and not rows[-1][8]:
            body = r["text"].split("\n", 1)[1] if "\n" in r["text"] else ""
            rows[-1][6] = body[:6000]
    hdr = ["ID", "Date", "Title", "Question / hypothesis", "Control", "Change (what was run)", "Result", "Spend", "Decision", "What it tells us", "Caveat"]
    sheet(wb, "Nhật ký đầy đủ", hdr, [[(v[:32000] if isinstance(v, str) else v) for v in r] for r in rows], [16, 11, 40, 60, 40, 70, 90, 28, 70, 80, 60], freeze="D2")

    # 4 calls
    hdr = ["Mã thí nghiệm", "File log (dưới data/agc2024/)", "Cấu hình / nhóm trong khoá", "Số lần gọi (prompt)", "Số ca khác nhau", "USD", "Mô hình (nếu log có ghi)", "Có lưu prompt đầy đủ?"]
    ws4 = sheet(wb, "Lần gọi LLM", hdr, calls, [30, 52, 40, 14, 12, 10, 60, 26])
    for row in ws4.iter_rows(min_row=2):
        row[3].number_format = "#,##0"
        row[5].number_format = "0.000"

    # framework rulebook (a): who settles which conflict
    rows = [
        ["Cảm biến này khác cảm biến kia", "Máy", "Không lấy đa số; chấm từng cái theo cân, loại cái không khớp", "Tương quan với cân 0.91–0.92 so với 0.13–0.36", "Pilot D24"],
        ["Nhiều kênh “đồng ý” vì cùng suy từ một phép đo", "Máy", "Gộp lại, chỉ tính một lần", "N, P, K là hàm của EC (r ≥ 0.997)", "Dữ liệu Tân Tạo"],
        ["Các lần chạy lại của agent cho kết quả khác nhau", "Máy", "Đã nằm trong mức chắc chắn do code tính", "Không hơn biên của mô hình", "Pilot D2, D4"],
        ["Agent bất đồng với mô hình học tại chỗ", "Máy phát hiện, người quyết", "Là tín hiệu hỏi người", "Chi phí 0.215 → 0.173", "Pilot D20"],
        ["Hai đường bằng chứng mâu thuẫn", "Người (máy chưa làm được)", "Chuyển cho người kèm bằng chứng", "Agent 0.435 so với 0.478; chỉ 23 giờ", "Pilot D12, D18"],
        ["Mọi bằng chứng đồng thuận nhưng cùng sai", "Người (quan sát ngoài hệ)", "Không bên nào trong hệ biết được", "63–70% số lỗi của agent", "Pilot D12"],
        ["Bỏ sót so với tưới thừa; giá một câu hỏi", "Người (quyền của người trồng)", "Người đặt tỉ lệ giá; ngưỡng suy ra từ đó", "Bỏ sót 13% → 4%, tưới thừa 10% → 17%", "Pilot D31"],
        ["Người vận hành bất đồng với lời khuyên", "Chưa biết", "Phần RT2", "Chưa có dữ liệu", "—"],
        ["KHÔNG DÙNG LÀM BẰNG CHỨNG: mức tự tin agent tự nói", "Bỏ", "Thay bằng mức chắc chắn do code tính", "AUROC 0.48", "confidence_compare"],
        ["KHÔNG DÙNG LÀM BẰNG CHỨNG: đa số giữa các LLM", "Bỏ", "Ý kiến thứ hai phải từ nguồn độc lập", "Cùng sai 15.5% so với 0.2%", "Pilot D10"],
        ["KHÔNG DÙNG LÀM BẰNG CHỨNG: tiêu chí, kế hoạch, bài học do agent tự viết", "Bỏ", "—", "0.281 so với 0.285 khi không dùng agent", "Iter 26–27"],
        ["KHÔNG DÙNG LÀM BẰNG CHỨNG: bên nào từng thắng khi hai nguồn mâu thuẫn", "Bỏ", "—", "0.48–0.52", "Pilot D18"],
    ]
    sheet(wb, "Bản đồ phân xử", ["Mâu thuẫn", "Ai phân xử", "Cách xử lý", "Bằng chứng (pilot, thăm dò)", "Thí nghiệm"], rows, [52, 28, 50, 46, 22])
    # framework rulebook (b): anatomy of agent design patterns
    rows = [
        ["Giúp", "Bộ nhớ truy hồi ca cũ kèm kết quả thật", "8 giờ quá khứ giống nhất của chính khoang, kèm kết quả cân", "Bỏ bộ nhớ: 0.227 → 0.300; +0.069 [+0.017, +0.123]", "SYS đầy đủ", "Pilot D27"],
        ["Giúp", "Con người trong vòng lặp, do code kích hoạt", "Code tính mức chắc chắn, quyết lúc chuyển cho người", "0.335 → 0.168 (đăng ký trước)", "SYS thô", "VALIDATION"],
        ["Giúp", "Hiệu chỉnh đầu ra của agent từ bên ngoài", "Hồi quy logistic online", "AUROC biết lúc mình sai: 0.48 → 0.71", "Con số agent tự nói", "confidence_compare"],
        ["Giúp", "Gói bằng chứng đầy đủ do code dựng", "Bảng số đo 3 giờ thay vì một dòng tóm tắt", "Tóm tắt: 0.342 so với 0.311–0.318", "SYS ba seed", "Iter 34"],
        ["Không thêm gì", "Lập kế hoạch trước", "Kế hoạch buổi sáng cho từng giờ", "Không hơn bảng trung vị theo giờ", "Không agent", "Iter 18"],
        ["Không thêm gì", "Tự phản tư, retrospective", "Bài học cuối ngày đưa vào hôm sau", "−0.0008 [−0.0030, +0.0006]", "Không retrospective", "Iter 19"],
        ["Không thêm gì", "Tiêu chí chấp nhận, cổng phát hành", "Agent viết tiêu chí, code gác cổng", "0.281 so với 0.285", "Không agent", "Iter 24, 26, 27"],
        ["Không thêm gì", "Lớp đặc tả (spec-driven)", "Đặc tả vụ mùa → kế hoạch ngày", "0.301 so với 0.285", "Không agent; tài liệu giả 0.290", "Iter 37"],
        ["Không thêm gì", "Công cụ trả kết luận của luật", "Kết luận hai đường bằng chứng trong prompt", "0.231 so với 0.227 khi chỉ có bộ nhớ", "Chỉ bộ nhớ", "Pilot D27"],
        ["Không thêm gì", "Thang nhiều mô hình, bỏ phiếu khác hãng", "Mistral, rồi Qwen và Gemini", "Agent thêm cho mô hình ở 0/6 hãng", "Mô hình học máy", "VALIDATION ACROSS MODELS"],
        ["Không thêm gì", "Tự nhất quán (nhiều seed)", "Ba lần chạy, hỏi khi bất đồng", "0.188 so với 0.175 của hiệu chỉnh; tốn gấp 3", "Hiệu chỉnh", "Pilot D4"],
        ["Không thêm gì", "Đổi mô hình nền", "Sáu mô hình, năm hãng", "Độ chính xác thô 0.59–0.66", "—", "VALIDATION ACROSS MODELS"],
        ["Không thêm gì", "Bộ nhớ từ site khác", "Ca của khoang kia", "Bỏ đi không đổi gì (0.227 so với 0.231)", "SYS đầy đủ", "Pilot D27"],
        ["Không thêm gì", "Agent viết code luật; agent thiết kế đặc trưng", "Policy as code; feature CI", "AUROC 0.735 so với 0.794; ngang đặc trưng ngẫu nhiên", "Mô hình học máy", "Iter 14, 16, 35"],
        ["Gây hại", "Agent tự đánh giá độ tin", "Dùng xác suất agent tự nói để quyết định hỏi người", "0.350 so với 0.155; +0.196 [+0.127, +0.262]", "Mức chắc chắn do code tính", "confidence_compare"],
        ["Gây hại", "Agent tự quyết lúc chuyển cấp", "Luật tự hoãn bên trong agent", "Bằng không hỏi; khi đầu dò lệch hỏi ít đi 5.5% → 1.8%", "Không bao giờ hỏi", "Pilot D19, D20"],
        ["Gây hại", "Agent chuyên gia thay người", "LLM mạnh hơn xử lý giờ khó", "Sai 0.438; chi phí 0.280–0.290 so với 0.235", "Hỏi người (giả lập)", "Iter 2"],
        ["Gây hại", "Tự chủ gọi công cụ", "Agent tự truy vấn dữ liệu, tự chạy mô hình", "AUROC 0.707 so với 0.774", "Gói bằng chứng cố định", "Iter 17"],
        ["Gây hại", "Đội nhiều vai", "Nhà nông học → kỹ sư → QA", "Cả luồng 0.355 so với 0.305", "Một agent lập kế hoạch", "Iter 21"],
        ["Gây hại", "Đưa xác suất của mô hình cho agent", "Mô hình học máy làm công cụ", "0.328 so với 0.312; bỏ sót 0.20 → 0.29", "SYS", "Iter 3"],
        ["Gây hại", "Tự báo cáo có cấu trúc", "Bắt agent khai trạng thái dữ liệu", "Tỉ lệ phát hiện lỗi giảm", "Không bắt khai", "Pilot D9"],
        ["Gây hại", "Agent dịch và gộp dữ liệu giữa hai nguồn", "Quy đổi dữ liệu trại khác", "+0.024 [+0.002, +0.050]", "Chỉ dữ liệu của mình", "Iter 36"],
        ["Chưa thử", "Bộ kiểm đầu ra (validator)", "Luôn bật, chưa tách riêng", "—", "—", "—"],
        ["Chưa thử", "Agent giải thích, đối thoại với người; đọc ảnh và ghi chú", "Phần RT2", "—", "—", "—"],
    ]
    ws_a = sheet(wb, "Giải phẫu agent", ["Kết luận", "Mẫu thiết kế agent", "Cụ thể trong hệ", "Số liệu (pilot)", "So với", "Thí nghiệm"], rows, [16, 44, 50, 52, 30, 26])
    col = {"Giúp": "D9EAD3", "Không thêm gì": "F3F3F3", "Gây hại": "F4CCCC", "Chưa thử": "FFF2CC"}
    for row in ws_a.iter_rows(min_row=2):
        if row[0].value in col:
            row[0].fill = PatternFill("solid", fgColor=col[row[0].value])

    # 5 summary (formulas)
    ws5 = wb.create_sheet("Tổng hợp")
    n_exp = len(E) + 1
    S = "'Thực hành → Kết quả'"
    L = "'Lần gọi LLM'"
    items = [("Số thí nghiệm trong nhật ký", f"=COUNTA({S}!B2:B{n_exp})", "0"),
             ("Tổng số lần gọi LLM trong mọi file log", f"=SUM({L}!D2:D{n_calls})", "#,##0"),
             ("  trong đó: gán được cho một thí nghiệm của nhật ký", f"=SUM({S}!L2:L{n_exp})", "#,##0"),
             ("  trong đó: các pilot trước vòng lặp (25–26/11)", f"=SUMIFS({L}!D2:D{n_calls},{L}!A2:A{n_calls},\"Trước vòng lặp (pilot 25–26/11)\")", "#,##0"),
             ("Tổng USD theo các file log (mọi lần gọi có ghi giá)", f"=SUM({L}!F2:F{n_calls})", "0.00"),
             ("Tổng USD theo dòng Spend của nhật ký", f"=SUM({S}!M2:M{n_exp})", "0.00"),
             ("Số thí nghiệm không gọi LLM mới", f"=COUNTIF({S}!L2:L{n_exp},0)", "0"),
             ("", None, None), ("Theo quyết định", None, None)]
    for d in FILL:
        items.append((f"  {d}", f"=COUNTIF({S}!I2:I{n_exp},\"{d}\")", "0"))
    items += [("", None, None), ("Theo nhóm", None, None)]
    for g in G.values():
        items.append((f"  {g}", f"=COUNTIF({S}!D2:D{n_exp},\"{g}\")", "0"))
    items += [("", None, None), ("Theo loại bằng chứng", None, None), ("  đăng ký trước", f"=COUNTIF({S}!K2:K{n_exp},\"đăng ký trước\")", "0"),
              ("  chốt trước (một lần thử trên benchmark công bố)", f"=COUNTIF({S}!K2:K{n_exp},\"chốt trước\")", "0"), ("  thăm dò", f"=COUNTIF({S}!K2:K{n_exp},\"thăm dò\")", "0")]
    ws5.cell(row=1, column=1, value="Chỉ tiêu").font = BOLD
    ws5.cell(row=1, column=2, value="Giá trị").font = BOLD
    ws5["A1"].fill = ws5["B1"].fill = HEAD
    for i, (lab, f, fmt) in enumerate(items, 2):
        a = ws5.cell(row=i, column=1, value=lab)
        a.font = Font(name="Arial", size=10, bold=(f is None and lab != ""))
        if f:
            b = ws5.cell(row=i, column=2, value=f)
            b.font, b.number_format = ARIAL, fmt
    ws5.column_dimensions["A"].width = 70
    ws5.column_dimensions["B"].width = 16

    by_id = collections.Counter()
    for c in calls:
        by_id[c[0]] += c[3]
    n_written = WU.add(wb, E, CURATED, G, by_id, spend_of, field, "vi")
    print("write-ups:", n_written, "experiments")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUT)
    missing = [r["id"] for r in E if r["id"] not in CURATED]
    unassigned = sorted({c[1] for c in calls if c[0] == "(chưa gán)"})
    print("saved", OUT, "| experiments", len(E), "| call rows", len(calls), "| without summary:", missing, "| unassigned logs:", unassigned)


if __name__ == "__main__":
    main()
