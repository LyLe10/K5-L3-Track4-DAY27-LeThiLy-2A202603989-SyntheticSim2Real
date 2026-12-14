# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202603989
- **Họ và tên:** Lê Thị Ly
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? |Recall nhóm đêm mưa trên tập kiểm định có xu hướng bị thổi phồng do Các frame cùng (`scene_id`) có tương quan cao, việc chia ngẫu nhiên theo frame gây rò rỉ dữ liệu và đánh giá sai khả năng tổng quát hoá|
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Recall đêm mưa có thể cải thiện, còn ban ngày có nguy cơ giảm. Do dữ liệu tổng hợp đã tăng độ bao phủ tuy nhiên nhãn sai có thể làm mô hình học các đặc trưnbg không chính xác và thay dổi ranh giới quyết định |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | Không, số nẫu tăng nhưng thông tin độc lập không tăng tương ứng.  Oversampling chỉ lặp lại thông tin đã có, theo công thức Kish ESS nếu mỗi mẫu gốc lặp đều nhau thì ESS không đổi |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | Nhiễu khớp thống ke tốt hơn. Do nhiễu khớp thống ke dữ liệu giúp thu hẹp domain gap, trong khi nhiễu quá mạnh có thể phá huỷ các đặc trưng có ích |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | Cần theo dõi F1, Precision và Recall. Do tỷ lệ sythetic quá cao có thể làm mô hình thiên lệch về nhóm đêm mưa và suy giảm hiệu năng trên nhóm ban ngày |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

- Recall `v1` khi chia đúng theo cảnh (`honest_split`): ban ngày `day_clear` = 99,4444%, đêm mưa `night_rain` = 53,3333%, `macro_recall` = 83,3333%.
- Recall `v1` khi chia sai theo khung (`leaky_split`): đêm mưa `night_rain` = 77,2727%, độ thổi phồng `optimism_gap` = 23,9394 điểm phần trăm.

| Slice | Honest Recall (%) | Leaky Recall (%) |
|---|---:|---:|
| day_clear | 99,44 | 96,53 |
| day_occluded | 97,22 | 100,00 |
| night_clear | 83,33 | 90,91 |
| night_rain | 53,33 | 77,27 |
| Macro Recall | 83,33 | 91,18 |
| Overall Recall | 88,56 | 94,44 |

Tập honest validation gồm 612 mẫu, trong đó 360 mẫu thuộc
day_clear và 120 mẫu thuộc night_rain. Overall Recall đạt
88,56% nhưng Recall đêm mưa chỉ đạt 53,33%. Chỉ số tổng
bị chi phối bởi các nhóm phổ biến và dễ nhận diện hơn,
nên không phản ánh đầy đủ rủi ro ở nhóm hiếm.

Honest split không có cảnh chung giữa train và validation.
Ngược lại, leaky split có 216 cảnh chung và 432/432 khung
validation bị rò rỉ cảnh. Các khung thuộc cùng cảnh có
tương quan cao, khiến đánh giá theo frame không phản ánh
đúng khả năng tổng quát hóa sang cảnh mới.

Recall đêm mưa trên leaky split cao hơn honest split
23,94 điểm phần trăm. Hai tập validation có thành phần
và kích thước khác nhau, vì vậy mức chênh lệch này là
optimism gap quan sát được, không phải phép đo nhân quả
chỉ riêng tác động của leakage.

Kiểm tra group_scene_split cũng cho kết quả không có
cảnh chung giữa hai tập.

Bằng chứng: results/cp1_audit.json và
results/fig_cp1_slices.png.

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét |
|---|---|---|
| Tổng mẫu gen_pool ban đầu | 640 | Dữ liệu sinh chưa kiểm chứng |
| Label Trust | Giữ 459, loại 181 | Missing: 60; Low IoU: 60; Ghost: 61 |
| Human audit | Giữ 42 mẫu kiểm tay | Clean precision = 100%; Dirty rejection recall = 100%; Residual noise = 0% |
| Dedup và decontamination | Giữ 341, loại 118 | Validation leakage: 24; Duplicate: 94 |
| Informative budget | Giữ 140 | Chọn mẫu theo uncertainty và ràng buộc lớp |
| ESS khi oversample x15 | 215,274021 | So với 852 lượt mẫu danh nghĩa |
| ESS của mẫu mới cùng số lượng | 852 | Giả định các mẫu độc lập và có trọng số bằng nhau |

Label Trust giữ lại 459/640 mẫu, tương đương 71,72%.
Ba nguyên nhân loại bỏ được tính theo thứ tự ưu tiên,
không đếm trùng một mẫu vào nhiều nhóm lỗi.

Sau decontamination và deduplication, còn 341 mẫu,
tương đương 53,28% dữ liệu sinh ban đầu. Informative
budget tiếp tục chọn 140 mẫu cho thí nghiệm CP3.

Kết quả audit đạt clean precision 100% trên 42 mẫu
kiểm tay được giữ lại. Tuy nhiên, tập kiểm tay có
kích thước hữu hạn nên không thể suy rộng rằng toàn
bộ dữ liệu đã lọc đều có nhãn hoàn hảo.

Theo công thức Kish ESS:

ESS = (sum(w))^2 / sum(w^2).

Oversampling x15 tạo ra 852 lượt mẫu danh nghĩa nhưng
ESS chỉ đạt 215,274021, tương đương 25,27% số lượt mẫu.
Nếu có 852 mẫu mới độc lập và trọng số bằng nhau,
ESS lý thuyết đạt 852, cao hơn khoảng 3,96 lần.

Việc lặp lại mẫu hiếm có thể tăng ảnh hưởng của nhóm
đêm mưa trong hàm mất mát, nhưng không tạo thêm thông
tin độc lập hoặc sự đa dạng của cảnh mới.

Lưu ý: informative budget 140 là thí nghiệm riêng
của CP3. CP5 sử dụng toàn bộ 341 mẫu generated đã
làm sạch cùng 407 mẫu simulator đã thích nghi.

Bằng chứng: results/cp2_label_trust.json,
results/cp3_curation.json và results/fig_cp3_funnel.png.

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

- Tổng số mẫu simulator ban đầu: 420.
- Loại 9 mẫu non-finite và 4 mẫu outlier.
- Số mẫu hợp lệ còn lại: 407.
- Tỷ lệ rớt tín hiệu cảm biến dropout_p = 0,191964
  (19,1964%).
- Khoảng cách mean_l2_gap = 8,962871.

| Cấu hình | Night Rain Recall (%) | Day Clear Recall (%) | Day Clear F1 (%) | Macro Recall (%) |
|---|---:|---:|---:|---:|
| real_only | 53,33 | 99,44 | 97,81 | 83,33 |
| raw_sim | 56,67 | 57,22 | 62,61 | 74,58 |
| wide_dr | 68,33 | 98,89 | 97,80 | 87,78 |
| targeted_dr | 95,00 | 96,11 | 94,02 | 95,42 |

Raw Sim chưa được thích nghi chỉ cải thiện Recall
đêm mưa khoảng 3,33 điểm phần trăm so với real_only,
đồng thời làm suy giảm mạnh hiệu năng ban ngày.

Wide DR sử dụng nhiễu rộng giúp cải thiện Recall
đêm mưa lên 68,33% và bảo toàn Day Clear F1.

Targeted DR ước lượng tỷ lệ dropout và thống kê
đặc trưng từ log đêm mưa thật chưa gán nhãn, sau đó
điều chỉnh phân phối simulator theo các thống kê này.

Targeted DR đạt Night Rain Recall 95%, cao hơn
Raw Sim 38,33 điểm phần trăm, cao hơn Wide DR
26,67 điểm phần trăm và cao hơn real_only
41,67 điểm phần trăm.

Kết quả vượt tiêu chí tăng ít nhất 25 điểm phần
trăm so với Raw Sim. Tuy nhiên, Day Clear F1 giảm
3,79 điểm phần trăm so với real_only. Do đó, cải
thiện nhóm hiếm vẫn đi kèm đánh đổi hiệu năng
trên nhóm ban ngày.

Bằng chứng: results/cp4_sim_adapt.json và
results/fig_cp4_sim_dr.png.

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao det-v2 (CP5)

### 5.1. Lựa chọn tỷ lệ trộn

Tập synthetic sạch dùng cho CP5 gồm 341 mẫu
generated đã qua Label Trust, deduplication và
decontamination, cùng 407 mẫu simulator đã
Targeted DR, tổng cộng 748 mẫu.

Các cấu hình được so sánh với cùng tổng ngân sách
trọng số huấn luyện, tránh nhầm lợi ích của dữ
liệu tổng hợp với việc tăng ngân sách huấn luyện.

Day Clear F1 baseline = 97,8142%.

Với max_day_drop = 0,04, Day Clear F1 tối thiểu
được phép là 93,8142%.

| Alpha | Night Rain Recall (%) | Day Clear Recall (%) | Day Clear F1 (%) | Macro Recall (%) | Trạng thái |
|---:|---:|---:|---:|---:|---|
| 0,00 | 53,33 | 99,44 | 97,81 | 83,33 | Đạt |
| 0,10 | 86,67 | 99,44 | 97,81 | 94,17 | Đạt |
| 0,20 | 90,00 | 96,11 | 94,54 | 94,17 | Đạt |
| 0,30 | 95,00 | 96,11 | 94,02 | 95,42 | Được chọn |
| 0,45 | 98,33 | 95,56 | 92,72 | 95,28 | Loại |
| 0,65 | 98,33 | 93,33 | 89,84 | 93,89 | Loại |
| 0,85 | 100,00 | 87,78 | 83,16 | 91,39 | Loại |

Tỷ lệ được chọn alpha* = 0,30.

Các tỷ lệ bị loại là 0,45; 0,65 và 0,85.
Cả ba vi phạm guardrail Day Clear F1; hai tỷ lệ
0,65 và 0,85 còn vi phạm guardrail Day Clear Recall.

Alpha 0,30 đạt Night Rain Recall cao nhất trong
các tỷ lệ hợp lệ. Tại ngưỡng 0,50, Day Clear F1
giảm 3,7925 điểm phần trăm và Day Clear Recall
giảm 3,3333 điểm phần trăm so với baseline.

### 5.2. So sánh cùng ngân sách huấn luyện

| Phương pháp | Night Rain Recall (%) | Day Clear F1 (%) |
|---|---:|---:|
| det-v1, alpha = 0 | 53,33 | 97,81 |
| Real oversample x15 | 76,67 | 97,00 |
| Unfiltered raw synthetic, alpha = 0,30 | 51,67 | 78,80 |
| Curated + Targeted DR, alpha = 0,30, threshold = 0,50 | 95,00 | 94,02 |
| det-v2 sau calibration, threshold = 0,65 | 90,00 | 95,24 |

Oversampling cải thiện Recall đêm mưa nhưng vẫn
thấp hơn phương pháp curated synthetic.

Trộn dữ liệu chưa lọc ở alpha = 0,30 làm Recall
đêm mưa giảm 1,67 điểm phần trăm và Day Clear F1
giảm 19,01 điểm phần trăm so với det-v1.

Ở cùng alpha = 0,30, dữ liệu đã làm sạch và thích
nghi giúp Night Rain Recall tăng 43,33 điểm phần
trăm và Day Clear F1 tăng 15,22 điểm phần trăm
so với unfiltered raw synthetic.

Đây là lợi ích quan sát được của toàn bộ quy trình
curation và adaptation, không phải phép tách riêng
đóng góp của từng thành phần.

### 5.3. Hiệu chuẩn ngưỡng quyết định

- calibrated_threshold = 0,65.
- Day Clear FPR = 0,038889 (3,8889%).
- Night Rain F1 = 0,947368 (94,7368%).
- Night Rain Recall = 0,90 (90%).
- ECE = 0,047112 (4,7112%).

Ngưỡng 0,65 tối ưu Night Rain F1 trong các ngưỡng
được khảo sát dưới ràng buộc Day Clear FPR <= 5%.

So với ngưỡng 0,50, Night Rain Recall giảm từ 95%
xuống 90%, trong khi Day Clear F1 tăng từ 94,02%
lên 95,24%.

Kết quả sau calibration trong candidate_v2.json:

| Slice | Precision (%) | Recall (%) | F1 (%) | Count |
|---|---:|---:|---:|---:|
| day_clear | 96,05 | 94,44 | 95,24 | 360 |
| day_occluded | 100,00 | 97,22 | 98,59 | 72 |
| night_clear | 96,15 | 83,33 | 89,29 | 60 |
| night_rain | 100,00 | 90,00 | 94,74 | 120 |

Macro Recall sau calibration là 91,25%.

So với det-v1, Night Rain Recall tăng 36,67 điểm
phần trăm, Night Rain F1 tăng 36,55 điểm phần trăm
và Day Clear F1 giảm 2,58 điểm phần trăm.

Hạn chế: Day Clear Recall sau calibration giảm
5 điểm phần trăm so với baseline, vượt mức giảm
4 điểm phần trăm của bước chọn alpha. Guardrail
chọn alpha được kiểm tra ở ngưỡng 0,50, trong khi
bước calibration chỉ ràng buộc Day Clear FPR.

ECE của det-v1 là 0,027463, thấp hơn ECE 0,047112
của det-v2. Việc thay đổi ngưỡng quyết định không
tự hiệu chuẩn xác suất dự đoán. Do đó, không thể
kết luận chất lượng calibration xác suất đã được
cải thiện chỉ vì F1 và Recall tăng.

Ứng viên det-v2 cần được kiểm định lại các guardrail
sau calibration trước khi phát hành thực tế.

### 5.4. Rủi ro của tập kiểm tra có lẫn dữ liệu sinh

corrupted_synth_test_recall được đo trên tập kiểm
tra có lẫn mẫu synthetic đã sử dụng trong quá
trình huấn luyện. Đây không phải tập kiểm định
độc lập và không đại diện đầy đủ cho dữ liệu thật.

Chỉ số này đạt giá trị cao nhất 96,7532% tại
alpha = 0,45. Nếu chọn tỷ lệ theo chỉ số này,
có thể chọn alpha = 0,45, mặc dù Day Clear F1
chỉ đạt 92,7224%, thấp hơn guardrail 93,8142%.

Vì vậy, không sử dụng corrupted_synth_test_recall
làm tiêu chí phát hành. Quyết định cần dựa trên
honest validation theo cảnh, metric từng slice
và các ràng buộc bảo vệ nhóm cũ.

### 5.5. Bốn lỗi cài sẵn B1-B4

| Bug | Vị trí | Cách sửa và hậu quả nếu không sửa |
|---|---|---|
| B1 | starter/audit.py - optimism_gap | Tính leaky_recall trừ honest_recall, giữ đúng dấu. Nếu sai dấu sẽ diễn giải sai mức độ thổi phồng do chia dữ liệu. |
| B2 | starter/label_trust.py - box_area | Chặn chiều rộng và chiều cao âm về 0. Nếu không, hộp không hợp lệ có thể có diện tích sai, làm sai IoU và quyết định Label Trust. |
| B3 | starter/sim_adapt.py - channel_mean_std | Tính mean và std theo từng kênh đặc trưng, axis=0. Nếu sai trục sẽ ước lượng sai domain gap và tham số Targeted DR. |
| B4 | starter/mixing.py - expected_calibration_error | Tính ECE theo trọng số số mẫu trong từng bin n_b/N. Nếu bỏ trọng số sẽ làm sai mức đóng góp của các bin và đánh giá sai calibration. |

Cả bốn lỗi đạt 8/8 điểm trong Public evaluator.

Ngoài bốn lỗi cài sẵn, phát hiện thêm lỗi tương
thích schema trong filter_label_trust: implementation
ban đầu lấy số mẫu bằng len(gen_pack["label"]),
trong khi evaluator chỉ cung cấp bốn trường cần
thiết cho việc lọc.

Đã sửa thành len(prompt_boxes). Sau sửa, CP2
đạt 3/3 public tests, 1323/1323 kiểm tra tương
đương đầu ra trên ba bộ dữ liệu và toàn bộ grid
ngưỡng. Mười evidence artifacts chính thức có
SHA-256 không đổi sau khi chạy lại pipeline.

Bản sửa được lưu tại commit f9a08f6.

Bằng chứng: results/cp5_mixing.json,
results/candidate_v2.json và results/fig_cp5_mixing.png.

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

### 6.1. Đối chiếu năm dự đoán ban đầu

| Dự đoán | Kết luận | Bằng chứng |
|---|---|---|
| 1. Chia theo frame làm thổi phồng Recall đêm mưa | Đúng | Recall tăng từ 53,33% lên 77,27%; optimism gap 23,94 pp; 100% validation frames của leaky split bị rò rỉ cảnh. |
| 2. Trộn dữ liệu chưa lọc có thể tăng Recall đêm mưa nhưng làm giảm hiệu năng ban ngày | Đúng một phần | Day Clear F1 giảm từ 97,81% xuống 78,80%, nhưng Night Rain Recall cũng giảm từ 53,33% xuống 51,67%. |
| 3. Oversampling không tương đương mẫu mới độc lập | Đúng | 852 lượt mẫu danh nghĩa chỉ có ESS 215,274021, thấp hơn ESS 852 của mẫu độc lập cùng số lượng. |
| 4. Targeted DR tốt hơn Wide DR trên nhóm đêm mưa | Đúng | Night Rain Recall 95% so với 68,33%, tăng 26,67 pp. Wide DR vẫn bảo toàn Day Clear F1 tốt hơn. |
| 5. Alpha rất cao gây suy giảm hiệu năng nhóm cũ | Đúng | Tại alpha = 0,85, Night Rain Recall đạt 100% nhưng Day Clear F1 giảm còn 83,16% và Day Clear Recall còn 87,78%. |

Dự đoán số 2 chỉ đúng một phần. Việc tăng độ bao
phủ bằng synthetic data không bảo đảm cải thiện
Recall nhóm hiếm nếu nhãn bị nhiễu hoặc domain
gap chưa được xử lý.

Dự đoán số 5 được ủng hộ bởi sự suy giảm metric
nhóm ban ngày khi tăng alpha. Đây là dấu hiệu
suy giảm hiệu năng nhóm cũ, chưa đủ để khẳng định
cơ chế catastrophic forgetting trong học liên tục.

### 6.2. Đề xuất kiểm định Day 28 trước khi phát hành

Bàn giao ứng viên det-v2-curated-synth thông qua
results/candidate_v2.json, gồm 32 trọng số, bias,
alpha = 0,30, threshold = 0,65 và metric từng slice.

Các bước kiểm định đề xuất:

1. Sử dụng tập kiểm định độc lập theo scene_id,
   không chứa mẫu synthetic hoặc cảnh đã dùng
   trong huấn luyện và lựa chọn tham số.
2. So sánh det-v1 và det-v2 trên cùng điều kiện
   kiểm thử vòng kín, đặc biệt nhóm đêm mưa.
3. Kiểm tra lại Recall, Precision, F1 và FPR
   từng slice, không chỉ sử dụng Overall Recall.
4. Áp dụng lại guardrail Day Clear Recall và
   Day Clear F1 sau calibration. Ứng viên hiện
   tại còn vi phạm mức giảm Recall 4 pp.
5. Kiểm tra calibration xác suất bằng ECE và
   reliability diagram trên dữ liệu độc lập.
6. Kiểm thử các tình huống dropout cảm biến,
   domain shift và điều kiện hiếm chưa quan sát.
7. Đánh giá chỉ số an toàn và hiệu năng vòng kín
   phù hợp với hệ thống robot giao hàng.
8. Chỉ phát hành khi vượt qua các release gate
   đã xác định; giữ det-v1 làm phương án rollback
   nếu det-v2 chưa đáp ứng yêu cầu.

### 6.3. Phạm vi hoàn thành và giới hạn

Đã hoàn thành CP0-CP5, sinh artifacts chính thức
và thực hiện hai phần mở rộng ST1, ST2. Kết quả
Stretch được trình bày riêng trong submission/STRETCH.md.

Public evaluator đạt 55/70 điểm, với 20/20 tiêu
chí cơ bản đạt yêu cầu. Open Challenge
build_v2_recipe không được triển khai theo phạm
vi lựa chọn, nên không nhận 15 điểm của mục này.

Kết quả Public không phải điểm chính thức trên
final evaluation pack hoặc điểm do giảng viên chấm.

Các kết quả chính được đo trên honest validation,
nhưng tập này cũng được dùng để chọn alpha và
ngưỡng quyết định. Vì vậy, cần một tập kiểm định
độc lập trước khi kết luận khả năng tổng quát hóa
hoặc phát hành det-v2.

Bài lab sử dụng detector head trên embedding
32 chiều, không phải huấn luyện một hệ thống
object detection đầy đủ trên ảnh hoặc triển khai
robot thực tế.
