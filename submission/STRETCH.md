# Phần mở rộng – Lab Day 27
## Synthetic Data & Sim2Real

- Họ và tên: Lê Thị Ly
- MSHV: 2A202603989
- Track: Track 4

## ST1 – Hiệu chỉnh ngưỡng lọc Label Trust

### 1. Mục tiêu

Hiệu chỉnh min_iou và min_score trên tập 60 mẫu
kiểm tay, với ràng buộc clean_precision_kept >= 0.98,
đồng thời tối đa hóa số mẫu được giữ lại. Sau đó
đánh giá ảnh hưởng của tuning lên Recall night_rain
trong pipeline CP5.

### 2. Phương pháp

Script: `stretch/tune_trust.py`.

Thực hiện Grid Search trên hai ngưỡng min_iou và
min_score trong khoảng [0, 1], bước 0.05, tạo
441 cấu hình.

Giữ max_ghosts = 0 trong toàn bộ thực nghiệm.

Các cấu hình feasible phải giữ ít nhất một mẫu
trong hand audit và có clean precision >= 0.98.

Thứ tự lựa chọn:

1. Tối đa hóa số mẫu giữ lại trong hand audit.
2. Tối đa hóa clean precision trên hand audit.
3. Tối đa hóa số mẫu giữ lại trong generated pool.
4. Tối thiểu hóa khoảng cách L1 tới baseline
   (0.60, 0.55).
5. Nếu vẫn hòa, chọn theo thứ tự min_iou và
   min_score tăng dần.

Baseline sử dụng min_iou = 0.60 và min_score = 0.55.

Hai nhánh baseline và tuned sử dụng cùng honest
validation split, cùng Targeted DR seed = 12,
cùng alpha grid:

[0.00, 0.10, 0.20, 0.30, 0.45, 0.65, 0.85].

Tổng trọng số huấn luyện được giữ cố định ở 684.
Ràng buộc max_day_drop = 0.04 và max_day_fpr = 0.05.

Alpha và decision threshold được lựa chọn riêng
cho từng nhánh theo pipeline CP5.

### 3. Kết quả Grid Search

| Metric | P1 | P2 | Personal |
|---|---:|---:|---:|
| Configurations | 441 | 441 | 441 |
| Feasible | 362 | 377 | 377 |
| Tuned min_iou | 0.05 | 0.60 | 0.05 |
| Tuned min_score | 0.55 | 0.55 | 0.55 |
| Baseline retained | 417 | 444 | 459 |
| Tuned retained | 418 | 444 | 461 |
| Retained gain | +1 | 0 | +2 |
| Baseline curated | 311 | 323 | 341 |
| Tuned curated | 312 | 323 | 343 |
| Clean precision | 100% | 100% | 100% |
| Dirty rejection recall | 100% | 100% | 100% |

Trên Personal, baseline và tuned đều giữ toàn bộ
42 mẫu sạch và loại bỏ 18 mẫu bẩn trong hand audit.

Retention rate tăng từ 71.71875% lên 72.03125%,
tương đương tăng 0.3125 điểm phần trăm.

### 4. Kết quả downstream trên Personal

| Metric | Baseline | Tuned |
|---|---:|---:|
| Generated after trust | 459 | 461 |
| Generated after curation | 341 | 343 |
| Adapted simulation | 407 | 407 |
| Combined synthetic | 748 | 750 |
| Training weight budget | 684 | 684 |
| Selected alpha | 0.30 | 0.30 |
| Calibrated threshold | 0.65 | 0.60 |
| Night recall before calibration (%) | 95.0000 | 95.0000 |
| Night F1 before calibration (%) | 96.6102 | 96.6102 |
| Day recall before calibration (%) | 96.1111 | 96.1111 |
| Day F1 before calibration (%) | 94.0217 | 94.0217 |
| Macro recall before calibration (%) | 95.4167 | 95.4167 |
| Night recall after calibration (%) | 90.0000 | 91.6667 |
| Night F1 after calibration (%) | 94.7368 | 94.8276 |
| Day recall after calibration (%) | 94.4444 | 96.1111 |
| Day F1 after calibration (%) | 95.2381 | 95.5801 |
| Macro recall after calibration (%) | 91.2500 | 93.7500 |
| Day clear FPR (%) | 3.8889 | 5.0000 |
| ECE (%) | 4.7112 | 4.9353 |

Sau calibration, Night Rain Recall tăng
1.6667 điểm phần trăm, Night Rain F1 tăng
0.0907 điểm phần trăm và Macro Recall tăng
2.5000 điểm phần trăm.

Day Clear FPR tăng 1.1111 điểm phần trăm,
nhưng vẫn thỏa mãn giới hạn 5%.

ECE tăng 0.2242 điểm phần trăm.

### 5. Alpha sweep trên Personal

| Alpha | Base Night R (%) | Tuned Night R (%) | Base Day F1 (%) | Tuned Day F1 (%) |
|---:|---:|---:|---:|---:|
| 0.00 | 53.33 | 53.33 | 97.81 | 97.81 |
| 0.10 | 86.67 | 86.67 | 97.81 | 97.81 |
| 0.20 | 90.00 | 90.00 | 94.54 | 94.82 |
| 0.30 | 95.00 | 95.00 | 94.02 | 94.02 |
| 0.45 | 98.33 | 96.67 | 92.72 | 92.97 |
| 0.65 | 98.33 | 98.33 | 89.84 | 90.37 |
| 0.85 | 100.00 | 100.00 | 83.16 | 83.46 |

Cả baseline và tuned đều chọn alpha = 0.30.
Alpha cao hơn có thể tăng Night Rain Recall nhưng
vi phạm ràng buộc bảo vệ Day Clear F1.

### 6. So sánh trên ba bộ dữ liệu

| Dataset | Base Night Recall (%) | Tuned Night Recall (%) | Delta (pp) | ECE change (pp) |
|---|---:|---:|---:|---:|
| P1 | 91.6667 | 91.6667 | 0.0000 | -0.0921 |
| P2 | 96.6667 | 96.6667 | 0.0000 | 0.0000 |
| Personal | 90.0000 | 91.6667 | +1.6667 | +0.2242 |

Các giá trị Recall trong bảng được đo sau calibration.

P2 là đối chứng không thay đổi threshold. Hai nhánh
có cùng alpha sweep, calibration và metric downstream.

### 7. Phân tích các mẫu được bổ sung

Trên Personal, hai mẫu có index 337 và 486 được
giữ thêm sau Label Trust và tiếp tục tồn tại sau
deduplication và decontamination.

| Index | IoU | Verifier score | Ghost count | In hand audit |
|---:|---:|---:|---:|---|
| 337 | 0.119223 | 0.867155 | 0 | No |
| 486 | 0.093731 | 0.927626 | 0 | No |

Hai mẫu có verifier score cao nhưng mức độ khớp
bounding box thấp. Chúng không thuộc hand audit,
nên chưa có bằng chứng xác nhận chất lượng nhãn.

Clean precision 100% trên hand audit không đồng
nghĩa với toàn bộ 461 mẫu được giữ lại đều sạch.

### 8. Kiểm chứng và khả năng tái lập

- CLI và JSON verification: 14/14 PASS.
- Independent reference verification: 36/36 PASS.
- Edge case verification: 12/12 PASS.
- Integrated consistency verification: 57/57 PASS.
- Tổng cộng: 119/119 kiểm tra bổ sung PASS.
- Đối chiếu độc lập 1323 cấu hình trên ba bộ dữ liệu.
- Kiểm tra thứ tự grid đảo ngược: PASS.
- Kiểm tra không thay đổi dữ liệu đầu vào: PASS.
- Kiểm tra bảo toàn ngân sách trọng số: PASS.
- Cả sáu cấu hình baseline/tuned đạt Day Clear
  FPR <= 0.05.

Các kiểm tra trên là kiểm chứng bổ sung, không phải
điểm chấm chính thức của lab.

Lệnh tái lập từ thư mục gốc repository:

    python -m stretch.tune_trust \
        --data tests/fixtures/P1 \
        --output stretch/st1_p1.json

    python -m stretch.tune_trust \
        --data tests/fixtures/P2 \
        --output stretch/st1_p2.json

    python -m stretch.tune_trust \
        --data data/my_data \
        --output stretch/st1_personal.json

Artifacts:

- `stretch/st1_p1.json`
- `stretch/st1_p2.json`
- `stretch/st1_personal.json`

### 9. Kết luận và hạn chế

ST1 đáp ứng mục tiêu tối ưu ngưỡng trên hand audit
với clean precision đạt 100%, vượt yêu cầu 98%.

Trên Personal, tuning giữ thêm hai mẫu synthetic,
đồng thời Night Rain Recall sau calibration tăng
từ 90.00% lên 91.67%.

Tuy nhiên, tại decision threshold = 0.50 và
alpha = 0.30, các metric được báo cáo không thay đổi.
Cải thiện chỉ xuất hiện sau khi decision threshold
được hiệu chỉnh riêng cho hai nhánh.

Do đó, chưa thể quy toàn bộ cải thiện Recall cho
riêng hai mẫu synthetic bổ sung.

Mức tăng Recall tương ứng một true positive trên
60 mẫu dương tính Night Rain. Day Clear FPR tăng
lên đúng giới hạn 5% và ECE cũng tăng nhẹ.

Hand audit chỉ có 60 mẫu và không bao phủ hai mẫu
được giữ thêm. Ngưỡng IoU = 0.05 có nguy cơ giữ
các annotation có localization không đáng tin cậy.

Các kết quả được đo trên honest validation dùng
cho lựa chọn alpha và decision threshold, chưa
phải kết quả trên tập test độc lập.

Trong nghiên cứu tiếp theo, cần mở rộng hand audit,
kiểm tra trực tiếp các mẫu được bổ sung và đánh giá
trên tập test độc lập trước khi sử dụng ngưỡng tuned
cho hệ thống thực tế.
