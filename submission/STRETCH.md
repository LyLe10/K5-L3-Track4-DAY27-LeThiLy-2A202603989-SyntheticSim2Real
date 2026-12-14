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


# ST2 (+5) - Hard-Example Curation

## ST2.1. Mục tiêu

Đánh giá khả năng giảm ngân sách dữ liệu tổng hợp bằng
cách giữ lại 50% mẫu gần biên quyết định nhất của det-v1.

So sánh ba phương án:

- Full Synthetic: sử dụng 100% kho synthetic đã xử lý.
- Hard Mining: giữ 50% mẫu có |p - 0.5| nhỏ nhất.
- Random Sampling: chọn ngẫu nhiên 50% mẫu, không hoàn lại,
  với năm seed độc lập (0, 1, 2, 3, 4).

Full Synthetic là đối chứng bổ sung để đánh giá mức
suy giảm hiệu năng khi giảm số mẫu.

## ST2.2. Phương pháp thực nghiệm

Kho synthetic gồm generated samples sau Label Trust,
deduplication và decontamination, kết hợp simulation
samples sau sanitization và targeted domain randomization.

Sử dụng ngưỡng Label Trust mặc định min_iou=0.60,
min_score=0.55 và max_ghosts=0, không sử dụng ngưỡng
tối ưu ST1 nhằm cô lập ảnh hưởng của Hard Mining.

det-v1 được huấn luyện chỉ trên honest real training set.

Với mỗi mẫu synthetic x, tính:

- p = det_v1.predict_proba(x)
- distance = |p - 0.5|
- uncertainty = 1 - 2 * distance

Sắp xếp mẫu theo distance tăng dần, giải quyết đồng hạng
theo chỉ số ban đầu và giữ floor(N/2) mẫu.

Random Sampling sử dụng cùng số mẫu, chọn không hoàn lại.

Cấu hình chung:

| Tham số | Giá trị |
|---|---|
| Selection ratio | 0.50 |
| Random seeds | 0, 1, 2, 3, 4 |
| Targeted DR seed | 12 |
| Alpha grid | 0, 0.10, 0.20, 0.30, 0.45, 0.65, 0.85 |
| Total training weight | 684 |
| Max Day Drop | 0.04 |
| Max Day FPR | 0.05 |
| Validation | Honest validation |

Tại mỗi alpha, tổng trọng số real là (1-alpha)*684
và tổng trọng số synthetic là alpha*684.

Do đó, các phương án được so sánh tại cùng ngân sách
trọng số, mặc dù số lượng mẫu synthetic khác nhau.

Alpha sweep sử dụng decision threshold 0.5.
Operating point được chọn và hiệu chỉnh threshold
theo quy trình CP5 cho từng phương án.

Kết quả Random Sampling được tổng hợp bằng mean và
sample standard deviation trên năm seeds.

## ST2.3. Kết quả tuyển chọn mẫu

| Dataset | Trust | Curated Gen | Adapted Sim | Full | Hard | Random/seed |
|---|---:|---:|---:|---:|---:|---:|
| P1 | 417 | 311 | 407 | 718 | 359 | 359 |
| P2 | 444 | 323 | 407 | 730 | 365 | 365 |
| Personal | 459 | 341 | 407 | 748 | 374 | 374 |

| Dataset | Hard Mean Distance | Random Mean Distance | Hard Mean Uncertainty | Random Mean Uncertainty |
|---|---:|---:|---:|---:|
| P1 | 0.137607 | 0.266706 | 0.724786 | 0.466589 |
| P2 | 0.146068 | 0.270356 | 0.707865 | 0.459288 |
| Personal | 0.157324 | 0.284979 | 0.685352 | 0.430043 |

Hard Mining giảm đúng 50% số mẫu trên cả ba datasets.

Mean distance thấp hơn và mean uncertainty cao hơn
Random Sampling, phù hợp với mục tiêu tuyển chọn
mẫu gần biên quyết định.

Trên Personal, tập Hard Mining gồm 187 positive,
187 negative, 160 generated và 214 simulation samples.

Không sử dụng nhãn để ép cân bằng lớp khi tuyển chọn.

## ST2.4. Alpha sweep trên dữ liệu cá nhân

### Night Rain Recall

Các metric trong bảng được biểu diễn theo phần trăm.

| Alpha | Full | Hard | Random Mean | Random SD | Hard-Random (pp) |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 53.33 | 53.33 | 53.33 | 0.00 | 0.0000 |
| 0.10 | 86.67 | 86.67 | 87.67 | 0.91 | -1.0000 |
| 0.20 | 90.00 | 90.00 | 92.33 | 1.49 | -2.3333 |
| 0.30 | 95.00 | 93.33 | 95.33 | 0.75 | -2.0000 |
| 0.45 | 98.33 | 95.00 | 97.33 | 0.91 | -2.3333 |
| 0.65 | 98.33 | 98.33 | 98.33 | 0.00 | 0.0000 |
| 0.85 | 100.00 | 100.00 | 99.67 | 0.75 | +0.3333 |

### Day Clear F1

| Alpha | Full | Hard | Random Mean | Random SD | Hard-Random (pp) |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 97.81 | 97.81 | 97.81 | 0.00 | 0.0000 |
| 0.10 | 97.81 | 97.81 | 97.49 | 0.35 | +0.3219 |
| 0.20 | 94.54 | 96.42 | 94.81 | 0.42 | +1.6066 |
| 0.30 | 94.02 | 94.02 | 93.92 | 0.23 | +0.1016 |
| 0.45 | 92.72 | 93.77 | 92.82 | 0.48 | +0.9517 |
| 0.65 | 89.84 | 92.23 | 89.81 | 0.80 | +2.4184 |
| 0.85 | 83.16 | 86.91 | 83.77 | 1.06 | +3.1371 |

Hard Mining bảo vệ Day Clear F1 tốt hơn Random Sampling
tại tất cả alpha khác 0 trên Personal.

Tuy nhiên, Night Rain Recall thấp hơn Random Sampling
tại phần lớn alpha thấp và trung bình.

Alpha 0.85 đạt Night Rain Recall 100% nhưng không
thỏa mãn điều kiện bảo vệ hiệu năng ban ngày.

Không lựa chọn alpha chỉ dựa trên Night Rain Recall.

### Biểu đồ thực nghiệm

- [P1 alpha sweep](../stretch/fig_st2_p1.png)
- [P2 alpha sweep](../stretch/fig_st2_p2.png)
- [Personal alpha sweep](../stretch/fig_st2_personal.png)

Các biểu đồ thể hiện Night Rain Recall, Day Clear F1,
Macro Recall và ECE.

Vùng Random mean +/- 1 SD mô tả biến thiên giữa năm
random seeds, không phải khoảng tin cậy thống kê.

## ST2.5. Operating points sau calibration

### Personal

| Method | Alpha | Threshold | Night Recall (%) | Night F1 (%) | Day F1 (%) | Day FPR (%) | ECE (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full | 0.30 | 0.65 | 90.00 | 94.74 | 95.24 | 3.89 | 4.71 |
| Hard | 0.30 | 0.60 | 90.00 | 93.91 | 96.11 | 3.89 | 4.71 |
| Random-0 | 0.30 | 0.60 | 93.33 | 95.73 | 95.84 | 4.44 | 4.93 |
| Random-1 | 0.20 | 0.55 | 90.00 | 93.91 | 95.58 | 5.00 | 4.44 |
| Random-2 | 0.30 | 0.65 | 90.00 | 94.74 | 95.82 | 3.89 | 4.74 |
| Random-3 | 0.20 | 0.60 | 90.00 | 93.91 | 95.84 | 4.44 | 4.60 |
| Random-4 | 0.20 | 0.60 | 90.00 | 93.91 | 95.56 | 4.44 | 4.62 |

So với Full Synthetic, Hard Mining giảm 50% số mẫu,
giữ nguyên Night Rain Recall 90%, cải thiện Day Clear F1
0.873016 pp nhưng giảm Night Rain F1 0.823799 pp.

Day Clear FPR không thay đổi. ECE giảm 0.002394 pp,
mức thay đổi rất nhỏ.

So với Random Sampling, Hard Mining giảm Night Rain Recall
0.6667 pp, giảm Night Rain F1 0.5275 pp nhưng tăng
Day Clear F1 0.3817 pp.

## ST2.6. So sánh trên ba datasets

### Hard Mining so với Random Sampling

Chênh lệch sau calibration, đơn vị pp.

| Metric | P1 | P2 | Personal |
|---|---:|---:|---:|
| Night Recall | -0.3333 | -3.3333 | -0.6667 |
| Night Precision | -0.0063 | +0.5959 | -0.3764 |
| Night F1 | -0.1798 | -1.4276 | -0.5275 |
| Day Recall | -1.6667 | -2.2222 | +0.2222 |
| Day Precision | +0.7270 | -0.8626 | +0.5391 |
| Day F1 | -0.5287 | -1.5517 | +0.3817 |

### Hard Mining so với Full Synthetic

| Metric | P1 | P2 | Personal |
|---|---:|---:|---:|
| Sample reduction (%) | 50 | 50 | 50 |
| Night Recall delta (pp) | 0.0000 | -3.3333 | 0.0000 |
| Night F1 delta (pp) | 0.0000 | -0.9402 | -0.8238 |
| Day F1 delta (pp) | -0.6651 | -1.4179 | +0.8730 |
| Day FPR delta (pp) | -1.1111 | +1.1111 | 0.0000 |
| ECE delta (pp) | -0.8465 | -1.1930 | -0.0024 |

Hard Mining duy trì Night Rain Recall bằng Full Synthetic
trên P1 và Personal nhưng thấp hơn trên P2.

Sau calibration, Hard Mining không vượt Random Sampling
về Night Rain Recall hoặc Night Rain F1 trên cả ba datasets.

Tuy nhiên, Hard Mining thường bảo vệ Day Clear F1 tốt hơn
khi tăng alpha trong các thực nghiệm cùng tỷ lệ trộn.

Cần phân biệt so sánh tại cùng alpha với so sánh operating
points được chọn riêng cho từng phương án.

## ST2.7. Kiểm chứng và tái lập

| Kiểm chứng bổ sung | Kết quả |
|---|---:|
| Basic Smoke Test | 13/13 PASS |
| Clean Pool Integration | 48/48 PASS |
| Statistics Verification | 29/29 PASS |
| Alpha Sweep Smoke Test | 20/20 PASS |
| P1 Integrated Consistency | 10/10 PASS |
| Independent Selection | 106/106 PASS |
| Independent Artifact | 245/245 PASS |
| P2 Integrated Consistency | 10/10 PASS |
| Personal Integrated Consistency | 10/10 PASS |
| Tổng cộng | 491/491 PASS |

Các kiểm tra bổ sung có nội dung chồng lặp, không phải
official tests hoặc kết quả chấm điểm của giảng viên.

Independent Selection sử dụng Python sorted và khóa
(distance, original_index) để đối chiếu thuật toán.

Independent Artifact tái tạo xác suất det-v1, kiểm tra
selected indices và sử dụng thư viện statistics để đối chiếu
mean, sample standard deviation và delta trên P1.

Tổng trọng số huấn luyện, ngân sách tuyển chọn và alpha grid
được kiểm tra nhất quán.

Tất cả 21 operating points trên ba datasets đều thỏa mãn
Day Clear FPR <= 0.05.

JSON artifacts được kiểm tra hợp lệ và PNG được kiểm tra
định dạng. FROZEN integrity đạt exit code 0.

Lệnh tái lập:

```bash
python -m stretch.hard_mining \
    --data tests/fixtures/P1 \
    --output stretch/st2_p1.json \
    --figure stretch/fig_st2_p1.png

python -m stretch.hard_mining \
    --data tests/fixtures/P2 \
    --output stretch/st2_p2.json \
    --figure stretch/fig_st2_p2.png

python -m stretch.hard_mining \
    --data data/my_data \
    --output stretch/st2_personal.json \
    --figure stretch/fig_st2_personal.png

```

Artifacts:

- `stretch/hard_mining.py`
- `stretch/st2_p1.json`
- `stretch/st2_p2.json`
- `stretch/st2_personal.json`
- `stretch/fig_st2_p1.png`
- `stretch/fig_st2_p2.png`
- `stretch/fig_st2_personal.png`

## ST2.8. Hạn chế và kết luận

Hard Mining giảm 50% số mẫu synthetic nhưng giữ nguyên
tổng ngân sách trọng số huấn luyện.

Không có phép đo runtime hoặc chi phí thực tế nên không
thể kết luận thời gian huấn luyện giảm 50%.

Việc chọn mẫu gần biên quyết định có thể làm giảm tính
đa dạng hoặc tăng selection bias. Mẫu có uncertainty cao
không nhất thiết hữu ích nhất đối với miền night_rain.

Đây là các giả thuyết giải thích kết quả, chưa được xác minh
bằng ablation study riêng.

Random Sampling chỉ sử dụng năm seeds. Mean và SD mô tả
biến thiên thực nghiệm, không chứng minh ý nghĩa thống kê.

Alpha và threshold được chọn trên honest validation.
Kết quả chưa được xác nhận bằng một tập test độc lập.

Các kiểm chứng độc lập vẫn tái sử dụng pipeline chuẩn bị
dữ liệu và detector head cho sẵn, không phải kiểm chứng
độc lập toàn bộ hệ thống.

### Kết luận

ST2 thực hiện đúng tuyển chọn 50% mẫu gần biên quyết định
và so sánh tại cùng ngân sách trọng số huấn luyện.

Trên Personal, Hard Mining giảm số mẫu synthetic từ
748 xuống 374, duy trì Night Rain Recall ở mức 90%,
cải thiện Day Clear F1 thêm 0.8730 pp so với Full Synthetic
nhưng giảm Night Rain F1 0.8238 pp.

Hard Mining có tiềm năng tiết kiệm số mẫu và bảo vệ hiệu năng
ban ngày, nhưng kết quả hiện tại không chứng minh Hard Mining
vượt Random Sampling về hiệu năng night_rain trên cả ba
bộ dữ liệu.
