# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng: ChatGPT.
- Mục đích sử dụng:

  - Hỗ trợ phân tích yêu cầu, rubric, checkpoint
    và hợp đồng giao diện của bài lab.
  - Giải thích scene leakage, Label Trust, cosine
    similarity, Kish ESS, Domain Randomization,
    uncertainty sampling, guardrail và ECE.
  - Trực tiếp hỗ trợ xây dựng implementation
    trong starter/ và stretch/.
  - Đề xuất mã kiểm thử, script kiểm chứng,
    phân tích kết quả và sửa lỗi.
  - Hỗ trợ soạn dự đoán ban đầu, REPORT.md,
    STRETCH.md và REFLECTION.md.
  - Hướng dẫn kiểm tra Git, SHA-256 và chuẩn bị
    hồ sơ nộp bài.

Phạm vi hỗ trợ thực tế có bao gồm việc AI cung cấp
mã triển khai trực tiếp, vượt quá phạm vi hỗ trợ
tra cứu cú pháp, giải thích khái niệm và đọc lỗi
pytest được mô tả trong RULES.md.

Tôi trực tiếp thực hiện các lệnh trên môi trường
WSL, kiểm tra kết quả thực thi và đối chiếu các
artifacts được sinh ra. Các script kiểm chứng
cũng có sự hỗ trợ của AI, vì vậy không khẳng định
toàn bộ mã nguồn và kiểm thử do tôi tự viết.

## 2. Kiểm chứng độc lập

### 2.1. Kiểm chứng lỗi schema của CP2

Implementation ban đầu do AI hỗ trợ sử dụng:

    total = len(gen_pack["label"])

Các public pytest của CP2 và pipeline trên dữ
liệu đầy đủ đều đạt. Tuy nhiên, khi chạy
python evaluate.py, tiêu chí R2.filter_label_trust
phát sinh KeyError: 'label', làm mất 3 điểm.

Tôi đọc lại implementation và trường hợp kiểm
thử trong evaluate.py, xác định evaluator chỉ
truyền prompt_boxes, verifier_boxes,
verifier_scores và ghost_count.

Với sự hỗ trợ của AI, sửa tối thiểu thành:

    total = len(prompt_boxes)

Sau đó tôi trực tiếp chạy kiểm thử với dictionary
không có trường label. Kết quả:

- Keep mask: [True, False, False, False].
- Total: 4.
- Kept: 1.
- Retention rate: 0,25.
- Dropped missing: 1.
- Dropped low IoU: 1.
- Dropped ghost: 1.

Kết quả giống nhau khi bổ sung hoặc bỏ trường
label khỏi dictionary đầu vào.

### 2.2. Kiểm chứng regression

Để kiểm tra bản sửa không ảnh hưởng đến các
thực nghiệm trước đó, tôi chạy script so sánh
implementation trước và sau khi sửa trên grid
21 x 21 ngưỡng của ba bộ dữ liệu:

- P1: 441/441 PASS.
- P2: 441/441 PASS.
- Personal: 441/441 PASS.
- Tổng: 1323/1323 PASS.

Toàn bộ keep_mask và filter report giống nhau.

Đây là kiểm chứng tương đương tại cấp hàm lọc,
không phải chạy lại toàn bộ pipeline ST1 và ST2.

### 2.3. Kiểm chứng artifacts và evaluator

Sau khi sửa CP2:

- python run.py check CP2: 3/3 tests PASS.
- python evaluate.py: 55/70 điểm Public.
- Exit code của evaluator: 0.
- python run.py all: CP1-CP5 đều ĐẠT.
- Evidence SHA-256: 10/10 không thay đổi.
- Starter và evidence hash: 16/16 PASS.
- FROZEN integrity: exit code 0.
- git diff --check: exit code 0.

Bản sửa được commit tại f9a08f6, chỉ thay đổi
một dòng trong starter/label_trust.py.

Open Challenge build_v2_recipe chưa được triển
khai theo phạm vi lựa chọn. Điểm Public không
đồng nghĩa với điểm chính thức của giảng viên.

### 2.4. Những điểm cần lưu ý khi sử dụng AI

AI đã hỗ trợ một implementation có lỗi phụ
thuộc không cần thiết vào trường label. Các
kiểm thử ban đầu cũng chưa bao phủ schema
tối giản, mặc dù đã đạt public pytest.

Ngoài ra, trong quá trình hướng dẫn CP1, AI
ban đầu dự kiến artifact sẽ xuất hiện sau
lệnh check CP1. Sau khi đối chiếu CLI và
CHECKPOINTS.md, đã xác định artifacts được
sinh bằng python run.py all.

Hai trường hợp cho thấy cần đối chiếu mã do AI
đề xuất với hợp đồng giao diện, CLI thực tế và
nhiều trường hợp kiểm thử, thay vì chỉ dựa vào
một kết quả PASS.

Kết quả ST2 cũng không cho thấy hard mining
vượt random sampling về Recall đêm mưa sau
calibration trên cả ba bộ dữ liệu. Vì vậy,
không nên điều chỉnh kết luận theo kỳ vọng
ban đầu khi số liệu không ủng hộ.

Ứng viên det-v2 cải thiện Recall đêm mưa nhưng
Day Clear Recall sau calibration giảm 5 điểm
phần trăm, vượt mức bảo vệ 4 điểm phần trăm
của bước chọn alpha. ECE cũng tăng so với
det-v1. Các hạn chế này cần được kiểm định
lại trước khi phát hành.

Tôi chịu trách nhiệm đọc hiểu implementation,
đối chiếu số liệu và giải thích các quyết định
kỹ thuật khi được yêu cầu vấn đáp.
