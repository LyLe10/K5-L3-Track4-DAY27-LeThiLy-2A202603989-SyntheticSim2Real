"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09).

    Chia đoạn [0, 1] thành `n_bins` khoảng đều nhau. Với mỗi khoảng b có `n_b > 0` mẫu:
        `ECE = sum_b (n_b / N) * |acc(b) - conf(b)|`
    trong đó `acc(b)` là tỷ lệ nhãn thật y=1 trong khoảng b, `conf(b)` là xác suất dự đoán trung bình trong khoảng b.
    Lưu ý: phải nhân trọng số `n_b / N` cho từng khoảng, KHÔNG lấy trung bình cộng đều qua các khoảng!
    """
    y = np.asarray(y_true, dtype=float).ravel()

    p = np.clip(
        np.asarray(y_prob, dtype=float).ravel(),
        0.0,
        1.0,
    )

    n = len(y)

    if n == 0:
        return 0.0

    edges = np.linspace(
        0.0, 1.0, n_bins + 1
    )

    ece = 0.0

    for i in range(n_bins):

        lo, hi = edges[i], edges[i + 1]

        # Bin cuối cùng chứa cả xác suất 1.0
        m = (
            (p >= lo)
            & (p <= hi if i == n_bins - 1 else p < hi)
        )

        n_b = int(np.sum(m))

        if n_b > 0:

            acc = float(np.mean(y[m]))
            conf = float(np.mean(p[m]))

            bin_error = abs(acc - conf)

            bin_weight = n_b / n

            ece += bin_weight * bin_error

    return float(ece)


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`.

    Quy tắc (Slide 76 & 80 — so sánh cùng ngân sách cập nhật):
        - `alpha` phải nằm trong [0.0, 0.95] (ném `ValueError` nếu nằm ngoài đoạn).
        - Nếu `alpha <= 0.0` hoặc `len(synth_y) == 0`:
          trả về `(real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float))`.
        - Nếu `alpha > 0.0` và `len(synth_y) > 0`:
          ghép nối `[real_X, synth_X]` và `[real_y, synth_y]` với trọng số sao cho tổng trọng số thật bằng
          `(1 - alpha) * B` và tổng trọng số tổng hợp bằng `alpha * B` (phân đều trong mỗi nguồn).
    """
     # Bước 1: Kiểm tra alpha hợp lệ
    if not (0.0 <= alpha <= 0.95):
        raise ValueError(
            "alpha must be in [0.0, 0.95]"
        )

    # Bước 2: Xác định ngân sách huấn luyện
    n_real = len(real_y)
    n_synth = len(synth_y)

    B = float(n_real)

    # Bước 3: Trường hợp chỉ sử dụng dữ liệu thật
    if alpha <= 0.0 or n_synth == 0:
        return (
            real_X.copy(),
            real_y.copy(),
            np.ones(n_real, dtype=float),
        )

    # Bước 4: Ghép embedding và label
    X_mix = np.vstack(
        [real_X, synth_X]
    )

    y_mix = np.concatenate(
        [real_y, synth_y]
    )

    # Bước 5: Phân bổ trọng số dữ liệu thật
    w_real = np.full(
        n_real,
        1.0 - alpha,
        dtype=float,
    )

    # Bước 6: Phân bổ trọng số dữ liệu tổng hợp
    w_synth = np.full(
        n_synth,
        alpha * B / n_synth,
        dtype=float,
    )

    # Bước 7: Ghép vector trọng số
    w_mix = np.concatenate(
        [w_real, w_synth]
    )

    return X_mix, y_mix, w_mix


def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày.

    Mỗi phần tử trong `sweep_rows` là một dict có:
        `{"alpha": float, "day_clear_f1": float, "day_clear_recall": float, "night_rain_recall": float}`.
    (Nếu bản ghi không có `day_clear_f1`, dùng `day_clear_recall` làm chỉ số bảo vệ thay thế.)

    Quy tắc:
        1. Dòng gốc (baseline) là dòng có `alpha` nhỏ nhất (thường là `0.0`).
        2. Ngưỡng bảo vệ ban ngày: chỉ số bảo vệ `guard = day_clear_f1` không được tụt quá `max_day_drop`
           so với dòng gốc (`guard + 1e-12 >= base_guard - max_day_drop`), VÀ `day_clear_recall` cũng không tụt quá `max_day_drop`.
        3. Trong các dòng hợp lệ (`eligible`), chọn dòng có `night_rain_recall` lớn nhất; nếu hoà (chênh <= 1e-9),
           ưu tiên `alpha` nhỏ hơn.

    Trả về dict gồm:
        `selected_alpha`, `baseline_day_clear_f1`, `min_allowed_day_clear_f1`,
        `selected_night_rain_recall`, `selected_day_clear_f1`, `selected_day_clear_recall`,
        `eligible_alphas`, `rejected_alphas`.
    """
    if not sweep_rows:
        raise ValueError("sweep_rows must not be empty")

    # 1. Sắp xếp alpha tăng dần
    rows = sorted(
        sweep_rows,
        key=lambda row: float(row["alpha"]),
    )

    # 2. Lấy baseline có alpha nhỏ nhất
    baseline = rows[0]

    def day_f1(row):
        return float(
            row.get(
                "day_clear_f1",
                row["day_clear_recall"],
            )
        )

    baseline_f1 = day_f1(baseline)

    baseline_recall = float(
        baseline["day_clear_recall"]
    )

    # 3. Xác định hai ngưỡng bảo vệ
    min_f1 = baseline_f1 - max_day_drop

    min_recall = baseline_recall - max_day_drop

    # 4. Phân loại các tỷ lệ alpha
    eligible = []
    rejected = []

    for row in rows:

        current_f1 = day_f1(row)

        current_recall = float(
            row["day_clear_recall"]
        )

        f1_ok = current_f1 + 1e-12 >= min_f1

        recall_ok = (
            current_recall + 1e-12 >= min_recall
        )

        if f1_ok and recall_ok:
            eligible.append(row)
        else:
            rejected.append(row)

    # 5. Tìm Night Rain Recall cao nhất
    best_night_recall = max(
        float(row["night_rain_recall"])
        for row in eligible
    )

    # 6. Xử lý trường hợp bằng nhau
    tied = [
        row
        for row in eligible
        if abs(
            float(row["night_rain_recall"])
            - best_night_recall
        ) <= 1e-9
    ]

    selected = min(
        tied,
        key=lambda row: float(row["alpha"]),
    )

    # 7. Trả kết quả theo contract
    return {
        "selected_alpha":
            float(selected["alpha"]),

        "baseline_day_clear_f1":
            baseline_f1,

        "min_allowed_day_clear_f1":
            min_f1,

        "selected_night_rain_recall":
            float(selected["night_rain_recall"]),

        "selected_day_clear_f1":
            day_f1(selected),

        "selected_day_clear_recall":
            float(selected["day_clear_recall"]),

        "eligible_alphas": [
            float(row["alpha"])
            for row in eligible
        ],

        "rejected_alphas": [
            float(row["alpha"])
            for row in rejected
        ],
    }


def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật.

    Mục tiêu: tối đa hoá F1 trên lát cắt `night_rain` (mã 3) với ràng buộc tỷ lệ báo động giả ban ngày
    (`FPR = FP / (FP + TN)` trên `day_clear`, mã 0) phải `<= max_day_fpr`.
    Nếu không ngưỡng nào thoả `max_day_fpr`, chọn ngưỡng có `day_clear_fpr` nhỏ nhất.
    Khi hoà F1 đêm mưa (chênh <= 1e-9), ưu tiên ngưỡng gần `0.50` hơn.

    Trả về dict: `{"threshold": float, "night_rain_f1": float, "night_rain_recall": float, "day_clear_fpr": float}`.
    """
    y = np.asarray(y_true).ravel()
    p = np.asarray(y_prob, dtype=float).ravel()
    slices = np.asarray(slice_ids).ravel()

    # 1. Xác định hai slice cần đánh giá
    day_mask = slices == 0
    night_mask = slices == 3

    y_day = y[day_mask]
    p_day = p[day_mask]

    y_night = y[night_mask]
    p_night = p[night_mask]

    rows = []

    # 2. Sweep 15 thresholds
    for t_int in range(15, 86, 5):

        threshold = t_int / 100.0

        pred_day = p_day >= threshold
        pred_night = p_night >= threshold

        # 3. Day Clear confusion counts
        day_fp = int(np.sum(
            (y_day == 0) & pred_day
        ))

        day_tn = int(np.sum(
            (y_day == 0) & ~pred_day
        ))

        day_fpr = (
            day_fp / max(1, day_fp + day_tn)
        )

        # 4. Night Rain confusion counts
        night_tp = int(np.sum(
            (y_night == 1) & pred_night
        ))

        night_fp = int(np.sum(
            (y_night == 0) & pred_night
        ))

        night_fn = int(np.sum(
            (y_night == 1) & ~pred_night
        ))

        night_recall = (
            night_tp
            / max(1, night_tp + night_fn)
        )

        night_f1 = (
            2 * night_tp
            / max(
                1,
                2 * night_tp + night_fp + night_fn,
            )
        )

        rows.append({
            "threshold": float(threshold),
            "night_rain_f1": float(night_f1),
            "night_rain_recall": float(night_recall),
            "day_clear_fpr": float(day_fpr),
        })

    # 5. Giữ các threshold đạt Day FPR guardrail
    eligible = [
        row for row in rows
        if row["day_clear_fpr"] <= max_day_fpr
    ]

    # 6. Fallback nếu không có threshold hợp lệ
    if not eligible:

        min_fpr = min(
            row["day_clear_fpr"]
            for row in rows
        )

        eligible = [
            row for row in rows
            if row["day_clear_fpr"] == min_fpr
        ]

    # 7. Tìm Night Rain F1 cao nhất
    best_f1 = max(
        row["night_rain_f1"]
        for row in eligible
    )

    tied = [
        row for row in eligible
        if abs(
            row["night_rain_f1"] - best_f1
        ) <= 1e-9
    ]

    # 8. Ưu tiên threshold gần 0.50 nhất
    # Nếu cùng khoảng cách, chọn threshold nhỏ hơn
    selected = min(
        tied,
        key=lambda row: (
            abs(round(row["threshold"] * 100) - 50),
            row["threshold"],
        ),
    )

    return selected


def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế trọn gói công thức huấn luyện `det-v2`.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói dữ liệu ẩn (`t4d27-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống vận hành khắc nghiệt hơn nhiều so với dữ liệu mẫu (có thể gặp tỷ lệ nhiễu nhãn
        ảo giác cao hơn, dữ liệu sim hỏng nặng hơn, lệch lớp cực đoan, độ rớt cảm biến cao hoặc nhóm ban ngày
        rất nhạy với báo động giả).

    Nhiệm vụ:
        Từ dữ liệu đầu vào (được phép dùng mọi hàm đã viết ở `starter/` và `lib.model.train_detector_head`),
        hãy tự thiết kế chiến lược làm sạch, cân bằng, thích nghi miền, trộn dữ liệu và hiệu chuẩn ngưỡng
        để trả về một bộ tham số mô hình tổng quát tốt trên tập kiểm tra ẩn chưa biết trước:
            `{"w": np.ndarray (D,), "b": float, "threshold": float}`

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        - Tối đa hoá `night_rain` F1 trên tập kiểm tra ẩn,
        - Bảo vệ `day_clear` F1 không tụt quá ngưỡng,
        - Giữ sai số hiệu chuẩn `ECE` thấp (không đoán quá tự tin sai lệch).
    """
    raise NotImplementedError("TODO CP5: build_v2_recipe")
