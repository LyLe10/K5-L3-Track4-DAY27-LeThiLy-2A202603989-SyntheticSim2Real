"""CP4 · Đo khoảng cách Sim-to-Real từ log thật chưa gán nhãn và áp dụng Targeted Domain Randomization."""
from __future__ import annotations

import numpy as np


def channel_mean_std(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tính trung bình và độ lệch chuẩn riêng cho từng kênh đặc trưng (chiều D) của ma trận X (N, D).

    Độ lệch chuẩn mỗi kênh được chặn dưới bởi 1e-6 để tránh chia cho 0.
    """
    X = np.asarray(X, dtype=float)
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    std = np.maximum(std, 1e-6)
    return mean, std


def sanitize_sim_pool(
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
    max_abs: float = 20.0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Loại bỏ các khung mô phỏng bị lỗi render (chứa NaN, Inf hoặc giá trị gai nhiễu |x| > max_abs).

    Nếu không làm sạch trước, một khung chứa NaN/Inf hoặc gai ±48 sẽ phá hỏng toàn bộ thống kê
    `channel_mean_std` và làm hỏng quá trình huấn luyện.

    Trả về `(clean_embs, clean_labels, stats)` với `stats` gồm:
        `total`, `dropped_nonfinite`, `dropped_outlier`, `kept` (mẫu nonfinite ưu tiên đếm trước outlier).
    """
    X = np.asarray(sim_embs, dtype=float)
    y = np.asarray(sim_labels)

    total = len(X)

    # Bước 1: Phát hiện các mẫu chứa NaN hoặc Inf
    finite_mask = np.all(
        np.isfinite(X), axis=1
    )

    nonfinite_mask = ~finite_mask

    # Bước 2: Phát hiện outlier trên các mẫu hữu hạn
    # Nonfinite được ưu tiên phân loại trước outlier
    outlier_mask = (
        finite_mask
        & np.any(np.abs(X) > max_abs, axis=1)
    )

    # Bước 3: Xác định các mẫu hợp lệ
    keep_mask = ~(
        nonfinite_mask | outlier_mask
    )

    # Bước 4: Lọc embedding và label bằng cùng mask
    clean_embs = X[keep_mask]
    clean_labels = y[keep_mask]

    # Bước 5: Tổng hợp thống kê
    stats = {
        "total": int(total),
        "dropped_nonfinite": int(
            np.sum(nonfinite_mask)
        ),
        "dropped_outlier": int(
            np.sum(outlier_mask)
        ),
        "kept": int(np.sum(keep_mask)),
    }

    return clean_embs, clean_labels, stats

def estimate_real_gap(
    sim_embs: np.ndarray,
    real_unlabeled_embs: np.ndarray,
    zero_tol: float = 1e-6,
) -> dict:
    """Ước lượng thống kê khoảng cách Sim-to-Real từ tập đặc trưng đêm mưa thật chưa gán nhãn.

    Cần tính:
        1. `dropout_p` : tỷ lệ phần tử trong `real_unlabeled_embs` bị rớt tín hiệu (`|x| <= zero_tol`).
        2. `sim_mean`, `sim_std` : trung bình và độ lệch chuẩn từng kênh của `sim_embs` (dùng `channel_mean_std`).
        3. `real_active_mean`, `real_active_std` : trên từng kênh j = 0..D-1, lấy các phần tử chưa bị rớt
           (`|real_unlabeled_embs[:, j]| > zero_tol`) để tính mean và std (chặn dưới std >= 1e-6; nếu cả kênh đều rớt
           thì lấy 0.0 và 1.0). Lý do: khi áp dropout sau bước căn chỉnh, phân phối đầu ra sẽ khớp đúng log thật!
        4. `mean_l2_gap` : chuẩn L2 `||real_active_mean - sim_mean||_2`.

    Trả về dict chứa các khoá trên.
    """
    S = np.asarray(sim_embs, dtype=float)
    R = np.asarray(real_unlabeled_embs, dtype=float)

    # Bước 1: Ước lượng xác suất mất tín hiệu
    dropout_mask = np.abs(R) <= zero_tol

    dropout_p = float(np.mean(dropout_mask))

    # Bước 2: Thống kê từng kênh của simulation
    sim_mean, sim_std = channel_mean_std(S)

    # Bước 3: Thống kê từng kênh real,
    # chỉ sử dụng các phần tử active
    D = R.shape[1]

    real_active_mean = np.zeros(D, dtype=float)
    real_active_std = np.ones(D, dtype=float)

    for j in range(D):

        active_values = R[
            ~dropout_mask[:, j], j
        ]

        if active_values.size > 0:

            real_active_mean[j] = np.mean(
                active_values
            )

            real_active_std[j] = max(
                float(np.std(active_values)),
                1e-6,
            )

        # Nếu không có phần tử active:
        # giữ mean = 0.0 và std = 1.0

    # Bước 4: Tính khoảng cách giữa hai vector mean
    mean_l2_gap = float(
        np.linalg.norm(
            real_active_mean - sim_mean
        )
    )

    # Bước 5: Trả về thống kê theo contract
    return {
        "dropout_p": dropout_p,
        "sim_mean": sim_mean,
        "sim_std": sim_std,
        "real_active_mean": real_active_mean,
        "real_active_std": real_active_std,
        "mean_l2_gap": mean_l2_gap,
    }


def apply_targeted_dr(
    sim_embs: np.ndarray,
    gap_stats: dict,
    seed: int = 0,
    jitter_range: float = 0.15,
) -> np.ndarray:
    """Biến đổi đặc trưng mô phỏng sang miền thật kèm Domain Randomization có mục tiêu (Targeted DR).

    Các bước với `rng = np.random.default_rng(seed)` trên `S = np.asarray(sim_embs, dtype=float)`:
        1. Chuẩn hoá theo kênh: `Z = (S - sim_mean) / sim_std`.
        2. Lấy hệ số co giãn ngẫu nhiên `scale = rng.uniform(1.0 - jitter_range, 1.0 + jitter_range, size=S.shape)`
           và độ dịch ngẫu nhiên `shift = rng.normal(0.0, jitter_range, size=S.shape) * real_active_std`.
        3. Đưa sang miền thật: `X = Z * (real_active_std * scale) + real_active_mean + shift`.
        4. Giả lập rớt tín hiệu cảm biến: lấy `drop_mask = rng.random(S.shape) < dropout_p`, gán `X[drop_mask] = 0.0`.
        5. Trả về `X` (kiểu float).
    """
    S = np.asarray(sim_embs, dtype=float)

    rng = np.random.default_rng(seed)

    # Lấy thống kê đã ước lượng
    sim_mean = gap_stats["sim_mean"]
    sim_std = gap_stats["sim_std"]

    real_active_mean = gap_stats["real_active_mean"]
    real_active_std = gap_stats["real_active_std"]

    dropout_p = gap_stats["dropout_p"]

    # Bước 1: Chuẩn hóa simulation theo từng kênh
    Z = (S - sim_mean) / sim_std

    # Bước 2: Sinh random scale
    scale = rng.uniform(
        1.0 - jitter_range,
        1.0 + jitter_range,
        size=S.shape,
    )

    # Sinh random shift theo độ lệch chuẩn real
    shift = rng.normal(
        0.0,
        jitter_range,
        size=S.shape,
    ) * real_active_std

    # Bước 3: Căn chỉnh sang target domain
    X = (
        Z * (real_active_std * scale)
        + real_active_mean
        + shift
    )

    # Bước 4: Giả lập sensor dropout
    drop_mask = (
        rng.random(S.shape) < dropout_p
    )

    X[drop_mask] = 0.0

    return X
