"""CP3 · Khử mẫu gần trùng, chống rò rỉ tập kiểm định và tính cỡ mẫu hiệu dụng (ESS)."""
from __future__ import annotations

import numpy as np


def cosine_sim_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Tính ma trận độ tương đồng cosine kích thước (N, M) giữa A (N, D) và B (M, D).

    An toàn với vector không (chia cho max(||v||_2, 1e-12)).
    Ví dụ: A = [[1, 0]], B = [[1, 1], [0, 2]] -> [[0.707107, 0.0]].
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)

    # Tính L2 norm của từng embedding
    norm_A = np.linalg.norm(
        A,
        axis=1,
        keepdims=True,
    )

    norm_B = np.linalg.norm(
        B,
        axis=1,
        keepdims=True,
    )

    # Chuẩn hóa an toàn với zero vector
    A_normalized = A / np.maximum(norm_A, 1e-12)
    B_normalized = B / np.maximum(norm_B, 1e-12)

    # Ma trận cosine similarity (N, M)
    similarity = A_normalized @ B_normalized.T

    return similarity


def dedup_and_decontaminate(
    embs: np.ndarray,
    candidate_mask: np.ndarray,
    val_embs: np.ndarray,
    dup_thresh: float = 0.95,
    leak_thresh: float = 0.95,
) -> tuple[np.ndarray, dict]:
    """Khử rò rỉ sang tập kiểm định thật (decontamination) và khử trùng lặp nội bộ (near-dedup).

    Quy tắc theo thứ tự trên các mẫu có `candidate_mask[i] == True`:
        1. Chống rò rỉ: nếu độ tương đồng cosine lớn nhất giữa mẫu i và `val_embs` >= `leak_thresh`
           (khi `len(val_embs) > 0`), loại mẫu i và tăng `dropped_val_leak`.
        2. Khử trùng lặp tham lam theo thứ tự chỉ số tăng dần: duyệt các ứng viên còn lại,
           giữ mẫu i nếu chưa có mẫu nào đã giữ trước đó có cosine similarity với i >= `dup_thresh`;
           ngược lại loại mẫu i và tăng `dropped_duplicate`.

    Trả về `(final_keep_mask, stats)` với `stats` gồm:
        `candidates_in`, `dropped_val_leak`, `dropped_duplicate`, `kept_final`.
    """
    embs = np.asarray(embs, dtype=float)
    val_embs = np.asarray(val_embs, dtype=float)
    candidate_mask = np.asarray(candidate_mask, dtype=bool)

    # Các ứng viên đã vượt qua CP2
    candidate_indices = np.flatnonzero(candidate_mask)

    candidates_in = int(len(candidate_indices))

    dropped_val_leak = 0
    dropped_duplicate = 0

    final_keep_mask = np.zeros(
        len(embs),
        dtype=bool,
    )

    # ==========================================
    # Stage 1: Decontamination
    # ==========================================

    if len(candidate_indices) > 0 and len(val_embs) > 0:

        sim_to_val = cosine_sim_matrix(
            embs[candidate_indices],
            val_embs,
        )

        max_sim_to_val = np.max(
            sim_to_val,
            axis=1,
        )

        leak_mask = max_sim_to_val >= leak_thresh

        dropped_val_leak = int(np.sum(leak_mask))

        remaining_indices = candidate_indices[~leak_mask]

    else:
        remaining_indices = candidate_indices

    # ==========================================
    # Stage 2: Greedy Deduplication
    # ==========================================

    kept_indices = []

    for idx in remaining_indices:

        if len(kept_indices) > 0:

            sim_to_kept = cosine_sim_matrix(
                embs[idx:idx + 1],
                embs[kept_indices],
            )

            if np.any(sim_to_kept >= dup_thresh):
                dropped_duplicate += 1
                continue

        kept_indices.append(int(idx))

        final_keep_mask[idx] = True

    # ==========================================
    # Statistics
    # ==========================================

    stats = {
        "candidates_in": candidates_in,
        "dropped_val_leak": dropped_val_leak,
        "dropped_duplicate": dropped_duplicate,
        "kept_final": int(np.sum(final_keep_mask)),
    }

    return final_keep_mask, stats


def effective_sample_size(weights: np.ndarray) -> float:
    """Tính cỡ mẫu hiệu dụng Kish: ESS = (sum w_i)^2 / sum(w_i^2) cho trọng số không âm.

    Ví dụ (Slide 95): 980 mẫu trọng số 1 và 20 mẫu hiếm lặp lại ×10 (trọng số 10):
    tổng số lượt mẫu = 1180, nhưng sum(w^2) = 980 + 2000 = 2980 -> ESS = 1180^2 / 2980 ≈ 467.25.
    Trả về 0.0 nếu mảng rỗng hoặc tổng trọng số <= 0.
    """
    weights = np.asarray(weights, dtype=float)

    # Xử lý mảng rỗng
    if weights.size == 0:
        return 0.0

    # Tổng trọng số
    total_weight = np.sum(weights)

    if total_weight <= 0:
        return 0.0

    # Tổng bình phương trọng số
    squared_weight_sum = np.sum(weights ** 2)

    if squared_weight_sum <= 0:
        return 0.0

    # Kish Effective Sample Size
    ess = total_weight ** 2 / squared_weight_sum

    return float(ess)

def select_informative_budget(
    labels: np.ndarray,
    v1_probs: np.ndarray,
    keep_mask: np.ndarray,
    budget_k: int = 120,
    min_class_ratio: float = 0.40,
) -> np.ndarray:
    """Chọn tối đa `budget_k` mẫu hữu ích nhất (bất định cao nhất) từ các mẫu đã qua lọc `keep_mask`,
    đồng thời bảo đảm cân bằng lớp (Active / Hard-Example Curation dưới ngân sách cố định).

    Độ bất định của mẫu i dưới model hiện tại `v1`: `u_i = 1.0 - |2 * p_i - 1.0|` (cao nhất bằng 1.0 khi p = 0.5).
    Quy tắc chọn tất định:
        1. Chỉ xét các chỉ số `i` có `keep_mask[i] == True`. Nếu tổng số ứng viên <= `budget_k`, giữ toàn bộ.
        2. Tách ứng viên thành 2 nhóm `pos` (`label == 1`) và `neg` (`label == 0`), mỗi nhóm sắp xếp theo
           `u_i` GIẢM DẦN (hoà thì chỉ số `i` nhỏ hơn đứng trước).
        3. Định mức tối thiểu mỗi lớp: `q = int(math.floor(budget_k * min_class_ratio))`.
           Lấy trước tối đa `q` mẫu đầu từ `pos` và tối đa `q` mẫu đầu từ `neg`.
        4. Phần ngân sách còn dư (`budget_k - len(chosen)`) lấy tiếp từ các ứng viên chưa chọn của cả hai lớp
           theo `u_i` GIẢM DẦN (hoà thì chỉ số `i` nhỏ hơn đứng trước).
        5. Trả về mảng bool `selected_mask` dài bằng `len(labels)`.
    """
    labels = np.asarray(labels)
    v1_probs = np.asarray(v1_probs, dtype=float)
    keep_mask = np.asarray(keep_mask, dtype=bool)

    selected_mask = np.zeros(len(labels), dtype=bool)

    # Chỉ xét các ứng viên đã vượt qua bước lọc
    candidate_indices = np.flatnonzero(keep_mask)

    # Không có ngân sách hoặc không có ứng viên
    if budget_k <= 0 or len(candidate_indices) == 0:
        return selected_mask

    # Nếu đủ ngân sách, giữ toàn bộ ứng viên
    if len(candidate_indices) <= budget_k:
        return keep_mask.copy()

    # Tính độ bất định
    uncertainty = 1.0 - np.abs(2.0 * v1_probs - 1.0)

    # Tách ứng viên theo lớp
    pos_indices = candidate_indices[
        labels[candidate_indices] == 1
    ]

    neg_indices = candidate_indices[
        labels[candidate_indices] == 0
    ]

    # Sắp xếp uncertainty giảm dần.
    # Nếu bằng nhau, ưu tiên chỉ số nhỏ hơn.
    def rank_indices(indices):
        order = np.lexsort(
            (indices, -uncertainty[indices])
        )
        return indices[order]

    pos_ranked = rank_indices(pos_indices)
    neg_ranked = rank_indices(neg_indices)

    # Định mức tối thiểu mỗi lớp
    q = int(np.floor(budget_k * min_class_ratio))

    # Chọn trước các mẫu theo định mức
    selected_mask[pos_ranked[:q]] = True
    selected_mask[neg_ranked[:q]] = True

    # Tính ngân sách còn lại
    remaining_budget = budget_k - int(
        np.sum(selected_mask)
    )

    # Lấy các ứng viên chưa được chọn
    if remaining_budget > 0:

        remaining_indices = candidate_indices[
            ~selected_mask[candidate_indices]
        ]

        remaining_ranked = rank_indices(
            remaining_indices
        )

        selected_mask[
            remaining_ranked[:remaining_budget]
        ] = True

    return selected_mask
