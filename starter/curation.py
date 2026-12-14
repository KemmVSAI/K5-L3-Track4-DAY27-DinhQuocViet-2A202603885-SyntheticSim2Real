"""CP3 · Khử mẫu gần trùng, chống rò rỉ tập kiểm định và tính cỡ mẫu hiệu dụng (ESS)."""
from __future__ import annotations

import math

import numpy as np


def cosine_sim_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Tính ma trận độ tương đồng cosine kích thước (N, M) giữa A (N, D) và B (M, D).

    An toàn với vector không (chia cho max(||v||_2, 1e-12)).
    Ví dụ: A = [[1, 0]], B = [[1, 1], [0, 2]] -> [[0.707107, 0.0]].
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    norm_a = np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    norm_b = np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
    return (A / norm_a) @ (B / norm_b).T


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
    candidate_mask = np.asarray(candidate_mask, dtype=bool)
    val_embs = np.asarray(val_embs, dtype=float)

    n = len(embs)
    final_keep_mask = candidate_mask.copy()
    candidates_idx = np.where(candidate_mask)[0]
    dropped_val_leak = 0
    dropped_duplicate = 0

    # 1. Chống rò rỉ sang tập kiểm định: so với TẤT CẢ mẫu val (nếu có)
    if len(val_embs) > 0 and len(candidates_idx) > 0:
        sim_to_val = cosine_sim_matrix(embs[candidates_idx], val_embs)
        leak_local = np.max(sim_to_val, axis=1) >= leak_thresh
        leak_idx = candidates_idx[leak_local]
        final_keep_mask[leak_idx] = False
        dropped_val_leak = int(len(leak_idx))

    # 2. Khử trùng lặp tham lam theo thứ tự chỉ số tăng dần:
    #    chỉ so mẫu ứng viên với các mẫu ĐÃ GIỮ trước đó (không so với mẫu đã bị loại)
    kept_embs: list[np.ndarray] = []
    for i in range(n):
        if not final_keep_mask[i]:
            continue
        if kept_embs:
            sims = np.array([float(np.dot(embs[i], k) /
                                   (max(float(np.linalg.norm(embs[i])), 1e-12) *
                                    max(float(np.linalg.norm(k)), 1e-12)))
                             for k in kept_embs])
            if float(np.max(sims)) >= dup_thresh:
                final_keep_mask[i] = False
                dropped_duplicate += 1
                continue
        kept_embs.append(embs[i])

    stats = {
        "candidates_in": int(len(candidates_idx)),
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
    w = np.asarray(weights, dtype=float).ravel()
    if len(w) == 0:
        return 0.0
    total = float(np.sum(w))
    if total <= 0.0:
        return 0.0
    return float(total ** 2 / np.sum(w ** 2))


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
    probs = np.asarray(v1_probs, dtype=float)
    keep_mask = np.asarray(keep_mask, dtype=bool)

    n = len(labels)
    selected_mask = np.zeros(n, dtype=bool)

    # Độ bất định: cao nhất khi p gần 0.5
    uncertainty = 1.0 - np.abs(2.0 * probs - 1.0)

    # 1. Chỉ xét các ứng viên đã qua lọc
    candidates = np.where(keep_mask)[0]
    if len(candidates) <= budget_k:
        selected_mask[candidates] = True
        return selected_mask

    pos = candidates[labels[candidates] == 1]
    neg = candidates[labels[candidates] == 0]

    # Sắp xếp theo u_i giảm dần; hoà thì chỉ số i nhỏ hơn đứng trước
    def _sort_by_uncertainty(idx_arr: np.ndarray) -> np.ndarray:
        order = sorted(idx_arr.tolist(), key=lambda i: (-uncertainty[i], i))
        return np.array(order, dtype=int)

    pos_sorted = _sort_by_uncertainty(pos)
    neg_sorted = _sort_by_uncertainty(neg)

    # 2-3. Định mức tối thiểu mỗi lớp: q = floor(budget_k * min_class_ratio)
    q = int(math.floor(budget_k * min_class_ratio))
    chosen: list[int] = pos_sorted[:q].tolist() + neg_sorted[:q].tolist()
    chosen_set = set(chosen)

    # 4. Ngân sách dư: lấy từ các ứng viên chưa chọn của cả hai lớp theo u giảm dần
    remaining = [i for i in _sort_by_uncertainty(np.concatenate([pos_sorted, neg_sorted]))
                 if i not in chosen_set]
    slots = budget_k - len(chosen)
    if slots > 0:
        chosen += remaining[:slots]

    selected_mask[np.array(chosen, dtype=int)] = True
    return selected_mask
