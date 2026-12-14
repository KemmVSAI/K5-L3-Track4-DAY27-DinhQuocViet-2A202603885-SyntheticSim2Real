"""CP4 · Đo khoảng cách Sim-to-Real từ log thật chưa gán nhãn và áp dụng Targeted Domain Randomization."""
from __future__ import annotations

import numpy as np


def channel_mean_std(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tính trung bình và độ lệch chuẩn riêng cho từng kênh đặc trưng (chiều D) của ma trận X (N, D).

    Độ lệch chuẩn mỗi kênh được chặn dưới bởi 1e-6 để tránh chia cho 0.
    """
    X = np.asarray(X, dtype=float)
    # B3 (đã sửa): tính mean/std riêng cho TỪNG kênh (axis=0), bản cũ gộp cả ma trận thành 1 con số.
    mean = X.mean(axis=0)
    std = np.maximum(X.std(axis=0), 1e-6)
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
    sim_embs = np.asarray(sim_embs, dtype=float)
    sim_labels = np.asarray(sim_labels)

    total = len(sim_embs)
    # Kiểm tra isfinite TRƯỚC khi so sánh |x| với max_abs (NaN/Inf không thuộc nhóm outlier)
    is_finite = np.all(np.isfinite(sim_embs), axis=1)
    max_abs_per_row = np.max(np.abs(sim_embs), axis=1)
    # np.abs(nan) -> nan; so sánh với nan trả False nên an toàn, nhưng chặn rõ để tránh cảnh báo
    with np.errstate(invalid="ignore"):
        is_outlier = is_finite & (max_abs_per_row > max_abs)

    keep_mask = is_finite & ~is_outlier
    clean_embs = sim_embs[keep_mask]
    clean_labels = sim_labels[keep_mask]

    stats = {
        "total": int(total),
        "dropped_nonfinite": int(np.sum(~is_finite)),
        "dropped_outlier": int(np.sum(is_outlier)),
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
    sim_embs = np.asarray(sim_embs, dtype=float)
    real_embs = np.asarray(real_unlabeled_embs, dtype=float)

    # 1. Tỷ lệ phần tử bị rớt tín hiệu trong log thật
    dropout_p = float(np.mean(np.abs(real_embs) <= zero_tol))

    # 2. Thống kê kênh của sim (dùng channel_mean_std đã sửa B3)
    sim_mean, sim_std = channel_mean_std(sim_embs)

    # 3. Thống kê của real trên phần tử CHƯA rớt (|x| > zero_tol), tách riêng từng kênh
    d = real_embs.shape[1]
    active_mask = np.abs(real_embs) > zero_tol
    real_active_mean = np.zeros(d, dtype=float)
    real_active_std = np.ones(d, dtype=float)
    for j in range(d):
        vals = real_embs[active_mask[:, j], j]
        if len(vals) > 0:
            real_active_mean[j] = float(np.mean(vals))
            real_active_std[j] = max(float(np.std(vals)), 1e-6)
        # nếu cả kênh đều rớt: giữ mean = 0.0, std = 1.0 (đã khởi tạo)

    # 4. Khoảng cách L2 giữa tâm sim và tâm real (phần active)
    mean_l2_gap = float(np.linalg.norm(real_active_mean - sim_mean))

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

    sim_mean = np.asarray(gap_stats["sim_mean"], dtype=float)
    sim_std = np.asarray(gap_stats["sim_std"], dtype=float)
    real_active_mean = np.asarray(gap_stats["real_active_mean"], dtype=float)
    real_active_std = np.asarray(gap_stats["real_active_std"], dtype=float)
    dropout_p = float(gap_stats["dropout_p"])

    # 1. Chuẩn hoá theo kênh
    Z = (S - sim_mean) / sim_std

    # 2. Hệ số co giãn và độ dịch ngẫu nhiên
    scale = rng.uniform(1.0 - jitter_range, 1.0 + jitter_range, size=S.shape)
    shift = rng.normal(0.0, jitter_range, size=S.shape) * real_active_std

    # 3. Đưa sang miền thật
    X = Z * (real_active_std * scale) + real_active_mean + shift

    # 4. Giả lập rớt tín hiệu cảm biến
    drop_mask = rng.random(S.shape) < dropout_p
    X[drop_mask] = 0.0

    return X.astype(float)
