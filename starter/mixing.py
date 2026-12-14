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
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        n_b = int(np.sum(m))
        if n_b > 0:
            # B4 (đã sửa): nhân trọng số n_b / N cho từng khoảng; bản cũ lấy trung bình đều các bin.
            ece += (n_b / n) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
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
    if not (0.0 <= alpha <= 0.95):
        raise ValueError(f"alpha phải nằm trong [0.0, 0.95], nhận được {alpha}")

    real_X = np.asarray(real_X, dtype=float)
    real_y = np.asarray(real_y)
    synth_X = np.asarray(synth_X, dtype=float)
    synth_y = np.asarray(synth_y)

    B = float(len(real_y))

    if alpha <= 0.0 or len(synth_y) == 0:
        return real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float)

    # Tổng trọng số thật = (1 - alpha) * B, phân đều cho các mẫu thật
    w_real = np.full(len(real_y), (1.0 - alpha) * B / len(real_y), dtype=float)
    # Tổng trọng số tổng hợp = alpha * B, phân đều cho các mẫu tổng hợp
    w_synth = np.full(len(synth_y), alpha * B / len(synth_y), dtype=float)

    X_mix = np.vstack([real_X, synth_X])
    y_mix = np.concatenate([real_y, synth_y])
    w_mix = np.concatenate([w_real, w_synth])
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
        raise ValueError("sweep_rows rỗng")

    rows = sorted(sweep_rows, key=lambda r: float(r["alpha"]))

    # 1. Dòng gốc (baseline) là dòng có alpha nhỏ nhất
    base = rows[0]
    base_guard = float(base.get("day_clear_f1", base["day_clear_recall"]))
    base_day_recall = float(base["day_clear_recall"])

    eligible = []
    rejected = []
    for r in rows:
        a = float(r["alpha"])
        guard = float(r.get("day_clear_f1", r["day_clear_recall"]))
        day_rec = float(r["day_clear_recall"])
        # 2. Ràng buộc bảo vệ: cả guard lẫn day_recall không tụt quá max_day_drop so với gốc
        if guard + 1e-12 >= base_guard - max_day_drop and day_rec + 1e-12 >= base_day_recall - max_day_drop:
            eligible.append(r)
        else:
            rejected.append(a)

    # 3. Chọn dòng hợp lệ có night_rain_recall lớn nhất; hoà (<= 1e-9) ưu tiên alpha nhỏ hơn
    best = None
    for r in eligible:
        if best is None:
            best = r
        else:
            diff = float(r["night_rain_recall"]) - float(best["night_rain_recall"])
            if diff > 1e-9 or (abs(diff) <= 1e-9 and float(r["alpha"]) < float(best["alpha"])):
                best = r

    best_guard = float(best.get("day_clear_f1", best["day_clear_recall"]))
    return {
        "selected_alpha": float(best["alpha"]),
        "baseline_day_clear_f1": base_guard,
        "min_allowed_day_clear_f1": base_guard - max_day_drop,
        "selected_night_rain_recall": float(best["night_rain_recall"]),
        "selected_day_clear_f1": best_guard,
        "selected_day_clear_recall": float(best["day_clear_recall"]),
        "eligible_alphas": [float(r["alpha"]) for r in eligible],
        "rejected_alphas": [float(a) for a in rejected],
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
    y = np.asarray(y_true)
    p = np.asarray(y_prob, dtype=float)
    sl = np.asarray(slice_ids)

    grid = np.round(np.arange(0.15, 0.86, 0.05), 10)  # 15 mốc [0.15, 0.20, ..., 0.85]

    dc_mask = sl == 0
    nr_mask = sl == 3
    dc_neg = dc_mask & (y == 0)
    nr_true = y[nr_mask]

    best = None
    fallback = None  # ngưỡng có day_clear_fpr nhỏ nhất (khi không mốc nào đạt FPR)

    for th in grid:
        pred = (p >= th).astype(int)

        # FPR trên day_clear
        fp = int(np.sum((y[dc_neg] == 0) & (pred[dc_neg] == 1)))
        tn = int(np.sum((y[dc_neg] == 0) & (pred[dc_neg] == 0)))
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

        # F1, recall trên night_rain
        tp = int(np.sum((nr_true == 1) & (pred[nr_mask] == 1)))
        fn = int(np.sum((nr_true == 1) & (pred[nr_mask] == 0)))
        # Precision đêm mưa riêng
        nr_pred_pos = int(np.sum(pred[nr_mask] == 1))
        nr_prec = tp / nr_pred_pos if nr_pred_pos > 0 else 0.0
        nr_rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        nr_f1 = (2.0 * nr_prec * nr_rec / (nr_prec + nr_rec)) if (nr_prec + nr_rec) > 0 else 0.0

        cand = {"threshold": float(th), "night_rain_f1": float(nr_f1),
                "night_rain_recall": float(nr_rec), "day_clear_fpr": float(fpr)}

        # Fallback: ngưỡng có FPR ban ngày nhỏ nhất (hoà -> ngưỡng gần 0.50)
        if fallback is None or fpr < fallback["day_clear_fpr"] - 1e-12 or (
            abs(fpr - fallback["day_clear_fpr"]) <= 1e-12
            and abs(th - 0.50) < abs(fallback["threshold"] - 0.50)
        ):
            fallback = cand

        if fpr <= max_day_fpr:
            # Hoà F1 (<= 1e-9) ưu tiên ngưỡng gần 0.50
            if best is None or nr_f1 > best["night_rain_f1"] + 1e-9 or (
                abs(nr_f1 - best["night_rain_f1"]) <= 1e-9
                and abs(th - 0.50) < abs(best["threshold"] - 0.50)
            ):
                best = cand

    if best is None:
        best = fallback
    return best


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
    from lib.model import train_detector_head
    from starter import audit, curation, label_trust, sim_adapt

    real_train_X = np.asarray(real_train_X, dtype=float)
    real_train_y = np.asarray(real_train_y)
    real_val_X = np.asarray(real_val_X, dtype=float)
    real_val_y = np.asarray(real_val_y)
    real_val_slices = np.asarray(real_val_slices)
    real_unlabeled_nr = np.asarray(real_unlabeled_nr, dtype=float)

    # ---------- 1. Làm sạch gen_pool: cổng nhãn -> khử rò rỉ/trùng lặp ----------
    # Quét vài cặp ngưỡng trên tập kiểm tay (audit) và chọn cặp giữ được nhiều mẫu mà
    # clean_precision vẫn cao — tự thích nghi với mức nhiễu nhãn của từng gói dữ liệu.
    best_thresholds = (0.60, 0.55)
    best_score = -1.0
    if "audit_mask" in gen_pack and "audit_is_clean" in gen_pack:
        am = np.asarray(gen_pack["audit_mask"], dtype=bool)
        ic = np.asarray(gen_pack["audit_is_clean"])
        for mi in (0.50, 0.55, 0.60, 0.65, 0.70):
            for ms in (0.45, 0.50, 0.55, 0.60):
                km, _ = label_trust.filter_label_trust(gen_pack, min_iou=mi, min_score=ms, max_ghosts=0)
                aq = label_trust.audit_filter_quality(km, am, ic)
                # Ưu tiên precision cao (>= 0.97), trong số đó giữ được nhiều mẫu nhất
                score = aq["kept_in_audit"] if aq["clean_precision_kept"] >= 0.97 else -1.0
                if score > best_score:
                    best_score = score
                    best_thresholds = (mi, ms)
    trust_keep, _ = label_trust.filter_label_trust(
        gen_pack, min_iou=best_thresholds[0], min_score=best_thresholds[1], max_ghosts=0
    )
    gen_keep, _ = curation.dedup_and_decontaminate(
        np.asarray(gen_pack["emb"], dtype=float), trust_keep, real_val_X, dup_thresh=0.95, leak_thresh=0.95
    )

    # ---------- 2. Sanitize sim + đo gap + Targeted DR ----------
    clean_sim_X, clean_sim_y, _ = sim_adapt.sanitize_sim_pool(sim_embs, sim_labels, max_abs=20.0)
    gap_stats = sim_adapt.estimate_real_gap(clean_sim_X, real_unlabeled_nr)
    sim_dr = sim_adapt.apply_targeted_dr(clean_sim_X, gap_stats, seed=12)

    cur_X = np.vstack([np.asarray(gen_pack["emb"], dtype=float)[gen_keep], sim_dr])
    cur_y = np.concatenate([np.asarray(gen_pack["label"])[gen_keep], clean_sim_y])

    # ---------- 3. Sweep alpha nội bộ trên tập val thật, ràng buộc bảo vệ ban ngày ----------
    alphas = (0.0, 0.10, 0.20, 0.30, 0.45, 0.65, 0.85)
    sweep = []
    for a in alphas:
        Xm, ym, wm = make_same_budget_mix(real_train_X, real_train_y, cur_X, cur_y, a)
        mh = train_detector_head(Xm, ym, wm)
        probs_va = mh.predict_proba(real_val_X)
        sm = audit.slice_metrics(real_val_y, probs_va, real_val_slices)
        sweep.append({
            "alpha": a,
            "day_clear_f1": sm["per_slice"]["day_clear"]["f1"],
            "day_clear_recall": sm["per_slice"]["day_clear"]["recall"],
            "night_rain_recall": sm["per_slice"]["night_rain"]["recall"],
        })

    # Ngưỡng bảo vệ thích nghi: thử 2% trước (bảo thủ); nếu không alpha nào qua ràng buộc
    # thì nới lỏng còn 4% (vẫn luôn có bảo vệ so với baseline alpha=0).
    choice = select_mix_ratio(sweep, max_day_drop=0.02)
    if choice["selected_alpha"] == 0.0:
        choice = select_mix_ratio(sweep, max_day_drop=0.04)
    alpha_star = float(choice["selected_alpha"])

    # ---------- 4. Huấn luyện head cuối ở alpha* ----------
    Xm, ym, wm = make_same_budget_mix(real_train_X, real_train_y, cur_X, cur_y, alpha_star)
    head = train_detector_head(Xm, ym, wm)
    probs_val = head.predict_proba(real_val_X)

    # ---------- 5. Hiệu chuẩn ngưỡng trên val thật (F1 đêm mưa tối đa, FPR ban ngày <= 5%) ----------
    cal = calibrate_decision_threshold(real_val_y, probs_val, real_val_slices, max_day_fpr=0.05)
    threshold = float(cal["threshold"])

    # ---------- 6. Giảm ECE: nếu tự tin sai đáng kể, co giãn logit (temperature 1 lần) ----------
    ece_val = expected_calibration_error(real_val_y, probs_val, n_bins=10)
    w, b = np.asarray(head.w, dtype=float).copy(), float(head.b)
    if ece_val > 0.06:
        z = np.clip(real_val_X @ w + b, -35.0, 35.0)
        best_T, best_err = 1.0, ece_val
        for T in (1.2, 1.5, 2.0, 2.5, 3.0):
            p_t = 1.0 / (1.0 + np.exp(-z / T))
            err = expected_calibration_error(real_val_y, p_t, n_bins=10)
            if err < best_err:
                best_err, best_T = err, T
        if best_T != 1.0:
            w = w / best_T
            b = b / best_T

    return {"w": w, "b": b, "threshold": threshold}
