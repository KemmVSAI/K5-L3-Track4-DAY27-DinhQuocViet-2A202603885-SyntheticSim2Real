"""ST1 · Hiệu chỉnh ngưỡng lọc Label Trust từ tập kiểm tay (audit) thay vì đặt cố định.

Quét lưới (min_iou, min_score) trên 60 mẫu kiểm tay (`audit_mask`, `audit_is_clean`),
chọn cặp ngưỡng sao cho `clean_precision_kept >= 0.98` và giữ lại được nhiều mẫu nhất.
Sau đó chạy lại toàn bộ chuỗi CP2 -> CP5 với ngưỡng tối ưu để đo Recall `night_rain`
ở CP5 thay đổi bao nhiêu so với ngưỡng cố định (0.60, 0.55).

Chạy:
    python stretch/tune_trust.py            # dùng data/my_data
    python stretch/tune_trust.py --data PATH

Đầu ra:
    results/stretch_st1_tune_trust.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parents[1]
if str(LAB) not in sys.path:
    sys.path.insert(0, str(LAB))

from lib.io import load_pack, write_json  # noqa: E402
from lib.model import train_detector_head  # noqa: E402
from starter import audit, curation, label_trust, mixing, sim_adapt  # noqa: E402

# Lưới ngưỡng quét: min_iou và min_score đều chia lưới 0.05
MIN_IOU_GRID = (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80)
MIN_SCORE_GRID = (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75)
PRECISION_FLOOR = 0.98  # yêu cầu đề bài: clean_precision_kept >= 0.98
MAX_GHOSTS = 0


def tune_thresholds(gen_pack: dict) -> tuple[float, float, list[dict]]:
    """Quét lưới ngưỡng trên tập kiểm tay; trả về (min_iou*, min_score*, bảng quét)."""
    audit_mask = np.asarray(gen_pack["audit_mask"], dtype=bool)
    audit_is_clean = np.asarray(gen_pack["audit_is_clean"])

    grid_rows: list[dict] = []
    best: tuple[float, float, int] | None = None  # (min_iou, min_score, kept_in_audit)

    for mi in MIN_IOU_GRID:
        for ms in MIN_SCORE_GRID:
            keep, _ = label_trust.filter_label_trust(gen_pack, min_iou=mi, min_score=ms, max_ghosts=MAX_GHOSTS)
            aq = label_trust.audit_filter_quality(keep, audit_mask, audit_is_clean)
            row = {"min_iou": mi, "min_score": ms, **aq}
            grid_rows.append(row)
            # Điều kiện: precision trên tập kiểm tay >= 0.98 và giữ được nhiều mẫu nhất.
            # Hoà kept_in_audit (<= 1e-9) ưu tiên ngưỡng lỏng hơn (min_iou, min_score nhỏ hơn)
            # để đỡ loại oan mẫu sạch ngoài tập kiểm tay.
            if aq["clean_precision_kept"] >= PRECISION_FLOOR and aq["kept_in_audit"] > 0:
                if best is None:
                    best = (mi, ms, aq["kept_in_audit"])
                elif aq["kept_in_audit"] > best[2] + 1e-9:
                    best = (mi, ms, aq["kept_in_audit"])
                elif aq["kept_in_audit"] == best[2] and (mi, ms) < (best[0], best[1]):
                    best = (mi, ms, aq["kept_in_audit"])

    if best is None:
        raise RuntimeError(
            f"Không cặp ngưỡng nào đạt clean_precision_kept >= {PRECISION_FLOOR} trên tập kiểm tay; "
            "kiểm tra lại dữ liệu gen_pool."
        )
    return best[0], best[1], grid_rows


def run_cp5_recall(real: dict, gen_pack: dict, sim: dict, min_iou: float, min_score: float) -> dict:
    """Chạy chuỗi CP2 -> CP5 với ngưỡng cho trước, trả về chỉ số CP5 của det-v2."""
    hv = real["honest_val_mask"].astype(bool)
    X_tr, y_tr = real["emb"][~hv], real["label"][~hv]
    X_va, y_va, sl_va = real["emb"][hv], real["label"][hv], real["slice_id"][hv]

    # CP2 + CP3 với ngưỡng đang thử
    trust_keep, trust_rep = label_trust.filter_label_trust(gen_pack, min_iou=min_iou, min_score=min_score, max_ghosts=MAX_GHOSTS)
    gen_keep, dedup_stats = curation.dedup_and_decontaminate(gen_pack["emb"], trust_keep, X_va)

    # CP4 (không phụ thuộc ngưỡng lọc gen_pool nhưng cần chạy để có sim_dr)
    clean_sim_X, clean_sim_y, _ = sim_adapt.sanitize_sim_pool(sim["emb"], sim["label"], max_abs=20.0)
    gap_stats = sim_adapt.estimate_real_gap(clean_sim_X, real["unlabeled_night_rain_emb"])
    sim_dr = sim_adapt.apply_targeted_dr(clean_sim_X, gap_stats, seed=12)

    cur_X = np.vstack([gen_pack["emb"][gen_keep], sim_dr])
    cur_y = np.concatenate([gen_pack["label"][gen_keep], clean_sim_y])

    # CP5: sweep alpha, chọn ratio, hiệu chuẩn ngưỡng (giữ nguyên quy tắc run.py all)
    alphas = (0.0, 0.10, 0.20, 0.30, 0.45, 0.65, 0.85)
    sweep = []
    heads = {}
    for a in alphas:
        Xm, ym, wm = mixing.make_same_budget_mix(X_tr, y_tr, cur_X, cur_y, a)
        mh = train_detector_head(Xm, ym, wm)
        heads[a] = mh
        probs_va = mh.predict_proba(X_va)
        sm = audit.slice_metrics(y_va, probs_va, sl_va)
        sweep.append({
            "alpha": a,
            "day_clear_f1": sm["per_slice"]["day_clear"]["f1"],
            "day_clear_recall": sm["per_slice"]["day_clear"]["recall"],
            "night_rain_recall": sm["per_slice"]["night_rain"]["recall"],
        })

    choice = mixing.select_mix_ratio(sweep, max_day_drop=0.04)
    best_a = choice["selected_alpha"]
    best_probs = heads[best_a].predict_proba(X_va)
    cal_th = mixing.calibrate_decision_threshold(y_va, best_probs, sl_va, max_day_fpr=0.05)
    best_sm = audit.slice_metrics(y_va, best_probs, sl_va, threshold=cal_th["threshold"])

    return {
        "filter_report": trust_rep,
        "dedup_stats": dedup_stats,
        "selected_alpha": best_a,
        "calibrated_threshold": cal_th,
        "night_rain_recall": best_sm["per_slice"]["night_rain"]["recall"],
        "night_rain_f1": best_sm["per_slice"]["night_rain"]["f1"],
        "day_clear_f1": best_sm["per_slice"]["day_clear"]["f1"],
        "day_clear_recall": best_sm["per_slice"]["day_clear"]["recall"],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ST1: tune ngưỡng Label Trust từ tập kiểm tay")
    ap.add_argument("--data", default=str(LAB / "data" / "my_data"), help="thư mục dữ liệu (mặc định data/my_data)")
    ap.add_argument("--out", default=str(LAB / "results" / "stretch_st1_tune_trust.json"))
    args = ap.parse_args(argv)

    pack = load_pack(Path(args.data))
    R, G, S = pack.real, pack.gen, pack.sim

    print(f"[ST1] Quét lưới {len(MIN_IOU_GRID)} x {len(MIN_SCORE_GRID)} ngưỡng trên tập kiểm tay...")
    min_iou_star, min_score_star, grid_rows = tune_thresholds(G)
    print(f"[ST1] Ngưỡng tối ưu: min_iou={min_iou_star:.2f}, min_score={min_score_star:.2f}")

    print("[ST1] Đo CP5 với ngưỡng TỐI ƯU...")
    tuned = run_cp5_recall(R, G, S, min_iou_star, min_score_star)
    print(f"[ST1]   night_rain recall = {tuned['night_rain_recall']:.4f} (alpha={tuned['selected_alpha']}, th={tuned['calibrated_threshold']['threshold']:.2f})")

    print("[ST1] Đo CP5 với ngưỡng CỐ ĐỊNH gốc (0.60, 0.55)...")
    baseline = run_cp5_recall(R, G, S, 0.60, 0.55)
    print(f"[ST1]   night_rain recall = {baseline['night_rain_recall']:.4f} (alpha={baseline['selected_alpha']}, th={baseline['calibrated_threshold']['threshold']:.2f})")

    delta = tuned["night_rain_recall"] - baseline["night_rain_recall"]
    print(f"[ST1] Chênh lệch Recall night_rain (tuned - baseline) = {delta:+.4f}")

    write_json(Path(args.out), {
        "precision_floor": PRECISION_FLOOR,
        "grid": grid_rows,
        "best_min_iou": min_iou_star,
        "best_min_score": min_score_star,
        "baseline_fixed_0.60_0.55": baseline,
        "tuned": tuned,
        "night_rain_recall_delta": delta,
        "mshv": pack.meta.get("mshv"),
    })
    print(f"[ST1] Đã ghi {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
