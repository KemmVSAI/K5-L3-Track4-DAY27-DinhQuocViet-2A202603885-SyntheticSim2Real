"""ST2 · Tuyển chọn mẫu khó (Hard-Example Curation) tiết kiệm ngân sách.

Chấm điểm độ bất định của `det-v1` trên kho dữ liệu tổng hợp đã làm sạch
(gen_pool qua Label Trust + khử rò rỉ/trùng lặp), chỉ giữ lại 50 % mẫu gần
biên quyết định nhất (`|p - 0.5|` nhỏ nhất). So sánh đường cong trộn `alpha`
giữa *chọn ngẫu nhiên 50 %* và *hard-mining 50 %* ở cùng ngân sách, sau đó
chạy CP5 với từng kho mẫu 50 % để so Recall `night_rain` trên tập kiểm định thật.

Chạy:
    python stretch/hard_mining.py            # dùng data/my_data
    python stretch/hard_mining.py --data PATH

Đầu ra:
    results/stretch_st2_hard_mining.json
    results/fig_st2_hard_mining.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parents[1]
if str(LAB) not in sys.path:
    sys.path.insert(0, str(LAB))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from lib.io import load_pack, write_json  # noqa: E402
from lib.model import train_detector_head  # noqa: E402
from starter import audit, curation, label_trust, mixing, sim_adapt  # noqa: E402

KEEP_FRACTION = 0.5   # giữ 50 % mẫu gần biên quyết định nhất
MAX_DAY_DROP = 0.04   # cùng ràng buộc bảo vệ với run.py all
ALPHAS = (0.0, 0.10, 0.20, 0.30, 0.45, 0.65, 0.85)


def hard_mining_mask(
    gen_pack: dict,
    clean_keep: np.ndarray,
    v1_probs: np.ndarray,
    keep_fraction: float = KEEP_FRACTION,
) -> tuple[np.ndarray, dict]:
    """Chọn `keep_fraction` mẫu gần biên quyết định nhất (`|p - 0.5|` nhỏ nhất) trong kho đã làm sạch.

    Trả về `(mining_mask, stats)`. Hoà |p-0.5| bằng nhau thì ưu tiên chỉ số nhỏ hơn (tất định).
    """
    probs = np.asarray(v1_probs, dtype=float)
    clean_keep = np.asarray(clean_keep, dtype=bool)
    idx = np.where(clean_keep)[0]

    n_target = max(1, int(round(len(idx) * keep_fraction)))
    # Sắp theo |p - 0.5| tăng dần; hoà ưu tiên chỉ số nhỏ hơn
    order = sorted(idx.tolist(), key=lambda i: (abs(float(probs[i]) - 0.5), i))
    chosen = np.array(order[:n_target], dtype=int)

    mining_mask = np.zeros(len(probs), dtype=bool)
    mining_mask[chosen] = True

    stats = {
        "pool_after_cleaning": int(len(idx)),
        "kept_by_mining": int(n_target),
        "mean_abs_margin": float(np.mean(np.abs(probs[chosen] - 0.5))),
        "mean_abs_margin_random_baseline": float(np.mean(np.abs(probs[idx] - 0.5))),
    }
    return mining_mask, stats


def random_50_mask(clean_keep: np.ndarray, seed: int = 0, keep_fraction: float = KEEP_FRACTION) -> np.ndarray:
    """Đối chứng: chọn ngẫu nhiên `keep_fraction` mẫu trong kho đã làm sạch (tất định theo seed)."""
    clean_keep = np.asarray(clean_keep, dtype=bool)
    idx = np.where(clean_keep)[0]
    n_target = max(1, int(round(len(idx) * keep_fraction)))
    rng = np.random.default_rng(seed)
    chosen = rng.choice(idx, size=n_target, replace=False)
    mask = np.zeros(len(clean_keep), dtype=bool)
    mask[chosen] = True
    return mask


def run_mixing_curve(
    real: dict,
    sim: dict,
    gen_pack: dict,
    mining_mask: np.ndarray,
) -> list[dict]:
    """Chạy CP5 với kho mẫu tổng hợp bị giới hạn bởi `mining_mask`, trả về sweep alpha."""
    hv = real["honest_val_mask"].astype(bool)
    X_tr, y_tr = real["emb"][~hv], real["label"][~hv]
    X_va, y_va, sl_va = real["emb"][hv], real["label"][hv], real["slice_id"][hv]

    clean_sim_X, clean_sim_y, _ = sim_adapt.sanitize_sim_pool(sim["emb"], sim["label"], max_abs=20.0)
    gap_stats = sim_adapt.estimate_real_gap(clean_sim_X, real["unlabeled_night_rain_emb"])
    sim_dr = sim_adapt.apply_targeted_dr(clean_sim_X, gap_stats, seed=12)

    cur_X = np.vstack([gen_pack["emb"][mining_mask], sim_dr])
    cur_y = np.concatenate([gen_pack["label"][mining_mask], clean_sim_y])

    sweep = []
    for a in ALPHAS:
        Xm, ym, wm = mixing.make_same_budget_mix(X_tr, y_tr, cur_X, cur_y, a)
        mh = train_detector_head(Xm, ym, wm)
        probs_va = mh.predict_proba(X_va)
        sm = audit.slice_metrics(y_va, probs_va, sl_va)
        sweep.append({
            "alpha": a,
            "day_clear_f1": sm["per_slice"]["day_clear"]["f1"],
            "day_clear_recall": sm["per_slice"]["day_clear"]["recall"],
            "night_rain_recall": sm["per_slice"]["night_rain"]["recall"],
            "macro_recall": sm["macro_recall"],
        })
    return sweep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ST2: hard-mining 50% vs random 50% ở cùng ngân sách")
    ap.add_argument("--data", default=str(LAB / "data" / "my_data"))
    ap.add_argument("--out", default=str(LAB / "results" / "stretch_st2_hard_mining.json"))
    ap.add_argument("--fig", default=str(LAB / "results" / "fig_st2_hard_mining.png"))
    args = ap.parse_args(argv)

    pack = load_pack(Path(args.data))
    R, G, S = pack.real, pack.gen, pack.sim

    hv = R["honest_val_mask"].astype(bool)
    X_tr, y_tr = R["emb"][~hv], R["label"][~hv]
    X_va, y_va, sl_va = R["emb"][hv], R["label"][hv], R["slice_id"][hv]

    # 1. Kho tổng hợp đã làm sạch (Label Trust ngưỡng gốc + khử rò rỉ/trùng lặp)
    trust_keep, _ = label_trust.filter_label_trust(G, min_iou=0.60, min_score=0.55, max_ghosts=0)
    clean_keep, dedup_stats = curation.dedup_and_decontaminate(G["emb"], trust_keep, X_va)
    print(f"[ST2] Kho sau làm sạch: {dedup_stats['kept_final']} mẫu")

    # 2. Chấm độ bất định của det-v1 trên kho đã làm sạch
    m_v1 = train_detector_head(X_tr, y_tr)
    v1_gen_probs = m_v1.predict_proba(G["emb"])

    # 3. Hai cách chọn 50 % ở cùng ngân sách
    hard_mask, mining_stats = hard_mining_mask(G, clean_keep, v1_gen_probs)
    rand_mask = random_50_mask(clean_keep, seed=42)
    print(f"[ST2] Hard-mining giữ {int(np.sum(hard_mask))} mẫu (|p-0.5| trung bình {mining_stats['mean_abs_margin']:.4f})")
    print(f"[ST2] Random 50%  giữ {int(np.sum(rand_mask))} mẫu")

    # 4. Đường cong trộn alpha của từng cách
    print("[ST2] Đo đường cong alpha cho hard-mining 50%...")
    sweep_hard = run_mixing_curve(R, S, G, hard_mask)
    print("[ST2] Đo đường cong alpha cho random 50%...")
    sweep_rand = run_mixing_curve(R, S, G, rand_mask)

    choice_hard = mixing.select_mix_ratio(sweep_hard, max_day_drop=MAX_DAY_DROP)
    choice_rand = mixing.select_mix_ratio(sweep_rand, max_day_drop=MAX_DAY_DROP)
    print(f"[ST2] Hard: alpha*={choice_hard['selected_alpha']}, NR recall={choice_hard['selected_night_rain_recall']:.4f}")
    print(f"[ST2] Rand: alpha*={choice_rand['selected_alpha']}, NR recall={choice_rand['selected_night_rain_recall']:.4f}")

    # 5. Vẽ so sánh hai đường cong
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    a_hard = [r["alpha"] for r in sweep_hard]
    a_rand = [r["alpha"] for r in sweep_rand]
    ax.plot(a_rand, [r["night_rain_recall"] for r in sweep_rand], "o--", color="#8c8c8c",
            label=f"Random 50% (α*={choice_rand['selected_alpha']:.2f})")
    ax.plot(a_hard, [r["night_rain_recall"] for r in sweep_hard], "o-", color="#1f77b4",
            label=f"Hard-mining 50% (α*={choice_hard['selected_alpha']:.2f})")
    ax.axhline(choice_hard["selected_night_rain_recall"], color="#1f77b4", ls=":", lw=1, alpha=0.6)
    ax.axhline(choice_rand["selected_night_rain_recall"], color="#8c8c8c", ls=":", lw=1, alpha=0.6)
    ax.set_xlabel("Tỷ lệ trộn α")
    ax.set_ylabel("Recall night_rain (val thật)")
    ax.set_title("ST2 · Hard-mining 50% vs Random 50% ở cùng ngân sách")
    ax.set_ylim(0.0, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(args.fig)
    plt.close(fig)

    write_json(Path(args.out), {
        "keep_fraction": KEEP_FRACTION,
        "max_day_drop": MAX_DAY_DROP,
        "cleaning_stats": dedup_stats,
        "mining_stats": mining_stats,
        "hard_selected_alpha": choice_hard["selected_alpha"],
        "random_selected_alpha": choice_rand["selected_alpha"],
        "hard_selected_night_rain_recall": choice_hard["selected_night_rain_recall"],
        "random_selected_night_rain_recall": choice_rand["selected_night_rain_recall"],
        "sweep_hard_mining": sweep_hard,
        "sweep_random_50": sweep_rand,
        "mshv": pack.meta.get("mshv"),
    })
    print(f"[ST2] Đã ghi {args.out} và {args.fig}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
