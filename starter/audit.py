"""CP1 · Kiểm toán hiệu năng theo lát cắt (slice) và chống rò rỉ cảnh video (scene leakage)."""
from __future__ import annotations

import numpy as np
from lib.io import SLICE_NAMES


def optimism_gap(honest_recall: float, leaky_recall: float) -> float:
    """Độ thổi phồng điểm kiểm định khi chia tập sai theo khung thay vì theo cảnh.

    Giá trị dương nghĩa là bản chia sai theo khung (leaky) đang báo điểm ảo cao hơn thực tế.
    Ví dụ: honest_recall = 0.42, leaky_recall = 0.68 -> trả về +0.26.
    """
    # B1 (đã sửa): độ thổi phồng = điểm ảo (leaky) - điểm thật (honest); bản cũ bị ngược dấu.
    return float(leaky_recall) - float(honest_recall)


def _binary_prf(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"precision": float(prec), "recall": float(rec), "f1": float(f1), "count": int(len(y_true))}


def slice_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    slice_ids: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    """Tính precision, recall, f1 trên toàn tập và riêng cho từng lát cắt trong SLICE_NAMES.

    Tham số:
        y_true    : mảng (N,) chứa nhãn thật {0, 1}.
        y_score   : mảng (N,) xác suất dự đoán trong [0, 1]; dự đoán dương khi y_score >= threshold.
        slice_ids : mảng (N,) mã lát cắt {0: day_clear, 1: day_occluded, 2: night_clear, 3: night_rain}.
        threshold : ngưỡng phân loại (mặc định 0.5).

    Trả về dict gồm:
        - "overall"      : {"precision", "recall", "f1", "count"} trên toàn bộ N mẫu.
        - "per_slice"    : dict ánh xạ tên lát cắt -> {"precision", "recall", "f1", "count"} (nếu lát cắt có 0 mẫu thì các chỉ số bằng 0.0).
        - "macro_recall" : trung bình cộng recall của các lát cắt có count > 0.

    Ví dụ:
        Nếu day_clear có recall 0.90 (100 mẫu) và night_rain có recall 0.40 (10 mẫu), các lát cắt khác rỗng:
        overall recall gần 0.855, nhưng macro_recall = 0.65 và per_slice["night_rain"]["recall"] = 0.40.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    slice_ids = np.asarray(slice_ids)

    # Toàn tập
    pred = (y_score >= threshold).astype(int)
    result = {"overall": _binary_prf(y_true, pred), "per_slice": {}}

    # Từng lát cắt theo SLICE_NAMES
    for idx, name in enumerate(SLICE_NAMES):
        m = slice_ids == idx
        if int(np.sum(m)) > 0:
            result["per_slice"][name] = _binary_prf(y_true[m], pred[m])
        else:
            result["per_slice"][name] = {"precision": 0.0, "recall": 0.0, "f1": 0.0, "count": 0}

    # macro_recall: trung bình recall của các lát cắt có count > 0 (bỏ lát cắt rỗng)
    recalls = [v["recall"] for v in result["per_slice"].values() if v["count"] > 0]
    result["macro_recall"] = float(np.mean(recalls)) if recalls else 0.0
    return result


def check_scene_leakage(train_scenes: np.ndarray, val_scenes: np.ndarray) -> dict:
    """Kiểm tra rò rỉ cảnh video (scene_id xuất hiện ở cả tập huấn luyện và tập kiểm định).

    Trả về dict:
        - "shared_scene_count" : số mã scene_id xuất hiện đồng thời ở cả train_scenes và val_scenes.
        - "leaked_val_frames"  : số khung trong val_scenes thuộc các scene_id bị trùng với train_scenes.
        - "leaked_val_ratio"   : tỷ lệ leaked_val_frames / len(val_scenes) (0.0 nếu val_scenes rỗng).
        - "has_leakage"        : bool (True nếu shared_scene_count > 0).

    Ví dụ:
        train_scenes = [10, 10, 11], val_scenes = [10, 12, 12, 13]
        -> shared_scene_count = 1, leaked_val_frames = 1, leaked_val_ratio = 0.25, has_leakage = True.
    """
    train_scenes = np.asarray(train_scenes)
    val_scenes = np.asarray(val_scenes)

    train_set = set(np.unique(train_scenes).tolist())
    val_set = set(np.unique(val_scenes).tolist())
    shared = train_set & val_set

    leaked_val_frames = int(np.sum(np.isin(val_scenes, list(shared)))) if shared else 0
    ratio = leaked_val_frames / len(val_scenes) if len(val_scenes) > 0 else 0.0

    return {
        "shared_scene_count": int(len(shared)),
        "leaked_val_frames": leaked_val_frames,
        "leaked_val_ratio": float(ratio),
        "has_leakage": bool(len(shared) > 0),
    }


def group_scene_split(scene_ids: np.ndarray, val_ratio: float = 0.25, seed: int = 0) -> np.ndarray:
    """Chia tập kiểm định theo đơn vị cảnh (scene_id) sao cho không cảnh nào bị xẻ đôi.

    Quy tắc tất định:
        1. Lấy danh sách các mã scene_id duy nhất đã sắp xếp tăng dần (`np.unique(scene_ids)`).
        2. Dùng `rng = np.random.default_rng(seed)` xáo trộn thứ tự các mã scene_id duy nhất (`rng.permutation`).
        3. Chọn `n_val = max(1, int(round(len(unique_scenes) * val_ratio)))` cảnh đầu tiên sau xáo trộn làm tập kiểm định
           (nếu len(unique_scenes) == 1 thì n_val = 1; nếu len(unique_scenes) > 1 thì chặn trên n_val <= len(unique_scenes) - 1).
        4. Trả về mảng bool `val_mask` cùng chiều với `scene_ids` (True nếu mẫu thuộc cảnh kiểm định).
    """
    scene_ids = np.asarray(scene_ids)
    unique_scenes = np.unique(scene_ids)  # đã sắp xếp tăng dần
    n_unique = len(unique_scenes)

    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique_scenes)

    if n_unique <= 1:
        n_val = 1 if n_unique == 1 else 0
    else:
        n_val = max(1, int(round(n_unique * val_ratio)))
        n_val = min(n_val, n_unique - 1)  # tập train không được rỗng

    val_scene_set = set(shuffled[:n_val].tolist()) if n_val > 0 else set()
    return np.array([s in val_scene_set for s in scene_ids], dtype=bool)
