"""CP2 · Cổng kiểm chứng độ tin cậy nhãn của dữ liệu AI sinh (Label Trust Filter)."""
from __future__ import annotations

import numpy as np


def box_area(boxes: np.ndarray) -> np.ndarray:
    """Tính diện tích của mảng N hộp giới hạn [x1, y1, x2, y2].

    Hộp suy biến hoặc không hợp lệ (x2 <= x1 hoặc y2 <= y1, ví dụ [-1, -1, -1, -1]) phải có diện tích bằng 0.0.
    """
    boxes = np.asarray(boxes, dtype=float)
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    # B2 (đã sửa): hộp không hợp lệ (x2 <= x1 hoặc y2 <= y1) phải có diện tích 0.0;
    # bản cũ nhân hai số âm (w < 0) * (h < 0) thành diện tích dương lớn.
    valid = (w > 0.0) & (h > 0.0)
    return np.where(valid, w * h, 0.0)


def box_iou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Tính IoU (Intersection over Union) từng cặp giữa hai mảng hộp cùng kích thước (N, 4).

    Mỗi hàng có dạng [x1, y1, x2, y2]. Nếu một trong hai hộp có diện tích <= 0 (ví dụ hộp rỗng [-1, -1, -1, -1]),
    IoU của cặp đó bằng 0.0.

    Ví dụ:
        box_a = [[0, 0, 10, 10]], box_b = [[5, 0, 15, 10]]
        -> diện tích giao = 50, diện tích hợp = 100 + 100 - 50 = 150 -> IoU = 1/3 ≈ 0.333333.
    """
    a = np.asarray(boxes_a, dtype=float)
    b = np.asarray(boxes_b, dtype=float)

    # Diện tích từng hộp (bằng 0.0 nếu hộp không hợp lệ)
    area_a = box_area(a)
    area_b = box_area(b)

    # Hộp giao: tọa độ lớn nhất của góc trên trái, nhỏ nhất của góc dưới phải
    ix1 = np.maximum(a[:, 0], b[:, 0])
    iy1 = np.maximum(a[:, 1], b[:, 1])
    ix2 = np.minimum(a[:, 2], b[:, 2])
    iy2 = np.minimum(a[:, 3], b[:, 3])
    inter = np.where((ix2 > ix1) & (iy2 > iy1), (ix2 - ix1) * (iy2 - iy1), 0.0)

    union = area_a + area_b - inter
    iou = np.where(union > 0.0, inter / np.maximum(union, 1e-12), 0.0)

    # Một trong hai hộp rỗng (diện tích <= 0) -> IoU = 0.0
    empty = (area_a <= 0.0) | (area_b <= 0.0)
    return np.where(empty, 0.0, iou)


def filter_label_trust(
    gen_pack: dict,
    min_iou: float = 0.60,
    min_score: float = 0.55,
    max_ghosts: int = 0,
) -> tuple[np.ndarray, dict]:
    """Lọc mẫu AI sinh bị lỗi nhãn bằng detector độc lập (verifier).

    Xét từng mẫu theo đúng thứ tự ưu tiên loại trừ (mỗi mẫu bị loại chỉ tính vào nguyên nhân đầu tiên khớp):
        1. Thiếu vật ("missing_object"): `verifier_scores < min_score` HOẶC `box_area(verifier_boxes) <= 0`.
        2. Lệch hộp ("low_iou")        : `box_iou(prompt_boxes, verifier_boxes) < min_iou`.
        3. Thừa vật ma ("unlabeled_ghost"): `ghost_count > max_ghosts`.
        4. Các mẫu qua cả 3 cổng trên được giữ (`keep_mask[i] = True`).

    Trả về `(keep_mask, report)` với `report` gồm:
        `total`, `kept`, `retention_rate`, `dropped_missing`, `dropped_low_iou`, `dropped_ghost`.
    """
    prompt_boxes = np.asarray(gen_pack["prompt_boxes"], dtype=float)
    verifier_boxes = np.asarray(gen_pack["verifier_boxes"], dtype=float)
    verifier_scores = np.asarray(gen_pack["verifier_scores"], dtype=float)
    ghost_count = np.asarray(gen_pack["ghost_count"])

    n = len(verifier_scores)
    keep_mask = np.zeros(n, dtype=bool)
    dropped_missing = 0
    dropped_low_iou = 0
    dropped_ghost = 0

    ious = box_iou(prompt_boxes, verifier_boxes)
    areas = box_area(verifier_boxes)

    # Xét từng mẫu theo đúng thứ tự ưu tiên: mỗi mẫu chỉ tính vào nguyên nhân đầu tiên khớp
    for i in range(n):
        if verifier_scores[i] < min_score or areas[i] <= 0.0:
            dropped_missing += 1  # 1. thiếu vật
        elif ious[i] < min_iou:
            dropped_low_iou += 1  # 2. lệch hộp
        elif ghost_count[i] > max_ghosts:
            dropped_ghost += 1    # 3. vật ma
        else:
            keep_mask[i] = True   # 4. qua cả 3 cổng

    kept = int(np.sum(keep_mask))
    report = {
        "total": int(n),
        "kept": kept,
        "retention_rate": kept / n if n > 0 else 0.0,
        "dropped_missing": dropped_missing,
        "dropped_low_iou": dropped_low_iou,
        "dropped_ghost": dropped_ghost,
    }
    return keep_mask, report


def audit_filter_quality(
    keep_mask: np.ndarray,
    audit_mask: np.ndarray,
    audit_is_clean: np.ndarray,
) -> dict:
    """Đo chất lượng cổng lọc trên tập con đã kiểm tay (human audit subset — Slide 75).

    Tham số:
        keep_mask      : mảng bool (N,) toàn bộ gen_pool từ filter_label_trust.
        audit_mask     : mảng bool (N,) đánh dấu M mẫu đã được người kiểm tay.
        audit_is_clean : mảng {0, 1} dài M (1 = mẫu thật sự sạch, 0 = mẫu lỗi nhãn).

    Trả về dict:
        - "kept_in_audit"          : số mẫu được giữ trong tập kiểm tay.
        - "clean_precision_kept"   : tỷ lệ mẫu sạch trong nhóm được giữ (0.0 nếu kept_in_audit == 0).
        - "dirty_rejection_recall" : tỷ lệ mẫu bẩn (audit_is_clean == 0) đã bị loại thành công (1.0 nếu không có mẫu bẩn).
        - "residual_noise_rate"    : 1.0 - clean_precision_kept (0.0 nếu kept_in_audit == 0).
    """
    keep_mask = np.asarray(keep_mask, dtype=bool)
    audit_mask = np.asarray(audit_mask, dtype=bool)
    audit_is_clean = np.asarray(audit_is_clean)

    # Trạng thái giữ/loại của từng mẫu trong tập kiểm tay, và nhãn sạch tương ứng
    kept_flag = keep_mask[audit_mask]          # bool (M,)
    clean_flag = audit_is_clean == 1           # bool (M,)

    kept_in_audit = int(np.sum(kept_flag))
    n_clean_kept = int(np.sum(kept_flag & clean_flag))
    n_dirty = int(np.sum(~clean_flag))

    clean_precision_kept = n_clean_kept / kept_in_audit if kept_in_audit > 0 else 0.0
    # Số mẫu bẩn bị loại = tổng mẫu bẩn - số mẫu bẩn còn được giữ
    dirty_rejected = n_dirty - int(np.sum(kept_flag & ~clean_flag))
    dirty_rejection_recall = dirty_rejected / n_dirty if n_dirty > 0 else 1.0
    dirty_rejection_recall = dirty_rejected / n_dirty if n_dirty > 0 else 1.0

    return {
        "kept_in_audit": kept_in_audit,
        "clean_precision_kept": float(clean_precision_kept),
        "dirty_rejection_recall": float(dirty_rejection_recall),
        "residual_noise_rate": float(1.0 - clean_precision_kept),
    }
