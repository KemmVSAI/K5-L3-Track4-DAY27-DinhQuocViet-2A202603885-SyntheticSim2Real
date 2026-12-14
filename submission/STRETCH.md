# Kết quả phần mở rộng (Stretch) · Lab Day 27

- **MSHV:** 2A202603885
- **Dữ liệu:** `data/my_data/` sinh từ MSHV trên; chạy bằng `python stretch/tune_trust.py` và `python stretch/hard_mining.py`.

## ST1 (+5) · Hiệu chỉnh ngưỡng Label Trust từ tập kiểm tay

**Cách làm** (`stretch/tune_trust.py`): quét lưới 9×9 cặp `(min_iou, min_score)` với bước 0,05 (min_iou ∈ [0,40; 0,80], min_score ∈ [0,35; 0,75]) trên 60 mẫu kiểm tay, điều kiện `clean_precision_kept >= 0.98`, trong số đó chọn cặp giữ được nhiều mẫu nhất (hoà ưu tiên ngưỡng lỏng hơn để đỡ loại oan mẫu sạch ngoài tập kiểm tay). Sau đó chạy lại toàn chuỗi CP2→CP5 với từng cặp ngưỡng để đo Recall `night_rain` trên tập kiểm định thật.

**Kết quả quét lưới:**

- Cặp tối ưu: **`min_iou = 0,40`, `min_score = 0,35`** — trên tập kiểm tay đạt `clean_precision_kept = 1,000`, `dirty_rejection_recall = 1,000`, `kept_in_audit = 39/60` (bằng đúng số mẫu sạch có trong audit).
- Kết quả CP5: Recall `night_rain` = **91,67 %** ở cả hai cấu hình → **chênh lệch = +0,00 điểm %** so với ngưỡng cố định (0,60, 0,55); `α*` = 0,20 và ngưỡng hiệu chuẩn 0,60 cũng không đổi.

**Vì sao ngưỡng lỏng hơn không giữ thêm mẫu nào?** Đối chiếu phân phối trên toàn 640 mẫu `gen_pool`: không có mẫu nào nằm trong "vùng giáp ranh" giữa hai ngưỡng — mọi mẫu có `score ≥ 0,35` và `iou ≥ 0,40` nhưng bị ngưỡng gốc (0,60, 0,55) loại đều là mẫu **vật ma** (`ghost_count > 0`) hoặc hộp verifier rỗng (`area ≤ 0`), nên vẫn bị cổng ưu tiên cao hơn chặn dù nới hai ngưỡng còn lại. Tập kiểm tay 60 mẫu cũng vậy: mẫu sạch có `score` thấp nhất 0,728 và `iou` thấp nhất 0,714 — cách rất xa cả hai ngưỡng — nên mọi cặp ngưỡng từ (0,40, 0,35) đến (0,60, 0,55) cho cùng một tập giữ.

**Kết luận:** với dữ liệu MSHV này, tập kiểm tay xác nhận ngưỡng cố định (0,60, 0,55) đang nằm ở "vùng bằng phẳng" (plateau) của không gian ngưỡng — không thể cải thiện độ phủ mà không hy sinh precision. Giá trị của ST1 là **chứng minh bằng lưới quét 81 cặp rằng (0,60, 0,55) đã tối ưu trên dữ liệu này**, và script tự thích nghi: nếu dữ liệu khác có nhiễu đắt đỏ hơn, lưới sẽ tự tìm ngưỡng đúng thay vì đoán.

## ST2 (+5) · Hard-Example Curation — hard-mining 50 % vs random 50 %

**Cách làm** (`stretch/hard_mining.py`): chấm độ bất định của `det-v1` trên kho tổng hợp đã làm sạch (299 mẫu sau Label Trust + khử rò rỉ/trùng lặp), giữ **150 mẫu (50 %)** có `|p − 0,5|` nhỏ nhất (gần biên quyết định nhất, hoà ưu tiên chỉ số nhỏ hơn). Đối chứng là 150 mẫu chọn **ngẫu nhiên** (seed 42) từ cùng kho 299 mẫu. Hai kho 150 mẫu này đều được ghép với 407 mẫu sim Targeted DR rồi chạy đúng quy trình CP5 (sweep 7 giá trị α, chọn `α*` với `max_day_drop = 4 %`, hiệu chuẩn ngưỡng) — cùng ngân sách tuyệt đối.

**Bằng chứng hai kho khác nhau về độ khó:** `|p − 0,5|` trung bình của kho hard-mining = **0,158** so với 0,277 của kho gốc (baseline toàn kho) — chọn đúng các mẫu gần biên.

**Đường cong trộn α (Recall `night_rain` trên tập kiểm định thật):**

| α | Random 50 % | Hard-mining 50 % | F1 `day_clear` (rand / hard) |
|---|---|---|---|
| 0,00 | 58,33 % | 58,33 % | 97,80 % / 97,80 % |
| 0,10 | 88,33 % | 88,33 % | 96,44 % / 96,70 % |
| 0,20 | **96,67 %** | 95,00 % | 95,05 % / 95,34 % |
| 0,30 | 96,67 % | **96,67 %** | 94,51 % / 94,51 % |
| 0,45 | 96,67 % | 96,67 % | 92,86 % / 92,56 % |
| 0,65 | 98,33 % | 98,33 % | 90,16 % / 90,71 % |
| 0,85 | 98,33 % | 98,33 % | 84,10 % / 85,71 % |

- **Random 50 %:** `α*` = 0,20 → Recall `night_rain` = 96,67 %.
- **Hard-mining 50 %:** `α*` = 0,30 → Recall `night_rain` = 96,67 %.
- **Kết luận:** hai cách **hòa nhau về Recall đỉnh** (96,67 %) nhưng hard-mining đạt đỉnh **muộn hơn** (α = 0,30 so với 0,20) và tại α = 0,20 Recall thấp hơn 1,67 điểm % — trên dữ liệu MSHV này kho hard-mining nhiều mẫu biên gây "dồn ứ" tín hiệu bất định, cần trộn sâu hơn mới bão hòa. Bù lại, hard-mining nhẹ hơn về quên nhóm cũ ở α cao (F1 `day_clear` 85,71 % so với 84,10 % tại α = 0,85).

**Đọc kinh nghiệm:** lợi ích của hard-mining không phải là "luôn tăng Recall" mà là **thay đổi hình dáng đường cong trộn** — cần sweep lại `α*` mỗi khi đổi chiến lược tuyển mẫu; nếu chọn α theo kinh nghiệm từ kho random sẽ chọn nhầm 0,20 cho kho hard-mining và mất 1,67 điểm % Recall.

**Biểu đồ:** `results/fig_st2_hard_mining.png`; **số liệu đầy đủ:** `results/stretch_st1_tune_trust.json`, `results/stretch_st2_hard_mining.json`.
