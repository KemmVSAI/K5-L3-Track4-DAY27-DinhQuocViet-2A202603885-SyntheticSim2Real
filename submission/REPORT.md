# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202603885
- **Họ và tên:** Đinh Quốc Việt
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Recall đêm mưa sẽ **tăng ảo (bị thổi phồng)**: các khung liền kề của cùng một cảnh có đặc trưng gần như trùng nhau, khi chúng nằm ở cả train lẫn val thì model đã "nhìn thấy" cảnh kiểm định lúc huấn luyện, nên điểm val cao hơn mức thực tế trên cảnh mới hoàn toàn. |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Nhãn ảo giác (thiếu vật, lệch hộp, vật ma) dạy model học sai → Recall đêm mưa không cải thiện đáng kể hoặc chỉ tăng giả tạo do dữ liệu sinh lệch; ban ngày bị kéo xuống vì tín hiệu nhiễu làm model báo động giả và phân biệt sai, Precision/F1 ban ngày giảm rõ. |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | **Không.** ESS (Kish) sẽ nhỏ hơn nhiều so với 360 mẫu danh nghĩa: 24 khung gốc lặp lại 15 lần chỉ đóng góp tương đương số thông tin của 24 mẫu độc lập (ESS ≈ 24 cho nhóm hiếm), vì mỗi bản sao không mang thêm thông tin nào mới. |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | Nhiễu khớp thống kê thật (Targeted DR) sẽ tốt hơn: căn đúng mean/std từng kênh và dropout đúng tỷ lệ thực đo. Nhiễu rộng quá mức phá hỏng cấu trúc đặc trưng (sim hỏng nặng hơn cả miền thật), model học đặc trưng nhiễu loạn nên Recall kém hơn. |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | **Recall/F1 ban ngày (`day_clear`)** trên tập kiểm định thật sẽ tụt mạnh so với baseline α=0 — đây là chỉ báo quên nhóm cũ; đồng thời khoảng chênh giữa điểm trên tập test có lẫn ảnh sinh và tập test thật sẽ giãn ra. |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

- Recall `v1` khi chia đúng theo cảnh (`honest_split`): ban ngày `day_clear` = 98,89 %, đêm mưa `night_rain` = 58,33 %, `macro_recall` = 88,47 %.
- Recall `v1` khi chia sai theo khung (`leaky_split`): đêm mưa `night_rain` = 77,27 %, độ thổi phồng `optimism_gap` = +18,94 điểm %.
- Giải thích ngắn gọn vì sao điểm tổng (`overall`) và bản chia sai theo khung che khuất sự cố đêm mưa (đối chiếu `results/fig_cp1_slices.png`): Overall recall = 90,85 % vì day_clear chiếm 360/612 mẫu val — nhóm lớn điểm cao "gánh" nhóm hiếm điểm thấp. Ở bản chia sai theo khung, 216/216 cảnh đều xuất hiện ở cả train lẫn val (leaked_val_ratio = 1,0), các khung liền kề của cùng cảnh có đặc trưng bối cảnh tĩnh gần như trùng nhau nên model "nhớ" cảnh val, đẩy Recall đêm mưa lên ảo 77,27 % (+18,94 điểm %) trong khi thật tế chỉ 58,33 % — che khuất hoàn toàn sự cố ca hiếm.

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét từ `results/cp2_label_trust.json` & `cp3_curation.json` |
|---|---|---|
| Tổng mẫu `gen_pool` ban đầu | 640 | Tỷ lệ lỗi ảo giác ~34 % đúng với `halluc_rate` của biến thể dữ liệu MSHV này |
| Bị loại do ảo giác thiếu vật / lệch hộp / vật ma | 72 / 72 / 74 (còn 422) | Precision mẫu sạch trên tập kiểm tay = 100 % (39/39 mẫu giữ đều sạch), dirty_rejection_recall = 100 % |
| Bị loại do rò rỉ tập kiểm định & trùng lặp | 24 rò rỉ + 99 trùng lặp (còn 299) | Rò rỉ bị chặn trước trùng lặp; cosine ≥ 0,95 với real_val bị loại toàn bộ |
| Cỡ mẫu hiệu dụng `ESS` khi oversample ×15 | 215,27 | So với số lượt danh nghĩa = 852 lượt (12 khung đêm mưa train ×15 + phần ban ngày) — ESS chỉ bằng 25 % số lượt danh nghĩa, chứng minh nhân bản không tạo thông tin mới |

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

- Tỷ lệ rớt tín hiệu cảm biến ước lượng từ log đêm mưa chưa gán nhãn `dropout_p` = 0,258, khoảng cách chuẩn L2 `mean_l2_gap` = 10,44.
- Đối chiếu Recall đêm mưa và ban ngày của 4 cấu hình trong `results/cp4_sim_adapt.json` (`real_only`, `raw_sim`, `wide_dr`, `targeted_dr`): `real_only` (đêm mưa 58,33 %, ban ngày 98,89 %) là điểm xuất phát; `raw_sim` (55,00 %, 52,78 %) sập cả hai lát — sim phóng đại biên độ kênh mưa ~3,2–4,4 lần và dịch tâm mạnh nên model học trọng số lệch thang, F1 ban ngày còn 57,40 %; `wide_dr` (63,33 %, 98,89 %) chỉ cải thiện nhẹ vì nhiễu rộng (dropout 78 %, jitter ±340 %) phá nát đặc trưng, model học nhiễu loạn chung chung; `targeted_dr` (96,67 %, 95,56 %) nâng +38,33 điểm % Recall đêm mưa so với `raw_sim` nhờ căn đúng mean/std từng kênh và dropout đúng 25,8 % theo log thật.

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

- Tỷ lệ trộn được chọn `α*` = 0,20; các tỷ lệ bị loại do vi phạm ngưỡng bảo vệ `day_clear_f1` (`max_day_drop = 4,0 %`): 0,45 / 0,65 / 0,85 (F1 ban ngày tụt xuống 92,60 % / 90,22 % / 84,64 % < ngưỡng sàn 93,80 %). Đáng chú ý ở α = 0,85 Recall đêm mưa lên 100 % nhưng F1 ban ngày sập 13,2 điểm % — đúng hiện tượng quên nhóm cũ.
- Ngưỡng quyết định tối ưu sau hiệu chuẩn `calibrated_threshold` = 0,60 (FPR ban ngày = 4,44 % ≤ 5 %), sai số hiệu chuẩn `ECE` = 0,0397.
- So sánh ở cùng ngân sách huấn luyện trên tập kiểm định thật (`results/cp5_mixing.json`):
  - `v1` (`α = 0`): đêm mưa = 58,33 %, F1 ban ngày = 97,80 %.
  - Trộn bừa chưa lọc (`α = 0,30`): đêm mưa = 51,67 %, F1 ban ngày = 74,18 % — tệ hơn cả v1 ở đêm mưa và sập 23,6 điểm % F1 ban ngày.
  - `det-v2` đã lọc + Targeted DR tại `α*`: đêm mưa = 91,67 % (F1 = 94,83 % sau hiệu chuẩn ngưỡng), F1 ban ngày = 95,34 %.
- Vì sao đường chấm trên tập kiểm tra có lẫn ảnh sinh (`corrupted_synth_test_recall` trong `fig_cp5_mixing.png`) lại dẫn tới quyết định sai nếu dùng làm thước đo phát hành? Vì tập đó trộn 80 % ảnh sinh + 20 % thật, model làm tốt trên ảnh sinh do dữ liệu sinh chiếm phần lớn ngân sách huấn luyện — đường recall tăng đơn điệu lên ~97 % khi α cao, ngược hoàn toàn với hiệu năng trên tập thật (F1 ban ngày sập, chỉ số thật chững lại). Nếu chọn α theo thước đo này sẽ chọn α = 0,85 và phát hành model bị quên nhóm ban ngày; thước đo phát hành phải là tập thật sạch, cùng phân phối vận hành.
- Bốn lỗi cài sẵn `B1`, `B2`, `B3`, `B4` đã tìm thấy ở đâu và gây hậu quả gì nếu không sửa? **B1** (`starter/audit.py`, `optimism_gap`): trả `honest - leaky` ngược dấu, làm đo độ thổi phồng rò rỉ thành số âm (−18,94 % thay vì +18,94 %), kết luận sai chiều ảnh hưởng của chia tập. **B2** (`starter/label_trust.py`, `box_area`): nhân `w × h` với hai số âm khi hộp không giao nhau cho diện tích dương lớn, khiến cổng lọc không nhận ra hộp rỗng → mẫu lỗi nhãn lọt qua, precision kiểm tay tụt. **B3** (`starter/sim_adapt.py`, `channel_mean_std`): gộp toàn bộ ma trận thành 1 mean/std duy nhất thay vì từng kênh, khiến bước chuẩn hoá Targeted DR sai hoàn toàn (kênh mưa biên độ ±48 không được căn lại), raw_sim và targeted_dr cùng sập. **B4** (`starter/mixing.py`, `expected_calibration_error`): lấy trung bình đều các bin thay vì trọng số `n_b/N`, một bin thưa lệch lớn phóng đại ECE (0,55 thay vì 0,23), đánh giá sai độ hiệu chuẩn và quyết định hiệu chỉnh ngưỡng nhiệt sai.

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

- Đối chiếu 5 dự đoán ở mục 1 với kết quả sau khi chạy `python run.py all` (dự đoán nào đúng, nào lệch, và vì sao, dựa trên số đo từ dữ liệu `MSHV` của bạn):
  1. **Đúng.** Chia theo khung thổi phồng Recall đêm mưa +18,94 điểm % (58,33 % → 77,27 %); cơ chế: 216/216 cảnh nằm ở cả hai tập, đặc trưng bối cảnh tĩnh (kênh 22–31) khiến val bị "nhớ".
  2. **Đúng và sai một phần.** Trộn thẳng gen_pool chưa lọc (α = 0,30) làm Recall đêm mưa giảm từ 58,33 % xuống 51,67 % và F1 ban ngày sập còn 74,18 % — hậu quả nặng hơn dự đoán (tôi dự đoán "không cải thiện"), vì nhãn ảo giác chiếm ~34 % nguồn sinh và đặc trưng ngược nhãn dạy model phân biệt sai.
  3. **Đúng.** Oversample ×15 cho 852 lượt danh nghĩa nhưng ESS chỉ 215,27 (≈ 25 %) — không tương đương 852 mẫu độc lập; mỗi bản sao không mang thông tin mới.
  4. **Đúng.** Targeted DR (96,67 % Recall đêm mưa) vượt trội wide_dr (63,33 %) và raw_sim (55,00 %) — nhiễu khớp thống kê log thật giữ được cấu trúc đặc trưng.
  5. **Đúng.** Ở α = 0,85, `day_clear_f1` tụt từ 97,80 % xuống 84,64 % (−13,2 điểm %) trong khi Recall đêm mưa 100 % — chính là cảnh báo quên nhóm cũ qua chỉ số ban ngày trên tập kiểm định thật; ngưỡng bảo vệ đã loại đúng 3 tỷ lệ này.
- Đề xuất bước kiểm định tiếp theo ở Buổi 13 (Day 28) trước khi phát hành `det-v2`: (1) Kiểm thử vòng kín trên nhật ký vận hành mới (cảnh hoàn toàn chưa từng thấy, gán nhãn tay một subsample) để xác nhận Recall đêm mưa ≥ 90 % ngoài tập phát triển; (2) Giám sát drift phân phối đặc trưng và tỷ lệ dropout cảm biến theo thời gian thực (dropout_p ước từ 140 log có thể thay đổi theo mùa/thời tiết); (3) So sánh A/B `det-v1` vs `det-v2` với ngưỡng phát hành: Recall đêm mưa ≥ 85 %, F1 ban ngày tụt ≤ 2 điểm %, ECE ≤ 0,05; (4) Kiểm tra cảnh báo giả trên nhóm phụ (day_occluded) vì α = 0,20 làm recall nhóm này giữ 100 % nhưng cần theo dõi precision dài hạn.
