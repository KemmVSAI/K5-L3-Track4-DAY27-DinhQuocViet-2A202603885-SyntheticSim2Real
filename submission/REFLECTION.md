# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng (ghi `Không sử dụng` nếu tự làm hoàn toàn): Claude Code (Claude Opus 5, Anthropic) chạy trong ứng dụng desktop.
- Mục đích sử dụng (giải thích khái niệm, gợi ý cú pháp NumPy, rà lỗi test...): AI hỗ trợ: dịch spec trong docstring thành cài đặt NumPy, gợi ý xử lý ca biên (lát cắt rỗng, chia 0, thứ tự ưu tiên lọc), tham gia gỡ lỗi khi pytest fail.

## 2. Kiểm chứng độc lập

- Nêu ít nhất một kết quả hoặc đoạn mã bạn đã tự kiểm chứng bằng số đo / test (và nếu công cụ AI từng gợi ý sai, nêu rõ chỗ sai và cách phát hiện): (1) **Gợi ý sai của AI, phát hiện bằng test**: ở CP2, bản cài đầu của `audit_filter_quality` (AI đề xuất) fail test — trả `clean_precision_kept = 0,683` thay vì ≥ 0,95. Tôi tự in từng mẫu kiểm tay kèm `audit_is_clean` để đối chiếu, tìm ra gốc rễ: dùng `len()` của mảng bool trạng thái (60 phần tử) thay vì `np.sum()` (41 mẫu giữ thật) và lấy chỉ mục không thẳng hàng giữa `audit_is_clean` (dài M) với trạng thái keep; tôi sửa bằng boolean mask song song giữa hai mảng, chạy lại `python run.py check CP2` đạt `clean_precision_kept = 1,0`, `dirty_rejection_recall = 1,0`. (2) **Tính tay B4**: ví dụ 9 mẫu ở bin [0.8, 0.9] + 1 mẫu ở bin [0.0, 0.1], y = 1 hết — ECE đúng = 0,9 × 0,15 + 0,1 × 0,95 = 0,23 (trọng số n_b/N), bản lỗi B4 lấy trung bình đều bin cho 0,55; hàm sau sửa ra đúng 0,23. (3) **Số đo độc lập**: `python evaluate.py` cho 69,71/70 trên P1, P2 khớp từng dòng rubric; `python run.py submit-check` in SẴN SÀNG NỘP.
