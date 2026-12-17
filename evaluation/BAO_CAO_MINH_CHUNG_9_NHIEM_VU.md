# Hồ sơ Minh chứng, Hình ảnh & File Ghi đo Thực nghiệm (9/9 Nhiệm vụ)

Tài liệu này tổng hợp đầy đủ **hình ảnh chụp thực tế**, **biểu đồ ghi đo định lượng**, **tệp ghi đo thực nghiệm (`.csv`, `.log` có dấu thời gian ISO-8601 & chữ ký SHA-256)** và **tệp đề thi xuất thực tế (`.doc`, `.pdf`)** lưu tại `evaluation/evidence/`.

- **Tệp PDF Hồ sơ Minh chứng Tổng hợp (7 trang A4 ngang, đính kèm nhật ký SHA-256 & 6 hình ảnh/biểu đồ):** `evaluation/evidence/HO_SO_MINH_CHUNG_9_NHIEM_VU.pdf`

---

## 1. Danh mục Tệp Ghi đo Thực nghiệm & Minh chứng Trực quan

### A. Bộ 6 Hình ảnh Chụp Giao diện & Biểu đồ Ghi đo (`evaluation/evidence/`)
1. `chart_01_dataset_chunks_metadata.png`: Biểu đồ phân bố `2.402` chunks (`1.131` Lý thuyết SGK + `1.271` Trắc nghiệm) theo Lớp 6–12 & bảng kiểm định `10/10` trường metadata (`0` lỗi NFC, `816/816` ảnh PNG cục bộ).
2. `chart_02_hit_rate_mrr_optimization.png`: Biểu đồ đối chiếu định lượng `Hit Rate@5` và `MRR` trước tối ưu (Baseline) vs. sau tối ưu (Optimized) trên `60` truy vấn chuẩn và phân rã theo `5` nhóm câu hỏi.
3. `chart_03_latency_and_filter_accuracy.png`: Biểu đồ ghi đo độ trễ truy hồi thực tế (`Median = 216.1 ms`, `Mean = 241.1 ms`) và nhật ký `14/14` phép thử bộ lọc (`Lớp / Chương / Bài`) đạt `100%`.
4. `ui_01_chat_citation_and_refusal.png`: Ảnh chụp trực tiếp phân hệ **Hỏi – Đáp Hóa học (RAG)** có bộ lọc Lớp/Bài, lịch sử trò chuyện, trích dẫn rõ bài & trang SGK, gợi ý câu tiếp theo, nút `Hữu ích` / `Báo lỗi` và từ chối câu hỏi ngoài phạm vi (`World Cup 2022`).
5. `ui_02_teacher_exam_export.png`: Ảnh chụp trực tiếp phân hệ **Tạo & Xuất Đề (Giáo viên)** đang mở mã đề `HOA10-5245`, hiển thị ký hiệu đồng vị hóa học (`⁵₂X, ⁷₃Y`), chỉnh sửa tiêu đề/câu hỏi và nút `Xuất Word` / `Xuất PDF`.
6. `ui_03_mobile_quiz_feedback.png`: Ảnh chụp trực tiếp **Giao diện Điện thoại (`390×844` responsive)** ở chế độ làm trắc nghiệm tương tác có nút sinh câu hỏi AI RAG theo dạng bài, hình ảnh phân tử phân cực (`δ⁺, δ⁻`), chấm đúng/sai tức thì và thanh vàng **Gợi ý bài cần ôn lại**.

### B. Bộ Tệp Ghi đo Định lượng & Nhật ký Kiểm định (`evaluation/evidence/measurements/`)
1. `full_verification_run.log`: Nhật ký ghi đo có dấu thời gian `2026-12-17T13:12:12`, cấu hình môi trường (`Python 3.13.12`, `ChromaDB`), thống kê độ trễ `Mean / Median / P95`, chỉ số `Hit Rate@5`, `MRR` và mã băm **SHA-256** của toàn bộ tệp dữ liệu.
2. `benchmark_60_queries_measured.csv`: Bảng ghi đo chi tiết từng câu trong `60` truy vấn (`baseline_rank`, `optimized_rank`, `hit@5`, `rr`, `latency_global_ms`, `latency_grade_filtered_ms`, `top1_chunk_id`, `top1_book`, `top1_page`).
3. `vector_filter_measurements.csv`: Bảng ghi đo `14` phép thử bộ lọc metadata (`Lọc Lớp`, `Lọc Lớp + Chương`, `Lọc Lớp + Bài`, `Lọc Lớp + Chương + Bài`) từ Lớp 6 đến Lớp 12 kèm thời gian phản hồi `ms`.
4. `dataset_chunks_by_grade.csv`: Thống kê chi tiết số chunk lý thuyết, số câu trắc nghiệm, số ảnh, số bài học và tỷ lệ chuẩn NFC/metadata theo từng khối lớp `6–12`.
5. `sample_exam_HOA10-5245.doc` & `sample_exam_HOA10-5245.pdf`: Hai tệp đề kiểm tra Word & PDF xuất thực tế từ hệ thống kèm bảng đáp án và nguồn trang SGK.
6. `task1_...json` → `task9_...json` & `verification_summary_9_tasks.json`: Đầu ra kiểm chứng tự động End-to-End của từng nhiệm vụ (**9/9 PASS**).

---

## 2. Minh họa Trực quan nhúng trong Báo cáo

### Biểu đồ 1 — Phân bố 2.402 Chunks & Kiểm định Metadata (Nhiệm vụ 1 & 2)
![Phân bố Chunks và Kiểm định Metadata](./evidence/chart_01_dataset_chunks_metadata.png)

### Biểu đồ 2 — Đánh giá Định lượng Hit Rate@5 & MRR Trước và Sau Tối ưu (Nhiệm vụ 9)
![Hit Rate@5 và MRR](./evidence/chart_02_hit_rate_mrr_optimization.png)

### Biểu đồ 3 — Ghi đo Độ trễ Truy hồi (ms) & 14 Phép thử Bộ lọc Lớp/Chương/Bài (Nhiệm vụ 2 & 9)
![Độ trễ và Bộ lọc](./evidence/chart_03_latency_and_filter_accuracy.png)

### Ảnh chụp Giao diện 1 — Luồng Hỏi – Đáp RAG, Trích dẫn Bài/Trang & Từ chối Ngoài phạm vi (Nhiệm vụ 2, 6, 8)
![Giao diện Hỏi Đáp RAG](./evidence/ui_01_chat_citation_and_refusal.png)

### Ảnh chụp Giao diện 2 — Công cụ Giáo viên Tạo, Chỉnh sửa & Xuất Đề Word/PDF (Nhiệm vụ 3, 5)
![Giao diện Giáo viên](./evidence/ui_02_teacher_exam_export.png)

### Ảnh chụp Giao diện 3 — Giao diện Điện thoại (390×844), Trắc nghiệm Tương tác, Sinh câu hỏi AI & Gợi ý Ôn tập (Nhiệm vụ 3, 4, 5, 7)
![Giao diện Mobile & Trắc nghiệm](./evidence/ui_03_mobile_quiz_feedback.png)
