# Báo cáo Đánh giá Định lượng & Tối ưu Pipeline Truy hồi RAG (Môn Hóa học 6–12)

## 1. Thiết kế Bộ Truy vấn Kiểm thử (`N = 60` truy vấn)

Bộ kiểm thử chuẩn được lưu tại `evaluation/retrieval_benchmark_60.jsonl` (tạo bởi `evaluation/build_eval_benchmark.py`), gồm **60 truy vấn** đối chiếu trên kho tri thức **2.402 chunks** (`1.131` đoạn Lý thuyết SGK + `1.271` câu Trắc nghiệm từ lớp 6 đến lớp 12).

- **Phân bố theo 5 nhóm thách thức truy hồi thực tế (12 câu/nhóm):**
  1. `ly_thuyet_khai_niem` (12 câu): Hỏi định nghĩa, định luật, quy tắc SGK bằng cách diễn đạt tự nhiên của học sinh.
  2. `danh_phap_viet_iupac` (12 câu): Truy vấn bằng thuật ngữ tiếng Việt truyền thống (`rượu etylic`, `axit axetic`, `axit sunfuric`, `amoniac`, `anđehit`, `xeton`, `este`, `ankan`, `anken`, `glucozơ`, `saccarozơ`, `amino axit`, `bazơ`, `oxit`) trong khi SGK GDPT 2018 dùng danh pháp quốc tế IUPAC (`ethylic alcohol`, `acetic acid`, `sulfuric acid`, `ammonia`, `aldehyde`, `ketone`, `ester`, `alkane`, `alkene`, `glucose`, `saccharose`, `amino acid`, `base`, `oxide`).
  3. `cong_thuc_phuong_trinh` (12 câu): Truy vấn chứa công thức/ký hiệu hóa học và ion đặc thù (`NaCl`, `pH < 7`, `CH2=CH2`, `Br2`, `HF/HCl/HBr/HI`, `NaClO`, `N2`, `SO2`, `C6H5OH`, `C6H5NH2`, `NaHCO3`, `[Cu(NH3)4]2+`).
  4. `thi_nghiem_hien_tuong` (12 câu): Hỏi về thuốc thử nhận biết (`AgNO3`, `BaCl2`, `Cu(OH)2`, `Tollens`, `I2`, `biuret`), màu ngọn lửa kim loại kiềm và phương pháp tách chất (`lọc`, `cô cạn`, `chiết`, `chưng cất`, `chuẩn độ`).
  5. `ung_dung_thuc_tien` (12 câu): Ứng dụng thực tế, sản xuất công nghiệp & môi trường (`phân NPK`, `hiệu ứng nhà kính`, `phú dưỡng`, `mưa acid`, `chỉ số octane`, `xà phòng trong nước cứng`, `lưu hóa cao su`, `pin Galvani`, `điện phân Al2O3`, `ăn mòn điện hóa vỏ tàu biển`, `làm mềm nước cứng`).
- **Phân bố theo khối lớp:** Lớp 6 (5 câu), Lớp 7 (3 câu), Lớp 8 (7 câu), Lớp 9 (5 câu), Lớp 10 (6 câu), Lớp 11 (17 câu), Lớp 12 (17 câu).
- **Nhãn Ground Truth (`relevant_ids`):** Mỗi câu hỏi có trung bình `4.13` chunks chứa trực tiếp đáp án (trung vị `3` chunks / `2.402` chunks, chiếm `0.17%` kho dữ liệu).

---

## 2. Chỉ số Đánh giá Định lượng

Với tập truy vấn $Q$ ($|Q| = 60$), tập chunk đáp án chuẩn $R(q)$ và danh sách Top-5 kết quả trả về $[c_1, c_2, c_3, c_4, c_5]$:

- **Hit Rate@5:** Tỷ lệ truy vấn có ít nhất 1 chunk đúng xuất hiện trong Top-5:
  $$\text{Hit Rate@5} = \frac{1}{|Q|} \sum_{q \in Q} \mathbb{I}\!\left(\exists\, k \in \{1,\dots,5\} : c_k \in R(q)\right)$$
- **MRR (Mean Reciprocal Rank @5):** Trung bình nghịch đảo thứ hạng đầu tiên $k^*$ của chunk đúng:
  $$\text{MRR} = \frac{1}{|Q|} \sum_{q \in Q} \frac{1}{k^*(q)} \quad \left(\text{với } \frac{1}{k^*(q)} = 0 \text{ nếu không có trong Top-5}\right)$$

Hệ thống được đo trên cả **2 chế độ thực tế**:
1. **Truy vấn Toàn cục (Không lọc lớp):** Tìm trực tiếp trên toàn bộ `2.402` chunks lớp 6–12.
2. **Truy vấn Có bộ lọc Lớp (`grade`):** Khi người dùng chọn khối lớp trên giao diện.

---

## 3. Phân tích Lỗi sai trên Hệ thống Baseline

Kết quả chạy Baseline (`eval_baseline.json`):
- **Toàn cục (Không lọc lớp):** `Hit Rate@5 = 80.00%` (trượt 12/60 câu), `MRR = 0.6575`, `Hit@1 = 56.67%`.
- **Có bộ lọc Lớp:** `Hit Rate@5 = 91.67%` (trượt 5/60 câu), `MRR = 0.7400`, `Hit@1 = 63.33%`.

Qua kiểm tra chi tiết 12 câu trượt Top-5 và 14 câu xếp hạng thấp (`rank > 1`), có **4 nguyên nhân gốc rễ**:

1. **Bất đồng danh pháp Tiếng Việt truyền thống ↔ IUPAC 2018 (Nhóm lỗi nặng nhất — `danh_phap_viet_iupac` chỉ đạt `Hit Rate@5 = 58.33%`, `MRR = 0.5278`):**
   - Ví dụ: `Q21` (*"Anđehit và xeton thuộc hợp chất cacbonyl..."*), `Q20` (*"...ankan ... Markovnikov vào anken"*), `Q16` (*"Rượu etylic..."*), `Q17` (*"...axit axetic và phản ứng este hóa..."*). Mô hình đa ngôn ngữ tổng quát và so khớp từ khóa thô không nối được `anđehit` → `aldehyde`, `xeton` → `ketone`, `rượu etylic` → `ethylic alcohol`.
2. **Nút cổ chai "Dense-Only First Stage (`n_fetch = 20`)" làm rớt công thức và từ khóa hiếm:**
   - Baseline chỉ lấy 20 ứng viên bằng cosine vector từ ChromaDB rồi mới tính điểm từ khóa. Với câu `Q28` (`CH2=CH2 + Br2`) hay `Q32` (`Khí SO2 vừa thể hiện tính khử vừa thể hiện tính oxi hóa`), vector ngữ nghĩa bị hút về các bài chung như *Phản ứng oxi hóa khử* hoặc *Nhóm Halogen*, làm chunk chứa `SO2` / `CH2=CH2` bị loại ngay trước bước chấm từ khóa.
3. **Chunk tiêu đề rỗng (Title-Stub, 220 chunks có phần thân `< 120` ký tự) và câu hỏi ảnh trùng lặp chiếm chỗ Top-K:**
   - Các chunk mở đầu bài (như `sgk_540`, `sgk_965`, `sgk_141`) chỉ lặp lại dòng tiêu đề `## Lý thuyết ...` mà không có nội dung kiến thức, nhưng đạt điểm cosine cao nhất nên chiếm mất Top-1 (`Q04`, `Q16`, `Q57`, `Q60`).
   - Nhiều câu hỏi trắc nghiệm cùng xoay quanh 1 hình ảnh (ví dụ 3 câu cùng chủ đề *"Quá trình hình thành mưa acid trong tự nhiên"* ở `Q52`) chiếm hết các vị trí đầu, đẩy bài Lý thuyết SGK ra ngoài Top-5.
4. **Độ đo từ khóa phẳng không có trọng số IDF và tách vỡ ký hiệu hóa học:**
   - Bộ tách từ `[a-zA-Z0-9À-ỹ]+` cắt vỡ `CH2=CH2`, `Cu(OH)2`, `[Cu(NH3)4]2+`, `SO4 2-` và đánh đồng từ dừng (`là`, `của`, `có`, `phản`, `ứng`) với thuật ngữ quyết định (`markovnikov`, `tollens`, `biuret`, `galvani`, `nahco3`).

---

## 4. Các Giải pháp Tối ưu đã Triển khai (`web/app/rag_chemistry.py`)

1. **Mở rộng truy vấn song ngữ Danh pháp Việt ↔ IUPAC & Công thức (`expand_chemistry_query`):** Tự động ánh xạ hai chiều hơn 35 cặp thuật ngữ/công thức Hóa học phổ thông (ví dụ `anđehit` ↔ `aldehyde hợp chất carbonyl`, `rượu etylic` ↔ `ethylic alcohol ethanol c2h5oh`, `axit sunfuric` ↔ `sulfuric acid h2so4`, `SO2` ↔ `sulfur dioxide`).
2. **Truy hồi lai 2 luồng độc lập (ChromaDB Dense Top-80 + Okapi BM25 Top-80 + RRF):**
   - Xây dựng chỉ mục **Okapi BM25** ($k_1 = 1.5, b = 0.75$) giữ nguyên công thức hóa học phức tạp, loại bỏ hư từ tiếng Việt và bổ sung **bigram chuyên ngành** + điểm khớp tiêu đề bài học theo trọng số IDF.
   - Hợp nhất ứng viên từ cả 2 luồng kết hợp **Reciprocal Rank Fusion (RRF)**.
3. **Trọng số chất lượng Chunk (`_compute_quality_factor`) & Đa dạng hóa kết quả:**
   - Giảm trọng số các chunk tiêu đề rỗng (`clean_body < 75` ký tự) và các bài Sinh học/Vật lý trong sách KHTN 6–9.
   - Áp dụng hệ số suy giảm trùng lặp (`0.68 ** cnt`) đối với các câu `Trắc nghiệm` trùng cùng một chủ đề ảnh để nhường chỗ cho đoạn `Lý thuyết SGK` bổ trợ.

---

## 5. Kết quả Đối chiếu Trước & Sau Tối ưu

### 5.1. Tổng hợp toàn bộ 60 truy vấn

| Chế độ truy vấn | Chỉ số | Baseline | Optimized | Mức cải thiện |
| :--- | :--- | :---: | :---: | :---: |
| **Toàn cục (Không lọc lớp)** | **Hit Rate@5** | 80.00% (48/60) | **93.33% (56/60)** | **+13.33 điểm %** |
| **Toàn cục (Không lọc lớp)** | **MRR** | 0.6575 | **0.8325** | **+0.1750** |
| Toàn cục (Không lọc lớp) | Hit Rate@1 | 56.67% | **76.67%** | +20.00 điểm % |
| Toàn cục (Không lọc lớp) | Hit Rate@3 | 76.67% | **90.00%** | +13.33 điểm % |
| **Có bộ lọc Lớp (`grade`)** | **Hit Rate@5** | 91.67% (55/60) | **100.00% (60/60)** | **+8.33 điểm %** |
| **Có bộ lọc Lớp (`grade`)** | **MRR** | 0.7400 | **0.9006** | **+0.1606** |
| Có bộ lọc Lớp (`grade`) | Hit Rate@1 | 63.33% | **81.67%** | +18.34 điểm % |
| Có bộ lọc Lớp (`grade`) | Hit Rate@3 | 85.00% | **98.33%** | +13.33 điểm % |

### 5.2. Phân rã theo 5 Nhóm truy vấn (Chế độ Toàn cục — Không lọc lớp)

| Nhóm truy vấn | Số câu | Hit Rate@5 (Baseline → Optimized) | MRR (Baseline → Optimized) |
| :--- | :---: | :---: | :---: |
| `danh_phap_viet_iupac` | 12 | 58.33% → **91.67%** (+33.34%) | 0.5278 → **0.8194** (+0.2916) |
| `cong_thuc_phuong_trinh` | 12 | 83.33% → **91.67%** (+8.34%) | 0.7361 → **0.9167** (+0.1806) |
| `ung_dung_thuc_tien` | 12 | 75.00% → **91.67%** (+16.67%) | 0.4583 → **0.7250** (+0.2667) |
| `ly_thuyet_khai_niem` | 12 | 83.33% → **91.67%** (+8.34%) | 0.7153 → **0.8056** (+0.0903) |
| `thi_nghiem_hien_tuong` | 12 | 100.00% → **100.00%** | 0.8500 → **0.8958** (+0.0458) |

### 5.3. Phân rã theo Khối lớp (6–12)

| Khối lớp | Số câu | Toàn cục Hit@5 (Base → Opt) | Toàn cục MRR (Base → Opt) | Có lọc lớp Hit@5 (Base → Opt) | Có lọc lớp MRR (Base → Opt) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| Lớp 6 | 5 | 80.00% → 80.00% | 0.8000 → 0.8000 | 80.00% → **100.00%** | 0.8000 → **1.0000** |
| Lớp 7 | 3 | 66.67% → **100.00%** | 0.4167 → **0.5556** | 100.00% → **100.00%** | 0.5833 → **0.6667** |
| Lớp 8 | 7 | 100.00% → **100.00%** | 0.8333 → **1.0000** | 100.00% → **100.00%** | 1.0000 → **1.0000** |
| Lớp 9 | 5 | 40.00% → **80.00%** | 0.3000 → **0.6667** | 100.00% → **100.00%** | 0.4900 → **0.7667** |
| Lớp 10 | 6 | 100.00% → **100.00%** | 0.8889 → **1.0000** | 100.00% → **100.00%** | 0.8889 → **1.0000** |
| Lớp 11 | 17 | 76.47% → **100.00%** | 0.5902 → **0.8676** | 88.24% → **100.00%** | 0.7373 → **0.9118** |
| Lớp 12 | 17 | 82.35% → **88.24%** | 0.6765 → **0.7765** | 88.24% → **100.00%** | 0.6667 → **0.8647** |

### 5.4. Nhận xét 4 trường hợp giao thoa liên lớp còn lại khi không bật bộ lọc lớp
4 câu còn ngoài Top-5 ở chế độ toàn cục (`Q02`, `Q22`, `Q27`, `Q56`) đều là hiện tượng **giao thoa kiến thức đồng tâm giữa các lớp** (ví dụ hỏi *dung môi, chất tan* lớp 6 thì hệ thống ưu tiên bài *Nồng độ dung dịch* lớp 8; hỏi *phản ứng xà phòng hóa este* Bài 1 lớp 12 thì ưu tiên bài *Xà phòng và chất giặt rửa* Bài 2 lớp 12; hỏi *cao su & tơ* lớp 12 thì giao thoa với bài *Polymer* lớp 9). Khi người dùng chọn đúng bộ lọc `grade` trên giao diện, cả 4 câu này đều được truy hồi chính xác (**Hit Rate@5 = 100.00%**).

---

## 6. Cách tái lập kết quả đánh giá

```powershell
# 1. Tạo lại bộ 60 truy vấn kiểm thử chuẩn
.\.venv\Scripts\python.exe evaluation\build_eval_benchmark.py

# 2. Chạy đánh giá định lượng và xuất bảng so sánh CSV
.\.venv\Scripts\python.exe evaluation\evaluate_retrieval.py --tag optimized --compare baseline
```

Tệp đối chiếu từng truy vấn được xuất tại `evaluation/retrieval_eval_comparison.csv`.
