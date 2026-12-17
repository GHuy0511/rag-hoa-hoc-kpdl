# Hệ thống Ôn tập & Hỏi – Đáp Multimodal RAG môn Hóa học (Lớp 6–12)

Dự án được tổ chức thành **2 thư mục chức năng tách biệt** để dễ theo dõi và vận hành:
- **`web/`**: Toàn bộ mã nguồn Backend/Frontend, dữ liệu SGK, ảnh minh họa, Vector Database ChromaDB và trình khởi chạy Web App.
- **`evaluation/`**: Toàn bộ công cụ kiểm chứng hệ thống, xác minh dữ liệu/bảo mật, bộ 60 truy vấn kiểm thử chuẩn và báo cáo đánh giá định lượng (`Hit Rate@5`, `MRR`).

---

## 1. Cấu trúc thư mục dự án

```text
RAG-KPDL/
├── web/                                # [1] THƯ MỤC VẬN HÀNH WEB APP & LÕI RAG
│   ├── run_web.bat                     # Nhấp đúp để chạy ngay Web App tại http://127.0.0.1:8000
│   ├── app/
│   │   ├── web_app.py                  # Backend FastAPI phục vụ giao diện Web, Trắc nghiệm, Xuất đề & RAG API
│   │   ├── rag_chemistry.py            # Lõi Hybrid RAG (ChromaDB + Okapi BM25 + Mở rộng Việt-IUPAC + Gemini)
│   │   ├── prepare_data.py             # Làm sạch NFC, tải ảnh cục bộ & chia chunk theo cấu trúc SGK
│   │   ├── crawl_textbooks.py          # Thu thập lý thuyết SGK Hóa học / KHTN lớp 6–12
│   │   ├── build_github_pages.py       # Xuất bản tĩnh vào web/docs/
│   │   └── static/
│   │       └── index.html              # Giao diện người dùng (Trắc nghiệm, Chatbot RAG, Giáo viên)
│   ├── data/
│   │   ├── raw/                        # 9 file PDF Sách giáo khoa gốc (lớp 6–12)
│   │   ├── textbooks/                  # Dữ liệu lý thuyết SGK (.md & sgk_hoa_6_12.jsonl)
│   │   ├── processed/                  # Dữ liệu chuẩn hóa (questions_clean.jsonl, chunks_structured.jsonl)
│   │   ├── images/                     # 816 tệp ảnh minh họa câu hỏi tải về cục bộ
│   │   ├── questions_db.json           # Cache câu hỏi đồng bộ tự động từ Hóa_data.xlsx
│   │   └── pdf_offsets.json            # Cấu hình bù độ lệch trang PDF
│   ├── index/
│   │   ├── chroma_db/                  # Vector Database ChromaDB (collection hoa_hoc_6_12)
│   │   ├── chunks.jsonl                # Danh sách 2.402 chunks đã lập chỉ mục
│   │   └── embeddings.npy              # Ma trận vector embedding tiếng Việt
│   ├── docs/                           # Bản Web tĩnh xuất cho GitHub Pages
│   └── deploy/                         # Cấu hình triển khai Cloud (Dockerfile, render.yaml)
│
├── evaluation/                         # [2] THƯ MỤC KIỂM CHỨNG, XÁC MINH & ĐÁNH GIÁ
│   ├── run_verify.bat                  # Nhấp đúp để chạy kiểm chứng dữ liệu, ChromaDB & bảo mật API key
│   ├── verify_system.py                # Kiểm tra tự động NFC, đường dẫn ảnh, 10 trường metadata & quét API key
│   ├── build_eval_benchmark.py         # Xây dựng bộ 60 truy vấn kiểm thử chuẩn (5 nhóm, lớp 6–12)
│   ├── evaluate_retrieval.py           # Đo lường Hit Rate@5 & MRR, xuất bảng đối chiếu CSV/JSON
│   ├── REPORT_EVAL_RETRIEVAL.md        # Báo cáo phân tích định lượng & tối ưu lỗi sai truy hồi
│   ├── retrieval_benchmark_60.jsonl    # Bộ 60 truy vấn kiểm thử có nhãn Ground Truth
│   ├── retrieval_eval_comparison.csv   # Bảng CSV đối chiếu kết quả từng câu (Baseline vs Optimized)
│   ├── eval_baseline.json              # Kết quả đánh giá trước tối ưu
│   └── eval_optimized.json             # Kết quả đánh giá sau tối ưu
│
├── Hóa_data.xlsx                       # Tệp dữ liệu câu hỏi Excel gốc của nhóm (tự động đồng bộ vào web/)
├── requirements.txt                    # Danh sách 14 thư viện Python đã xuất từ môi trường .venv
├── .env.example                        # Tệp mẫu cấu hình biến môi trường GEMINI_API_KEY
└── .gitignore                          # Loại trừ .venv, .env và cache khi đẩy lên Git
```

---

## 2. Hướng dẫn Cài đặt Môi trường

- **Yêu cầu:** Python `3.11+` (đã kiểm thử ổn định trên Python `3.13.12`) và Gemini API Key lấy tại [Google AI Studio](https://aistudio.google.com/apikey).

```powershell
cd D:\Jobs\RAG-KPDL

# 1. Tạo và kích hoạt môi trường ảo
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Cài đặt thư viện
pip install --upgrade pip
pip install -r requirements.txt

# 3. Tạo file .env từ mẫu và điền GEMINI_API_KEY của bạn
copy .env.example .env
```

> **Bảo mật API Key:** Không đặt API Key trực tiếp trong mã nguồn (`.py`, `.html`, `.bat`). Tệp `.env` đã được khai báo trong `.gitignore`.

---

## 3. Hướng dẫn Vận hành Web App (`web/`)

### Cách 1: Chạy nhanh bằng 1 cú nhấp chuột (Windows)
Mở thư mục `web/` và nhấp đúp **`web\run_web.bat`** — ứng dụng sẽ tự mở tại **`http://127.0.0.1:8000`**.

### Cách 2: Chạy lại từng bước từ dòng lệnh
```powershell
cd D:\Jobs\RAG-KPDL

# Bước 1 (chạy khi cập nhật Hóa_data.xlsx): Chuẩn hóa NFC, tải ảnh & chia chunk SGK
.\.venv\Scripts\python.exe web\app\prepare_data.py

# Bước 2: Xây dựng ChromaDB Vector Database tiếng Việt
.\.venv\Scripts\python.exe web\app\rag_chemistry.py --build-index

# Bước 3: Khởi chạy server Web App
.\.venv\Scripts\uvicorn.exe --app-dir web app.web_app:app --host 127.0.0.1 --port 8000
```

---

## 4. Hướng dẫn Chạy Kiểm chứng & Đánh giá (`evaluation/`)

- **Chạy kiểm chứng tổng thể (NFC, 816 tệp ảnh, metadata 2.402 chunks, bộ lọc ChromaDB, quét `0` API key cứng):**
  Nhấp đúp **`evaluation\run_verify.bat`** hoặc chạy:
  ```powershell
  .\.venv\Scripts\python.exe evaluation\verify_system.py
  ```
- **Tạo lại bộ 60 truy vấn kiểm thử & đo chỉ số `Hit Rate@5`, `MRR`:**
  ```powershell
  .\.venv\Scripts\python.exe evaluation\build_eval_benchmark.py
  .\.venv\Scripts\python.exe evaluation\evaluate_retrieval.py --tag optimized --compare baseline
  ```
  Xem báo cáo chi tiết tại `evaluation/REPORT_EVAL_RETRIEVAL.md` và bảng đối chiếu từng câu tại `evaluation/retrieval_eval_comparison.csv`.
