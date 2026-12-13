# Hệ thống Quiz & Multimodal RAG — Hóa học lớp 6–12

Dự án môn **Khai phá dữ liệu**: Hệ thống Quiz ôn tập 3 vai trò (Học sinh, Giáo viên, Quản trị dữ liệu) kết hợp **Multimodal RAG** (truy xuất tri thức SGK + đọc ảnh thí nghiệm/hình vẽ từ Google Drive) và **trích dẫn mở trực tiếp đúng trang sách PDF gốc**.

---

## 1. Hướng dẫn lấy Gemini API Key (miễn phí)
1. Truy cập **Google AI Studio**: https://aistudio.google.com/apikey
2. Đăng nhập bằng tài khoản Google → nhấn **Create API key**.
3. Copy chuỗi API key (dạng `AIzaSy...`).

---

## 2. Chạy trên Google Colab (Khuyên dùng)
1. Upload toàn bộ thư mục `RAG-KPDL` lên **Google Drive** của bạn (ví dụ `MyDrive/RAG-KPDL`).
2. Mở [RAG_Hoa_Hoc_Colab.ipynb](file:///D:/Jobs/RAG-KPDL/RAG_Hoa_Hoc_Colab.ipynb) bằng **Google Colab**.
3. Chạy lần lượt **Bước 1 → Bước 4** (nhập API key ở Bước 2, mở comment `drive.mount` ở Bước 3 để trỏ tới thư mục trên Drive).
4. Chạy **Bước 8** để khởi chạy **Web App Quiz 3 Vai trò** và nhận link mở giao diện web trực tiếp trên Colab!

---

## 3. Chạy trên máy cá nhân

### A. Chạy giao diện Web Quiz 3 Vai trò (`web_app.py`)
```powershell
cd D:\Jobs\RAG-KPDL
.venv\Scripts\activate
uvicorn web_app:app --host 127.0.0.1 --port 8000 --reload
```
Sau đó mở trình duyệt tại: **http://127.0.0.1:8000**

### B. Chạy qua Terminal (`rag_chemistry.py`)
1. Tạo file `.env` từ `.env.example` và điền `GEMINI_API_KEY=...`.
2. Tạo Vector Index (chạy 1 lần):
   ```powershell
   python rag_chemistry.py --build-index
   ```
3. Hỏi đáp hoặc đánh giá:
   ```powershell
   python rag_chemistry.py --ask "Tính chất vật lý của vàng là gì?" --grade 6
   python rag_chemistry.py --chat
   python rag_chemistry.py --eval --n 20
   ```
