"""Xuất dữ liệu tĩnh cho GitHub Pages vào thư mục `docs/` (chạy không cần backend Python)."""

from __future__ import annotations

import json
import shutil
import sys
import urllib.parse
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from rag_chemistry import BASE_DIR, CHUNKS_PATH, RAW_DIR
from web_app import BOOK_TO_PDF, GRADE_DEFAULT_PDF, load_pdf_offsets, load_questions_db, parse_choices


def main() -> None:
    docs_dir = BASE_DIR / "docs"
    data_out = docs_dir / "data"
    pdfs_out = docs_dir / "pdfs"
    data_out.mkdir(parents=True, exist_ok=True)
    pdfs_out.mkdir(parents=True, exist_ok=True)

    # 1. Copy 9 file PDF gốc vào docs/pdfs/
    copied = 0
    for pdf in sorted(RAW_DIR.glob("*.pdf")):
        dest = pdfs_out / pdf.name
        if not dest.exists() or dest.stat().st_size != pdf.stat().st_size:
            shutil.copy2(pdf, dest)
        copied += 1
    print(f"[1/3] Đã đồng bộ {copied} file PDF vào {pdfs_out}")

    # 2. Xuất questions.json với đường dẫn tương đối ./pdfs/...
    offsets = load_pdf_offsets()
    questions = load_questions_db()
    static_questions = []
    for q in questions:
        book = q["source_book"].strip()
        pdf_file = BOOK_TO_PDF.get(book)
        if not pdf_file:
            for k, v in BOOK_TO_PDF.items():
                if k.lower() in book.lower() or book.lower() in k.lower():
                    pdf_file = v
                    break
        if not pdf_file:
            pdf_file = GRADE_DEFAULT_PDF.get(int(q["grade"]), "SGK_Hoa_hoc_10_Canh_dieu.pdf")

        printed_page = q.get("pdf_page", 1)
        # load_questions_db đã cộng offset, nhưng đảm bảo đọc lại chuẩn xác
        from web_app import parse_page_number

        p_num = max(1, parse_page_number(q["source_page"]) + int(offsets.get(pdf_file, 0)))
        static_questions.append(
            {
                "id": q["id"],
                "grade": q["grade"],
                "topic": q["topic"],
                "source_book": q["source_book"],
                "source_page": q["source_page"],
                "pdf_url": f"./pdfs/{urllib.parse.quote(pdf_file)}#page={p_num}",
                "image_url": q["image_url"],
                "question": q["question"],
                "choices_raw": q["choices_raw"],
                "choices": parse_choices(q["choices_raw"]),
                "correct_letter": q["correct_letter"],
                "explanation": q["explanation"],
            }
        )

    q_path = data_out / "questions.json"
    q_path.write_text(json.dumps(static_questions, ensure_ascii=False), encoding="utf-8")
    print(f"[2/3] Đã xuất {len(static_questions)} câu hỏi vào {q_path}")

    # 3. Xuất chunks.json để tìm kiếm SGK ngay trên trình duyệt
    chunks_out = []
    if CHUNKS_PATH.exists():
        for line in CHUNKS_PATH.open("r", encoding="utf-8"):
            if not line.strip():
                continue
            c = json.loads(line)
            book = c.get("book", "")
            pdf_file = BOOK_TO_PDF.get(book.strip()) or GRADE_DEFAULT_PDF.get(
                int(c.get("grade", 10)), "SGK_Hoa_hoc_10_Canh_dieu.pdf"
            )
            chunks_out.append(
                {
                    "id": c["id"],
                    "grade": c["grade"],
                    "book": book,
                    "title": c.get("title", ""),
                    "text": c["text"],
                    "pdf_url": f"./pdfs/{urllib.parse.quote(pdf_file)}",
                }
            )
    c_path = data_out / "chunks.json"
    c_path.write_text(json.dumps(chunks_out, ensure_ascii=False), encoding="utf-8")
    print(f"[3/3] Đã xuất {len(chunks_out)} chunks SGK vào {c_path}")


if __name__ == "__main__":
    main()
