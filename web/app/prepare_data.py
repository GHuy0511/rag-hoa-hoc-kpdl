"""Pipeline chuẩn hóa dữ liệu (Unicode NFC, công thức, ảnh cục bộ) và chia chunk theo cấu trúc SGK."""

from __future__ import annotations

import io
import json
import re
import unicodedata
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BASE_DIR.parent
DATASET_PATH = (BASE_DIR / "Hóa_data.xlsx") if (BASE_DIR / "Hóa_data.xlsx").exists() else (PROJECT_ROOT / "Hóa_data.xlsx")
TEXTBOOK_JSONL = BASE_DIR / "data" / "textbooks" / "sgk_hoa_6_12.jsonl"
IMAGES_DIR = BASE_DIR / "data" / "images"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
QUESTIONS_CLEAN_JSONL = PROCESSED_DIR / "questions_clean.jsonl"
CHUNKS_STRUCTURED_JSONL = PROCESSED_DIR / "chunks_structured.jsonl"


def normalize_vietnamese_and_chem(text: Any) -> str:
    """Chuẩn hóa Unicode NFC, khoảng trắng và ký hiệu phản ứng hóa học."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    s = unicodedata.normalize("NFC", str(text))
    s = s.replace("\xa0", " ").replace("\r\n", "\n").replace("\r", "\n")
    s = s.replace("-->", " → ").replace("->", " → ").replace("\\rightarrow", " → ")
    s = s.replace("\\rightleftharpoons", " ⇌ ").replace("<=>", " ⇌ ")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def extract_drive_id(url: str) -> str:
    if not url:
        return ""
    m = re.search(r"/d/([^/]+)|[?&]id=([^&]+)", url)
    return (m.group(1) or m.group(2)) if m else ""


def download_one_image(file_id: str) -> tuple[str, bool]:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    dest = IMAGES_DIR / f"{file_id}.png"
    if dest.exists() and dest.stat().st_size > 100:
        return file_id, True
    dl_url = f"https://drive.google.com/uc?export=download&id={file_id}"
    req = urllib.request.Request(dl_url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = resp.read()
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        img.save(dest, format="PNG")
        return file_id, True
    except Exception:
        return file_id, False


def detect_book_series(book_name: str) -> str:
    b = normalize_vietnamese_and_chem(book_name).lower()
    if "chân trời" in b:
        return "Chân trời sáng tạo"
    if "kết nối" in b:
        return "Kết nối tri thức"
    return "Cánh diều"


def classify_difficulty(question: str, explanation: str = "") -> str:
    txt = f"{question} {explanation}".lower()
    if any(k in txt for k in ("tính ", "bao nhiêu gam", "bao nhiêu mol", "nồng độ", "hiệu suất", "thể tích", "ml ", "gam ")):
        return "Vận dụng"
    if any(k in txt for k in ("vì sao", "tại sao", "giải thích", "hiện tượng", "so sánh", "nhận xét", "kết luận")):
        return "Thông hiểu"
    return "Nhận biết"


def split_markdown_by_structure(content: str, max_chars: int = 1600) -> list[dict[str, str]]:
    """Chia văn bản SGK theo cấu trúc đề mục (## / ### / I. / II.) giữ nguyên ngữ cảnh bài học."""
    sections: list[dict[str, str]] = []
    current_heading = "Nội dung trọng tâm"
    buf: list[str] = []

    def flush() -> None:
        text = "\n".join(buf).strip()
        if not text:
            return
        if len(text) <= max_chars:
            sections.append({"muc": current_heading, "text": text})
        else:
            paras = text.split("\n")
            cur = ""
            for p in paras:
                if len(cur) + len(p) + 1 <= max_chars:
                    cur = f"{cur}\n{p}".strip() if cur else p
                else:
                    if cur:
                        sections.append({"muc": current_heading, "text": cur})
                    cur = p
            if cur:
                sections.append({"muc": current_heading, "text": cur})

    for line in content.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("## ") or s.startswith("### ") or re.match(r"^[IVX]+\.\s+", s):
            flush()
            buf = [s]
            current_heading = s.lstrip("# ").strip()
        else:
            buf.append(s)
    flush()
    return sections


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_excel(DATASET_PATH)

    # 1. Tải toàn bộ ảnh Drive về data/images/<FILE_ID>.png
    unique_ids = sorted(
        {
            extract_drive_id(str(u))
            for u in df["Thư mục ảnh trên Drive"].dropna().tolist()
            if extract_drive_id(str(u))
        }
    )
    print(f"[1/3] Đang tải & kiểm tra {len(unique_ids)} tệp ảnh về {IMAGES_DIR} ...")
    ok_ids: set[str] = set()
    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = [pool.submit(download_one_image, fid) for fid in unique_ids]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Downloading images"):
            fid, ok = fut.result()
            if ok:
                ok_ids.add(fid)
    print(f"    -> Đã có {len(ok_ids)}/{len(unique_ids)} tệp ảnh hợp lệ.")

    # 2. Lưu câu hỏi đã chuẩn hóa NFC + đường dẫn ảnh tương đối trực tiếp tới tệp
    clean_questions: list[dict[str, Any]] = []
    structured_chunks: list[dict[str, Any]] = []

    for idx, row in df.iterrows():
        grade = int(row["Lớp"]) if pd.notna(row["Lớp"]) else 10
        mon = normalize_vietnamese_and_chem(row.get("Môn", "Hóa học")) or (
            "Hóa học" if grade >= 10 else "Khoa học tự nhiên"
        )
        book = normalize_vietnamese_and_chem(row.get("Tên nguồn", ""))
        bo_sach = detect_book_series(book)
        chuong = normalize_vietnamese_and_chem(row.get("Vùng hoặc đối tượng liên quan", "")) or "Hóa học"
        raw_trang = normalize_vietnamese_and_chem(row.get("Trang hoặc URL nguồn", "Trang 1"))
        m_tr = re.search(r"\d+", raw_trang)
        trang = f"Trang {m_tr.group(0)}" if m_tr else "Trang 1"
        q_text = normalize_vietnamese_and_chem(row.get("Câu hỏi", ""))
        choices_raw = normalize_vietnamese_and_chem(row.get("Các phương án", ""))
        ans_full = normalize_vietnamese_and_chem(row.get("Đáp án đúng", ""))
        ans_letter = ans_full[0].upper() if ans_full and ans_full[0].upper() in "ABCD" else "A"
        expl = normalize_vietnamese_and_chem(row.get("Giải thích ngắn", ""))
        muc_do = classify_difficulty(q_text, expl)

        drive_url = normalize_vietnamese_and_chem(row.get("Thư mục ảnh trên Drive", ""))
        fid = extract_drive_id(drive_url)
        img_rel_path = f"data/images/{fid}.png" if (fid and (IMAGES_DIR / f"{fid}.png").exists()) else ""

        q_record = {
            "id": int(idx) + 1,
            "mon": mon,
            "bo_sach": bo_sach,
            "ten_sach": book,
            "lop": grade,
            "chuong": chuong,
            "bai": chuong,
            "trang": trang,
            "dang_cau_hoi": "Trắc nghiệm",
            "muc_do": muc_do,
            "image_path": img_rel_path,
            "drive_url": drive_url,
            "cau_hoi": q_text,
            "cac_phuong_an": choices_raw,
            "dap_an_dung": ans_letter,
            "dap_an_day_du": ans_full,
            "giai_thich": expl,
        }
        clean_questions.append(q_record)

        # Tạo chunk câu hỏi+giải thích gắn đầy đủ metadata
        structured_chunks.append(
            {
                "id": f"q_{idx + 1}",
                "text": f"[{book} | Lớp {grade} | {chuong} | {trang}]\nCâu hỏi: {q_text}\nĐáp án: {ans_full}\nGiải thích: {expl}",
                "mon": mon,
                "bo_sach": bo_sach,
                "ten_sach": book,
                "lop": grade,
                "chuong": chuong,
                "bai": chuong,
                "trang": trang,
                "dang_cau_hoi": "Trắc nghiệm",
                "muc_do": muc_do,
                "image_path": img_rel_path,
            }
        )

    with QUESTIONS_CLEAN_JSONL.open("w", encoding="utf-8") as f:
        for rec in clean_questions:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[2/3] Đã lưu {len(clean_questions)} câu hỏi chuẩn hóa tại {QUESTIONS_CLEAN_JSONL}")

    # 3. Chia chunk dữ liệu SGK theo cấu trúc chương/bài/mục và gắn đầy đủ metadata (kèm trang sách)
    BOOK_PRINTED_PAGES = {
        "SGK Khoa học tự nhiên 6 Cánh diều": 180,
        "SGK Khoa học tự nhiên 7 Cánh diều": 172,
        "SGK Khoa học tự nhiên 8 Cánh diều": 153,
        "SGK Khoa học tự nhiên 9 Cánh diều": 218,
        "SGK Hóa học 10 Cánh diều": 120,
        "SGK Hóa học 11 Cánh diều": 142,
        "SGK Hóa học 11 Chân trời sáng tạo": 136,
        "SGK Hóa học 12 Cánh diều": 152,
        "SGK Hóa học 12 Chân trời sáng tạo": 120,
    }
    # Thu thập trang neo thực tế từ Hóa_data.xlsx theo (lop, bo_sach, chu_de)
    anchor_pages: list[tuple[int, str, str, int]] = []
    for q in clean_questions:
        m_p = re.search(r"\d+", str(q.get("trang") or ""))
        if m_p and q.get("bai"):
            anchor_pages.append((int(q["lop"]), str(q["bo_sach"]), str(q["bai"]).lower(), int(m_p.group(0))))

    if TEXTBOOK_JSONL.exists():
        raw_tb = [json.loads(line) for line in TEXTBOOK_JSONL.open("r", encoding="utf-8") if line.strip()]
        book_lesson_totals: dict[str, int] = {}
        for rec in raw_tb:
            bk = normalize_vietnamese_and_chem(rec.get("book", ""))
            book_lesson_totals[bk] = book_lesson_totals.get(bk, 0) + 1

        book_lesson_seen: dict[str, int] = {}
        tb_count = 0
        for rec in raw_tb:
            grade = int(rec.get("grade", 10))
            mon = normalize_vietnamese_and_chem(rec.get("subject", "Hóa học"))
            book = normalize_vietnamese_and_chem(rec.get("book", ""))
            bo_sach = detect_book_series(book)
            bai = normalize_vietnamese_and_chem(rec.get("title", ""))
            content = normalize_vietnamese_and_chem(rec.get("content", ""))

            book_lesson_seen[book] = book_lesson_seen.get(book, 0) + 1
            l_idx = book_lesson_seen[book]
            l_tot = max(book_lesson_totals.get(book, 20), 1)
            m_bai_num = re.search(r"Bài\s+(\d+)", bai, flags=re.IGNORECASE)
            eff_idx = int(m_bai_num.group(1)) if m_bai_num else l_idx

            # Tìm trang khớp từ Hóa_data.xlsx hoặc nội suy theo tổng số trang sách PDF
            clean_title = re.sub(r"^Lý thuyết\s+|\s*\([^)]*\)\s*$", "", bai, flags=re.IGNORECASE).strip().lower()
            matched_pages = [
                pg
                for (ag, abs_name, abai, pg) in anchor_pages
                if ag == grade and abs_name == bo_sach and clean_title and (clean_title in abai or abai in clean_title)
            ]
            if matched_pages:
                est_page = min(matched_pages)
            else:
                max_pg = BOOK_PRINTED_PAGES.get(book, 140)
                est_page = max(4, min(max_pg, int(round(5 + (max_pg - 10) * (min(eff_idx, l_tot) - 1) / max(l_tot - 1, 1)))))
            trang_str = f"Trang {est_page}"

            # Suy ra chương/chủ đề từ tên bài nếu có
            chuong_match = re.search(r"(Chủ đề\s+\d+|Chương\s+\d+)", bai, flags=re.IGNORECASE)
            chuong = chuong_match.group(1) if chuong_match else bai

            for sec_idx, sec in enumerate(split_markdown_by_structure(content)):
                tb_count += 1
                structured_chunks.append(
                    {
                        "id": f"sgk_{tb_count}",
                        "text": f"[{book} | Lớp {grade} | {bai} | {sec['muc']}]\n{sec['text']}",
                        "mon": mon,
                        "bo_sach": bo_sach,
                        "ten_sach": book,
                        "lop": grade,
                        "chuong": chuong,
                        "bai": bai,
                        "trang": trang_str,
                        "dang_cau_hoi": "Lý thuyết SGK",
                        "muc_do": "Lý thuyết",
                        "image_path": "",
                    }
                )

    with CHUNKS_STRUCTURED_JSONL.open("w", encoding="utf-8") as f:
        for ch in structured_chunks:
            f.write(json.dumps(ch, ensure_ascii=False) + "\n")
    print(f"[3/3] Đã lưu {len(structured_chunks)} chunks cấu trúc SGK tại {CHUNKS_STRUCTURED_JSONL}")


if __name__ == "__main__":
    main()
