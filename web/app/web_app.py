"""Web App Quiz & Multimodal RAG Môn Hóa học (Lớp 6-12) — 3 Vai trò: Học sinh, Giáo viên, Quản trị dữ liệu.

Chạy server:
    uvicorn web_app:app --host 127.0.0.1 --port 8000 --reload
Mở trình duyệt:
    http://127.0.0.1:8000
"""

from __future__ import annotations

import io
import json
import os
import random
import re
import string
import urllib.parse
import urllib.request
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from PIL import Image

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from rag_chemistry import (
    BASE_DIR,
    CHROMA_DIR,
    CHUNKS_PATH,
    DATASET_PATH,
    EMBEDDINGS_PATH,
    IMAGE_CACHE_DIR,
    IMAGES_DIR,
    PROJECT_ROOT,
    RAW_DIR,
    ChemistryRAG,
    build_index,
    get_client,
)

load_dotenv(PROJECT_ROOT / ".env")
load_dotenv(BASE_DIR / ".env")

STATIC_DIR = APP_DIR / "static"
QUESTIONS_DB_PATH = BASE_DIR / "data" / "questions_db.json"
EXAMS_PATH = BASE_DIR / "data" / "exams.json"
PDF_OFFSETS_PATH = BASE_DIR / "data" / "pdf_offsets.json"

BOOK_TO_PDF = {
    "SGK Khoa học tự nhiên 6 Cánh diều": "SGK KHTN 6 CD.pdf",
    "SGK Khoa học tự nhiên 7 Cánh diều": "SGK_KHTN_7_Canh_dieu.pdf",
    "SGK Khoa học tự nhiên 8 Cánh diều": "SGK KHTN 8 CD.pdf",
    "SGK Khoa Học 9 KHTT Cánh Diếu": "SGK KHTN 9 CÁNH DIỀU-HTĐ.pdf",
    "SGK Hóa học 10 Cánh Diều": "SGK_Hoa_hoc_10_Canh_dieu.pdf",
    "SGK Hóa Học lớp 11 Cánh Diều": "SGK_Hoa_hoc_11_Canh_dieu.pdf",
    "SGK Hóa Học lớp 11 Chân Trời Sáng Tạo": "SGK_Hoa_hoc_11_Chan_troi_sang_tao.pdf",
    "SGK Hoá học 12 Cánh diều": "SGK_Hoa_hoc_12_Canh_dieu.pdf",
    "SGK Hoá học 12 Chân trời sáng tạo": "SGK_Hoa_hoc_12_Chan_troi_sang_tao.pdf",
}

GRADE_DEFAULT_PDF = {
    6: "SGK KHTN 6 CD.pdf",
    7: "SGK_KHTN_7_Canh_dieu.pdf",
    8: "SGK KHTN 8 CD.pdf",
    9: "SGK KHTN 9 CÁNH DIỀU-HTĐ.pdf",
    10: "SGK_Hoa_hoc_10_Canh_dieu.pdf",
    11: "SGK_Hoa_hoc_11_Canh_dieu.pdf",
    12: "SGK_Hoa_hoc_12_Canh_dieu.pdf",
}

app = FastAPI(title="RAG-KPDL Hóa học 6-12", version="1.0.0")
STATIC_DIR.mkdir(parents=True, exist_ok=True)
IMAGES_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/local-images", StaticFiles(directory=str(IMAGES_DIR)), name="local-images")


def parse_page_number(page_str: str) -> int:
    m = re.search(r"\d+", str(page_str or ""))
    return int(m.group(0)) if m else 1


def classify_difficulty(question: str, explanation: str = "") -> str:
    """Phân loại mức độ câu hỏi: Nhận biết, Thông hiểu, Vận dụng."""
    txt = f"{question} {explanation}".lower()
    if any(k in txt for k in ("tính ", "bao nhiêu gam", "bao nhiêu mol", "nồng độ", "hiệu suất", "thể tích", "ml ", "gam ")):
        return "Vận dụng"
    if any(k in txt for k in ("vì sao", "tại sao", "giải thích", "hiện tượng", "so sánh", "nhận xét", "kết luận")):
        return "Thông hiểu"
    return "Nhận biết"


def load_pdf_offsets() -> dict[str, int]:
    if PDF_OFFSETS_PATH.exists():
        return json.loads(PDF_OFFSETS_PATH.read_text(encoding="utf-8"))
    return {}


def resolve_pdf_link(book_name: str, grade: int, page_str: str) -> dict[str, Any]:
    clean_book = (book_name or "").strip()
    pdf_file = BOOK_TO_PDF.get(clean_book)
    if not pdf_file:
        for k, v in BOOK_TO_PDF.items():
            if k.lower() in clean_book.lower() or clean_book.lower() in k.lower():
                pdf_file = v
                break
    if not pdf_file:
        pdf_file = GRADE_DEFAULT_PDF.get(int(grade or 10), "SGK_Hoa_hoc_10_Canh_dieu.pdf")

    printed_page = parse_page_number(page_str)
    offset = int(load_pdf_offsets().get(pdf_file, 0))
    pdf_page = max(1, printed_page + offset)
    encoded_file = urllib.parse.quote(pdf_file)
    exists = (RAW_DIR / pdf_file).exists()
    return {
        "pdf_file": pdf_file,
        "printed_page": printed_page,
        "page_num": pdf_page,
        "pdf_url": f"/pdfs/{encoded_file}#page={pdf_page}" if exists else "",
        "exists": exists,
    }


def _sync_from_excel() -> list[dict[str, Any]]:
    """Đọc mới toàn bộ dữ liệu từ Hóa_data.xlsx và ghi cache ra questions_db.json."""
    df = pd.read_excel(DATASET_PATH)
    records: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        grade = int(row["Lớp"]) if pd.notna(row["Lớp"]) else 10
        book = str(row["Tên nguồn"]).strip() if pd.notna(row["Tên nguồn"]) else ""
        page_str = str(row["Trang hoặc URL nguồn"]).strip() if pd.notna(row["Trang hoặc URL nguồn"]) else "Trang 1"
        img_url = str(row["Thư mục ảnh trên Drive"]).strip() if pd.notna(row["Thư mục ảnh trên Drive"]) else ""
        ans_full = str(row["Đáp án đúng"]).strip() if pd.notna(row["Đáp án đúng"]) else ""
        ans_letter = ans_full[0].upper() if ans_full and ans_full[0].upper() in "ABCD" else "A"
        pdf_info = resolve_pdf_link(book, grade, page_str)
        records.append(
            {
                "id": int(idx) + 1,
                "subject": str(row.get("Môn", "Hóa học")).strip(),
                "grade": grade,
                "topic": str(row.get("Vùng hoặc đối tượng liên quan", "")).strip()
                or str(row.get("Chủ đề", "")).strip(),
                "source_book": book,
                "source_page": page_str,
                "pdf_url": pdf_info["pdf_url"],
                "pdf_page": pdf_info["page_num"],
                "image_url": img_url,
                "question": str(row.get("Câu hỏi", "")).strip(),
                "choices_raw": str(row.get("Các phương án", "")).strip(),
                "correct_letter": ans_letter,
                "correct_text": ans_full,
                "explanation": str(row.get("Giải thích ngắn", "")).strip(),
            }
        )
    QUESTIONS_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    QUESTIONS_DB_PATH.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    return records


def load_questions_db() -> list[dict[str, Any]]:
    """Luôn ưu tiên Hóa_data.xlsx: nếu file Excel mới hơn cache JSON thì tự động nạp lại."""
    if DATASET_PATH.exists():
        excel_mtime = DATASET_PATH.stat().st_mtime
        json_mtime = QUESTIONS_DB_PATH.stat().st_mtime if QUESTIONS_DB_PATH.exists() else 0.0
        if not QUESTIONS_DB_PATH.exists() or excel_mtime > json_mtime:
            return _sync_from_excel()
    if QUESTIONS_DB_PATH.exists():
        return json.loads(QUESTIONS_DB_PATH.read_text(encoding="utf-8"))
    return []


def save_questions_db(records: list[dict[str, Any]]) -> None:
    QUESTIONS_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    QUESTIONS_DB_PATH.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    # Đồng bộ ngược lại file Hóa_data.xlsx (nếu file không bị Excel khóa)
    try:
        rows = []
        for idx, q in enumerate(records, 1):
            rows.append(
                {
                    "STT": idx,
                    "Môn": q.get("subject", "Hóa học"),
                    "Lớp": q.get("grade", 10),
                    "Chủ đề": "Hóa học",
                    "Loại mẫu": "Answerable",
                    "Tên nguồn": q.get("source_book", ""),
                    "Trang hoặc URL nguồn": q.get("source_page", ""),
                    "Thư mục ảnh trên Drive": q.get("image_url", "") or None,
                    "Câu hỏi": q.get("question", ""),
                    "Các phương án": q.get("choices_raw", ""),
                    "Đáp án đúng": q.get("correct_text", "") or q.get("correct_letter", ""),
                    "Giải thích ngắn": q.get("explanation", ""),
                    "Vùng hoặc đối tượng liên quan": q.get("topic", ""),
                    "Cần tri thức bổ sung?": "Không",
                    "Tri thức gợi ý": "Không",
                    "Ghi chú": None,
                }
            )
        pd.DataFrame(rows).to_excel(DATASET_PATH, index=False)
        # Đặt lại mtime của JSON >= Excel để không trigger reload thừa
        os.utime(QUESTIONS_DB_PATH, None)
    except PermissionError:
        print("[CẢNH BÁO] Hóa_data.xlsx đang được mở bởi chương trình khác, chưa ghi ngược được.")
    except Exception as exc:
        print(f"[CẢNH BÁO] Lỗi đồng bộ ngược Excel: {exc}")


def parse_choices(choices_raw: str) -> list[dict[str, str]]:
    """Tách chuỗi phương án thành list [{'letter': 'A', 'text': '...'}, ...]."""
    lines = [ln.strip() for ln in choices_raw.splitlines() if ln.strip()]
    parsed: list[dict[str, str]] = []
    for ln in lines:
        m = re.match(r"^([ABCD])[\.\)\:]\s*(.+)$", ln, flags=re.IGNORECASE)
        if m:
            parsed.append({"letter": m.group(1).upper(), "text": m.group(2).strip()})
    if not parsed and choices_raw.strip():
        parsed.append({"letter": "A", "text": choices_raw.strip()})
    return parsed


def load_exams() -> dict[str, Any]:
    if EXAMS_PATH.exists():
        return json.loads(EXAMS_PATH.read_text(encoding="utf-8"))
    return {}


def save_exams(exams: dict[str, Any]) -> None:
    EXAMS_PATH.parent.mkdir(parents=True, exist_ok=True)
    EXAMS_PATH.write_text(json.dumps(exams, ensure_ascii=False, indent=2), encoding="utf-8")


def get_rag_instance(api_key: str | None = None) -> ChemistryRAG | None:
    try:
        client = get_client(api_key)
        return ChemistryRAG(client)
    except Exception:
        return None


class QuestionIn(BaseModel):
    grade: int
    topic: str = "Hóa học"
    source_book: str
    source_page: str = "Trang 1"
    image_url: str = ""
    question: str
    choices_raw: str
    correct_letter: str
    correct_text: str = ""
    explanation: str


class ExamCreateIn(BaseModel):
    title: str = "Đề ôn tập Hóa học"
    grade: int | None = None
    topic: str | None = None
    difficulty: str | None = None
    num_questions: int = 10


class ExamUpdateIn(BaseModel):
    title: str
    question_ids: list[int]


class GenerateQuestionsIn(BaseModel):
    grade: int = 10
    topic: str = ""
    difficulty: str = "Thông hiểu"
    question_type: str = "Trắc nghiệm lý thuyết"
    num_questions: int = 3


class FeedbackIn(BaseModel):
    question: str
    answer: str
    rating: str  # "up" | "down"
    comment: str = ""


class AskRagIn(BaseModel):
    question: str
    choices: str | None = None
    image_url: str | None = None
    grade: int | None = None
    chuong: str | None = None
    bai: str | None = None
    source_book: str | None = None
    source_page: str | None = None
    history: list[dict[str, str]] | None = None
    api_key: str | None = None


@app.get("/", response_class=HTMLResponse)
def index_page() -> HTMLResponse:
    html_file = STATIC_DIR / "index.html"
    return HTMLResponse(content=html_file.read_text(encoding="utf-8"))


@app.get("/pdfs/{filename}")
def serve_pdf(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    target = RAW_DIR / safe_name
    if not target.exists():
        raise HTTPException(status_code=404, detail=f"Không tìm thấy PDF: {safe_name}")
    return FileResponse(path=str(target), media_type="application/pdf")


@app.get("/api/image")
def proxy_drive_image(url: str = Query(...)) -> Response:
    m = re.search(r"/d/([^/]+)|[?&]id=([^&]+)", url)
    if not m:
        raise HTTPException(status_code=400, detail="Link Google Drive không hợp lệ")
    fid = m.group(1) or m.group(2)
    pre_dl = IMAGES_DIR / f"{fid}.png"
    if pre_dl.exists():
        return Response(content=pre_dl.read_bytes(), media_type="image/png")
    IMAGE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = IMAGE_CACHE_DIR / f"{fid}.png"
    if cache_file.exists():
        return Response(content=cache_file.read_bytes(), media_type="image/png")

    dl_url = f"https://drive.google.com/uc?export=download&id={fid}"
    req = urllib.request.Request(dl_url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            raw = r.read()
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        png_bytes = buf.getvalue()
        cache_file.write_bytes(png_bytes)
        return Response(content=png_bytes, media_type="image/png")
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Không tải được ảnh: {exc}")


@app.get("/api/meta")
def get_meta() -> dict[str, Any]:
    load_dotenv(PROJECT_ROOT / ".env", override=True)
    load_dotenv(BASE_DIR / ".env", override=True)
    questions = load_questions_db()
    grades = sorted({q["grade"] for q in questions})
    topics_by_grade: dict[int, list[str]] = {}
    topic_counts_by_grade: dict[int, list[dict[str, Any]]] = {}
    for g in grades:
        g_qs = [q for q in questions if q["grade"] == g and q["topic"]]
        counts: dict[str, int] = {}
        for q in g_qs:
            counts[q["topic"]] = counts.get(q["topic"], 0) + 1
        topics_by_grade[g] = sorted(counts.keys())
        topic_counts_by_grade[g] = [{"topic": t, "count": counts[t]} for t in sorted(counts.keys())]

    has_index = CHROMA_DIR.exists() or (CHUNKS_PATH.exists() and EMBEDDINGS_PATH.exists())
    chunk_count = 0
    lessons_by_grade: dict[int, list[str]] = {g: [] for g in grades}
    if CHUNKS_PATH.exists():
        lesson_sets: dict[int, set[str]] = {g: set() for g in grades}
        for ln in CHUNKS_PATH.open("r", encoding="utf-8"):
            if not ln.strip():
                continue
            chunk_count += 1
            row = json.loads(ln)
            lg = int(row.get("lop") or row.get("grade") or 0)
            lb = str(row.get("bai") or row.get("title") or "").strip()
            if lg in lesson_sets and lb and row.get("dang_cau_hoi") == "Lý thuyết SGK":
                lesson_sets[lg].add(lb)
        lessons_by_grade = {g: sorted(lesson_sets[g]) for g in grades}

    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    has_api_key = bool(env_key and env_key != "your_gemini_api_key_here")
    pdfs = sorted([p.name for p in RAW_DIR.glob("*.pdf")]) if RAW_DIR.exists() else []

    return {
        "total_questions": len(questions),
        "grades": grades,
        "topics_by_grade": topics_by_grade,
        "topic_counts_by_grade": topic_counts_by_grade,
        "lessons_by_grade": lessons_by_grade,
        "books": list(BOOK_TO_PDF.keys()),
        "pdfs_available": pdfs,
        "has_index": has_index,
        "chunk_count": chunk_count,
        "has_api_key": has_api_key,
    }


@app.get("/api/questions")
def list_questions(
    grade: int | None = None,
    topic: str | None = None,
    difficulty: str | None = None,
    search: str | None = None,
    limit: int = 10,
    offset: int = 0,
    shuffle: bool = False,
) -> dict[str, Any]:
    questions = load_questions_db()
    filtered = questions
    if grade is not None:
        filtered = [q for q in filtered if q["grade"] == grade]
    if topic:
        filtered = [q for q in filtered if q["topic"].lower() == topic.lower()]
    if difficulty:
        filtered = [
            q for q in filtered
            if q.get("difficulty", classify_difficulty(q["question"], q.get("explanation", ""))) == difficulty
        ]
    if search:
        kw = search.lower()
        filtered = [
            q
            for q in filtered
            if kw in q["question"].lower()
            or kw in q["topic"].lower()
            or kw in q["source_book"].lower()
        ]

    total = len(filtered)
    if shuffle:
        pool = list(filtered)
        random.shuffle(pool)
        items = pool[:limit]
    else:
        items = filtered[offset : offset + limit]

    enriched = []
    for q in items:
        item = dict(q)
        item["choices"] = parse_choices(q["choices_raw"])
        item["difficulty"] = q.get("difficulty") or classify_difficulty(q["question"], q.get("explanation", ""))
        pdf_info = resolve_pdf_link(q["source_book"], q["grade"], q["source_page"])
        item["pdf_url"] = pdf_info["pdf_url"]
        item["pdf_page"] = pdf_info["page_num"]
        enriched.append(item)

    return {"total": total, "items": enriched}


@app.post("/api/questions")
def create_question(payload: QuestionIn) -> dict[str, Any]:
    questions = load_questions_db()
    new_id = max((q["id"] for q in questions), default=0) + 1
    pdf_info = resolve_pdf_link(payload.source_book, payload.grade, payload.source_page)
    rec = {
        "id": new_id,
        "subject": "Hóa học" if payload.grade >= 10 else "Khoa học tự nhiên",
        "grade": payload.grade,
        "topic": payload.topic,
        "source_book": payload.source_book,
        "source_page": payload.source_page,
        "pdf_url": pdf_info["pdf_url"],
        "pdf_page": pdf_info["page_num"],
        "image_url": payload.image_url.strip(),
        "question": payload.question.strip(),
        "choices_raw": payload.choices_raw.strip(),
        "correct_letter": payload.correct_letter.strip().upper(),
        "correct_text": payload.correct_text.strip() or payload.correct_letter.strip().upper(),
        "explanation": payload.explanation.strip(),
    }
    questions.insert(0, rec)
    save_questions_db(questions)
    return {"status": "ok", "item": rec}


@app.put("/api/questions/{qid}")
def update_question(qid: int, payload: QuestionIn) -> dict[str, Any]:
    questions = load_questions_db()
    for i, q in enumerate(questions):
        if q["id"] == qid:
            pdf_info = resolve_pdf_link(payload.source_book, payload.grade, payload.source_page)
            questions[i] = {
                **q,
                "grade": payload.grade,
                "topic": payload.topic,
                "source_book": payload.source_book,
                "source_page": payload.source_page,
                "pdf_url": pdf_info["pdf_url"],
                "pdf_page": pdf_info["page_num"],
                "image_url": payload.image_url.strip(),
                "question": payload.question.strip(),
                "choices_raw": payload.choices_raw.strip(),
                "correct_letter": payload.correct_letter.strip().upper(),
                "correct_text": payload.correct_text.strip() or payload.correct_letter.strip().upper(),
                "explanation": payload.explanation.strip(),
            }
            save_questions_db(questions)
            return {"status": "ok", "item": questions[i]}
    raise HTTPException(status_code=404, detail="Không tìm thấy câu hỏi")


@app.delete("/api/questions/{qid}")
def delete_question(qid: int) -> dict[str, Any]:
    questions = load_questions_db()
    new_list = [q for q in questions if q["id"] != qid]
    if len(new_list) == len(questions):
        raise HTTPException(status_code=404, detail="Không tìm thấy câu hỏi")
    save_questions_db(new_list)
    return {"status": "ok", "deleted_id": qid}


@app.post("/api/exams")
def create_exam(payload: ExamCreateIn) -> dict[str, Any]:
    questions = load_questions_db()
    pool = questions
    if payload.grade is not None:
        pool = [q for q in pool if q["grade"] == payload.grade]
    if payload.topic:
        pool = [q for q in pool if q["topic"].lower() == payload.topic.lower()]
    if payload.difficulty:
        pool = [
            q for q in pool
            if (q.get("difficulty") or classify_difficulty(q["question"], q.get("explanation", ""))) == payload.difficulty
        ]
    if not pool:
        raise HTTPException(status_code=400, detail="Không có câu hỏi phù hợp bộ lọc để tạo đề")

    chosen = random.sample(pool, min(payload.num_questions, len(pool)))
    code_prefix = f"HOA{payload.grade}" if payload.grade else "KHTN"
    suffix = "".join(random.choices(string.digits, k=4))
    exam_code = f"{code_prefix}-{suffix}"

    exams = load_exams()
    exams[exam_code] = {
        "code": exam_code,
        "title": payload.title,
        "grade": payload.grade,
        "topic": payload.topic,
        "question_ids": [q["id"] for q in chosen],
    }
    save_exams(exams)

    enriched = []
    for q in chosen:
        item = dict(q)
        item["choices"] = parse_choices(q["choices_raw"])
        pdf_info = resolve_pdf_link(q["source_book"], q["grade"], q["source_page"])
        item["pdf_url"] = pdf_info["pdf_url"]
        enriched.append(item)

    return {"exam": exams[exam_code], "questions": enriched}


@app.get("/api/exams")
def list_exams() -> dict[str, Any]:
    exams = load_exams()
    return {"items": list(exams.values())[::-1]}


@app.get("/api/exams/{code}")
def get_exam(code: str) -> dict[str, Any]:
    exams = load_exams()
    exam = exams.get(code.strip().upper())
    if not exam:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy mã đề: {code}")
    q_map = {q["id"]: q for q in load_questions_db()}
    items = []
    for qid in exam["question_ids"]:
        if qid in q_map:
            item = dict(q_map[qid])
            item["choices"] = parse_choices(item["choices_raw"])
            pdf_info = resolve_pdf_link(item["source_book"], item["grade"], item["source_page"])
            item["pdf_url"] = pdf_info["pdf_url"]
            items.append(item)
    return {"exam": exam, "questions": items}


@app.put("/api/exams/{code}")
def update_exam(code: str, payload: ExamUpdateIn) -> dict[str, Any]:
    exams = load_exams()
    key = code.strip().upper()
    if key not in exams:
        raise HTTPException(status_code=404, detail="Không tìm thấy mã đề")
    exams[key]["title"] = payload.title.strip() or exams[key]["title"]
    exams[key]["question_ids"] = payload.question_ids
    save_exams(exams)
    return {"status": "ok", "exam": exams[key]}


@app.get("/api/exams/{code}/export/{fmt}")
def export_exam(code: str, fmt: str) -> Response:
    data = get_exam(code)
    exam = data["exam"]
    questions = data["questions"]

    import html as html_lib

    body_q = []
    body_a = []
    for i, q in enumerate(questions, 1):
        body_q.append(
            f"<p><b>Câu {i} (Lớp {q['grade']}):</b> {html_lib.escape(q['question'])}</p>"
            f"<p style='margin-left:14px;white-space:pre-line'>{html_lib.escape(q['choices_raw'])}</p>"
        )
        body_a.append(
            f"<tr><td>Câu {i}</td><td><b>{q['correct_letter']}</b></td>"
            f"<td>{html_lib.escape(q['source_book'])} ({html_lib.escape(q['source_page'])})</td>"
            f"<td>{html_lib.escape(q.get('explanation', ''))}</td></tr>"
        )

    html_doc = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        "<style>body{font-family:Arial,sans-serif;font-size:11pt;line-height:1.45}"
        "table{border-collapse:collapse;width:100%;margin-top:10px}"
        "th,td{border:1px solid #cbd5e1;padding:6px;text-align:left;font-size:10pt}"
        "th{background:#f1f5f9}</style></head><body>"
        f"<h2>{html_lib.escape(exam['title'])} — Mã đề: {exam['code']}</h2>"
        f"<p>Tổng số câu: {len(questions)}</p><hr/>"
        f"{''.join(body_q)}"
        "<hr/><h3>BẢNG ĐÁP ÁN &amp; NGUỒN TRÍCH DẪN</h3>"
        "<table><tr><th>Câu</th><th>Đáp án</th><th>Nguồn SGK</th><th>Giải thích</th></tr>"
        f"{''.join(body_a)}</table></body></html>"
    )

    if fmt.lower() == "word":
        return Response(
            content=html_doc.encode("utf-8"),
            media_type="application/msword",
            headers={"Content-Disposition": f'attachment; filename="{exam["code"]}.doc"'},
        )
    if fmt.lower() == "pdf":
        import pymupdf

        story = pymupdf.Story(html=html_doc, archive=pymupdf.Archive("C:/Windows/Fonts"))
        buf = io.BytesIO()
        writer = pymupdf.DocumentWriter(buf)
        mediabox = pymupdf.paper_rect("a4")
        where = mediabox + (36, 36, -36, -36)
        more = True
        while more:
            dev = writer.begin_page(mediabox)
            more, _ = story.place(where)
            story.draw(dev, None)
            writer.end_page()
        writer.close()
        return Response(
            content=buf.getvalue(),
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{exam["code"]}.pdf"'},
        )
    raise HTTPException(status_code=400, detail="Định dạng hỗ trợ: word hoặc pdf")


@app.post("/api/rag/ask")
def ask_rag_endpoint(payload: AskRagIn) -> dict[str, Any]:
    rag = get_rag_instance(payload.api_key)
    if rag is None:
        return {
            "mode": "offline_fallback",
            "answer": (
                "⚠️ Chưa cấu hình `GEMINI_API_KEY` hoặc chưa chạy `--build-index`.\n"
                "Hãy dán API Key vào ô cấu hình ở góc trên (hoặc file `.env`) và tạo Vector Index "
                "để kích hoạt đầy đủ Gemini Multimodal RAG."
            ),
            "contexts": [],
            "pipeline_steps": [
                "1. Tạo truy vấn: Đã nhận câu hỏi",
                "2. Tìm nội dung liên quan: Cần Vector Index (chạy --build-index)",
                "3. Xếp hạng bằng chứng: Chờ index",
                "4. Ghép ảnh + câu hỏi + nội dung: Chờ Gemini API Key",
                "5. LLM sinh câu trả lời: Chờ Gemini API Key",
            ],
        }

    res = rag.answer(
        question=payload.question,
        choices=payload.choices,
        image_source=payload.image_url,
        grade=payload.grade,
        chuong=payload.chuong,
        bai=payload.bai,
        source_book=payload.source_book,
        source_page=payload.source_page,
        history=payload.history,
        top_k=4,
    )
    contexts_with_links = []
    for c in res["contexts"]:
        pdf_info = resolve_pdf_link(c["book"], c["grade"], c.get("trang") or "Trang 1")
        contexts_with_links.append({**c, "pdf_url": pdf_info["pdf_url"]})

    return {
        "mode": "gemini_multimodal_rag",
        "answer": res["answer"],
        "has_image": res["has_image"],
        "out_of_scope": res.get("out_of_scope", False),
        "follow_ups": res.get("follow_ups", []),
        "contexts": contexts_with_links,
        "pipeline_steps": [
            f"1. Tạo truy vấn: '{payload.question[:70]}...'",
            f"2. Tìm nội dung liên quan: Truy xuất top-{len(contexts_with_links)} đoạn SGK từ Vector Store",
            "3. Xếp hạng bằng chứng: Hybrid Score (Cosine Similarity + Keyword Overlap + Lớp)",
            f"4. Ghép ảnh + câu hỏi + đoạn nội dung: {'Có ảnh đính kèm' if res['has_image'] else 'Thuần văn bản'}",
            "5. LLM sinh câu trả lời có dẫn nguồn: Gemini 2.5 Flash",
        ],
    }


@app.post("/api/rag/generate-questions")
def generate_questions_endpoint(payload: GenerateQuestionsIn) -> dict[str, Any]:
    rag = get_rag_instance()
    if rag is None:
        raise HTTPException(status_code=400, detail="Chưa cấu hình GEMINI_API_KEY hoặc Vector Index.")
    items = rag.generate_questions(
        grade=payload.grade,
        topic=payload.topic,
        difficulty=payload.difficulty,
        num_questions=payload.num_questions,
        question_type=payload.question_type,
    )
    for q in items:
        pdf_info = resolve_pdf_link(q["source_book"], q["grade"], q["source_page"])
        q["pdf_url"] = pdf_info["pdf_url"]
    return {"items": items}


@app.post("/api/rag/feedback")
def save_feedback_endpoint(payload: FeedbackIn) -> dict[str, Any]:
    fb_path = BASE_DIR / "data" / "feedback.jsonl"
    fb_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
        "rating": payload.rating,
        "comment": payload.comment,
        "question": payload.question[:300],
        "answer": payload.answer[:500],
    }
    with fb_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return {"status": "ok"}


@app.post("/api/index/rebuild")
def rebuild_index_endpoint(api_key: str | None = None) -> dict[str, Any]:
    try:
        client = get_client(api_key)
        build_index(client)
        return {"status": "ok", "message": "Đã cập nhật Vector Index thành công!"}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
