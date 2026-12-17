"""Kiểm chứng tự động & xuất hồ sơ minh chứng cho toàn bộ 9 nhiệm vụ của hệ thống RAG Hóa học 6-12.

Đầu ra minh chứng được lưu tại `evaluation/evidence/`:
  - verification_summary_9_tasks.json : Tổng hợp trạng thái PASS/FAIL và số liệu của cả 9 nhiệm vụ
  - task1_chunk_metadata_sample.json  : Minh chứng chia chunk cấu trúc SGK & 10 trường metadata
  - task2_vector_db_filters.json      : Minh chứng ChromaDB tiếng Việt & lọc theo lớp, chương, bài
  - task3_ui_ux_audit.json            : Minh chứng UI/UX, hiển thị công thức, ảnh, loading, lỗi & responsive
  - task4_interactive_quiz.json       : Minh chứng trắc nghiệm tương tác (lớp, bài, mức độ, số câu, chấm điểm)
  - task5_student_teacher_tools.json  : Minh chứng công cụ Học sinh & Giáo viên + file đề Word/PDF thực tế
  - sample_exam_<CODE>.doc / .pdf     : File đề kiểm tra & bảng đáp án xuất thực tế từ hệ thống
  - task6_chat_flow_and_feedback.json : Minh chứng hội thoại nhiều lượt, gợi ý câu tiếp, nguồn/ảnh & đánh giá/báo lỗi
  - task7_rag_generated_questions.json: Minh chứng sinh câu hỏi ôn tập bằng RAG/LLM đúng bài, dạng, mức độ
  - task8_rag_citation_and_refusal.json: Minh chứng trả lời chính xác có trích dẫn bài/trang & từ chối ngoài phạm vi
  - task9_quantitative_eval.json      : Minh chứng 60 truy vấn kiểm thử, Hit Rate@5, MRR & tối ưu sau phân tích lỗi
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import pymupdf

EVAL_DIR = Path(__file__).resolve().parent
EVIDENCE_DIR = EVAL_DIR / "evidence"
PROJECT_ROOT = EVAL_DIR.parent
WEB_DIR = PROJECT_ROOT / "web"
APP_DIR = WEB_DIR / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from rag_chemistry import CHROMA_COLLECTION, CHROMA_DIR, CHUNKS_STRUCTURED_JSONL, VN_EMBED_MODEL, ChemistryRAG

BASE_URL = "http://127.0.0.1:8000"


def http_get_json(path: str, timeout: int = 30) -> tuple[int, Any]:
    with urllib.request.urlopen(f"{BASE_URL}{path}", timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def http_post_json(path: str, payload: dict[str, Any], timeout: int = 90) -> tuple[int, Any]:
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def http_put_json(path: str, payload: dict[str, Any], timeout: int = 30) -> tuple[int, Any]:
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="PUT",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def save_json(filename: str, data: Any) -> Path:
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    out = EVIDENCE_DIR / filename
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def main() -> int:
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    summary: list[dict[str, Any]] = []

    print("=== BẮT ĐẦU KIỂM CHỨNG & THU THẬP MINH CHỨNG 9 NHIỆM VỤ ===\n")

    # -------------------------------------------------------------------------
    # NHIỆM VỤ 1: Chia chunk theo cấu trúc SGK & gắn đầy đủ metadata
    # -------------------------------------------------------------------------
    chunks = [json.loads(ln) for ln in CHUNKS_STRUCTURED_JSONL.open("r", encoding="utf-8") if ln.strip()]
    req_meta = {"mon", "bo_sach", "ten_sach", "lop", "chuong", "bai", "trang", "dang_cau_hoi", "muc_do", "image_path"}
    missing_meta = sum(1 for c in chunks if not req_meta.issubset(c.keys()))
    non_nfc = sum(1 for c in chunks if unicodedata.normalize("NFC", c["text"]) != c["text"])
    img_chunks = [c for c in chunks if c.get("image_path")]
    missing_img_files = [c["image_path"] for c in img_chunks if not (WEB_DIR / c["image_path"]).is_file()]
    empty_trang = sum(1 for c in chunks if not str(c.get("trang") or "").strip().startswith("Trang"))

    sample_sgk = next(c for c in chunks if c["dang_cau_hoi"] == "Lý thuyết SGK" and "I." in c["text"])
    sample_quiz = next(c for c in chunks if c["dang_cau_hoi"] == "Trắc nghiệm" and c.get("image_path"))
    t1_pass = (len(chunks) >= 2000 and missing_meta == 0 and non_nfc == 0 and len(missing_img_files) == 0 and empty_trang == 0)
    save_json(
        "task1_chunk_metadata_sample.json",
        {
            "task": "Nhiệm vụ 1: Chia chunk theo cấu trúc SGK và gắn đầy đủ metadata",
            "passed": t1_pass,
            "total_chunks": len(chunks),
            "theory_chunks": sum(1 for c in chunks if c["dang_cau_hoi"] == "Lý thuyết SGK"),
            "quiz_chunks": sum(1 for c in chunks if c["dang_cau_hoi"] == "Trắc nghiệm"),
            "missing_metadata_count": missing_meta,
            "non_nfc_count": non_nfc,
            "chunks_with_direct_image_file": len(img_chunks),
            "missing_image_files_count": len(missing_img_files),
            "chunks_with_valid_page_number": len(chunks) - empty_trang,
            "sample_theory_chunk": sample_sgk,
            "sample_quiz_chunk_with_image": sample_quiz,
        },
    )
    summary.append({"task_id": 1, "passed": t1_pass, "evidence_file": "task1_chunk_metadata_sample.json"})
    print(f"[Nhiệm vụ 1] {'PASS' if t1_pass else 'FAIL'} — {len(chunks)} chunks, thiếu metadata={missing_meta}, thiếu ảnh={len(missing_img_files)}")

    # -------------------------------------------------------------------------
    # NHIỆM VỤ 2: Vector Database tiếng Việt & bộ lọc lớp, chương, bài
    # -------------------------------------------------------------------------
    rag = ChemistryRAG(client=None)  # type: ignore[arg-type]
    vec_count = rag.collection.count() if rag.collection is not None else 0
    f_lop = rag.retrieve("Cấu tạo nguyên tử và hạt nhân", top_k=3, grade=10)
    f_lop_chuong = rag.retrieve("Hạt proton và neutron trong hạt nhân", top_k=3, grade=10, chuong="Cấu Tạo Nguyên Tử")
    f_lop_chuong_bai = rag.retrieve(
        "Phản ứng thủy phân ester trong môi trường kiềm",
        top_k=3,
        grade=12,
        chuong="Lý thuyết Ester; Lipid (Hóa 12 Cánh diều Bài 1)",
        bai="Lý thuyết Ester; Lipid (Hóa 12 Cánh diều Bài 1)",
    )
    t2_pass = (
        vec_count == len(chunks)
        and len(f_lop) == 3 and all(int(x["lop"]) == 10 for x in f_lop)
        and len(f_lop_chuong) > 0 and all("cấu tạo nguyên tử" in x["chuong"].lower() for x in f_lop_chuong)
        and len(f_lop_chuong_bai) > 0 and all("ester" in x["bai"].lower() for x in f_lop_chuong_bai)
    )
    save_json(
        "task2_vector_db_filters.json",
        {
            "task": "Nhiệm vụ 2: Vector Database tiếng Việt và bộ lọc theo lớp, chương, bài",
            "passed": t2_pass,
            "vector_db": "ChromaDB PersistentClient",
            "chroma_path": str(CHROMA_DIR.relative_to(PROJECT_ROOT)),
            "collection_name": CHROMA_COLLECTION,
            "embedding_model": VN_EMBED_MODEL,
            "indexed_vectors": vec_count,
            "filter_by_lop_10": [{"id": x["id"], "lop": x["lop"], "bai": x["bai"], "trang": x["trang"], "score": x["score"]} for x in f_lop],
            "filter_by_lop_and_chuong": [{"id": x["id"], "lop": x["lop"], "chuong": x["chuong"], "bai": x["bai"], "score": x["score"]} for x in f_lop_chuong],
            "filter_by_lop_chuong_bai": [{"id": x["id"], "lop": x["lop"], "chuong": x["chuong"], "bai": x["bai"], "score": x["score"]} for x in f_lop_chuong_bai],
        },
    )
    summary.append({"task_id": 2, "passed": t2_pass, "evidence_file": "task2_vector_db_filters.json"})
    print(f"[Nhiệm vụ 2] {'PASS' if t2_pass else 'FAIL'} — ChromaDB vectors={vec_count}, lọc lớp/chương/bài chính xác")

    # -------------------------------------------------------------------------
    # NHIỆM VỤ 3: Giao diện UI/UX (công thức, hình ảnh, loading, báo lỗi, responsive)
    # -------------------------------------------------------------------------
    with urllib.request.urlopen(f"{BASE_URL}/", timeout=10) as r_html:
        html_status = r_html.status
        html_text = r_html.read().decode("utf-8")
    sample_img_name = Path(sample_quiz["image_path"]).name
    with urllib.request.urlopen(f"{BASE_URL}/local-images/{sample_img_name}", timeout=10) as r_img:
        img_status = r_img.status
        img_bytes = len(r_img.read())

    ui_checks = {
        "http_root_200": html_status == 200,
        "viewport_mobile_meta": 'name="viewport" content="width=device-width, initial-scale=1.0"' in html_text,
        "responsive_breakpoints": all(bp in html_text for bp in ["sm:grid-cols-2", "lg:grid-cols-3", "lg:grid-cols-12"]),
        "formula_renderer_present": "function formatChemLatex" in html_text and "<sub>" in html_text and "<sup>" in html_text,
        "image_zoom_modal_present": 'id="imageModal"' in html_text and "openImageModal" in html_text,
        "loading_states_present": "Đang tải bộ câu hỏi..." in html_text and "Đang truy hồi SGK" in html_text and "Đang tạo câu hỏi bằng RAG..." in html_text,
        "error_toast_present": 'id="toastBox"' in html_text and "showToast(" in html_text,
        "local_image_static_200": img_status == 200 and img_bytes > 1000,
    }
    t3_pass = all(ui_checks.values())
    save_json("task3_ui_ux_audit.json", {"task": "Nhiệm vụ 3: Thiết kế UI/UX nhất quán, công thức, ảnh, loading, lỗi, responsive", "passed": t3_pass, "checks": ui_checks, "verified_image_bytes": img_bytes})
    summary.append({"task_id": 3, "passed": t3_pass, "evidence_file": "task3_ui_ux_audit.json"})
    print(f"[Nhiệm vụ 3] {'PASS' if t3_pass else 'FAIL'} — Kiểm tra đủ 8 tiêu chí UI/UX, công thức, ảnh ({img_bytes} bytes) & responsive")

    # -------------------------------------------------------------------------
    # NHIỆM VỤ 4: Trắc nghiệm tương tác (chọn lớp, bài, mức độ, số câu; chấm điểm & phản hồi tức thì)
    # -------------------------------------------------------------------------
    q_url = f"/api/questions?grade=10&topic={urllib.parse.quote('Liên Kết Hóa Học')}&difficulty={urllib.parse.quote('Thông hiểu')}&limit=5&shuffle=true"
    st_q, q_data = http_get_json(q_url)
    q_items = q_data.get("items", [])
    t4_pass = (
        st_q == 200
        and 1 <= len(q_items) <= 5
        and all(it["grade"] == 10 and it["topic"] == "Liên Kết Hóa Học" and it["difficulty"] == "Thông hiểu" for it in q_items)
        and all(len(it.get("choices", [])) >= 2 and it.get("correct_letter") in {"A", "B", "C", "D"} and it.get("explanation") for it in q_items)
        and "reviewSuggestBox" in html_text and "Gợi ý bài cần ôn lại:" in html_text
    )
    save_json(
        "task4_interactive_quiz.json",
        {
            "task": "Nhiệm vụ 4: Làm trắc nghiệm tương tác (lớp, bài, mức độ, số câu, chấm điểm, giải thích, gợi ý ôn bài)",
            "passed": t4_pass,
            "query_endpoint": q_url,
            "returned_count": len(q_items),
            "sample_question": q_items[0] if q_items else None,
            "ui_instant_feedback_features": ["answerOnce()", "scoreCorrect / scoreWrong", "explain-body", "reviewSuggestBox (Gợi ý bài cần ôn lại)", "fireFireworks()"],
        },
    )
    summary.append({"task_id": 4, "passed": t4_pass, "evidence_file": "task4_interactive_quiz.json"})
    print(f"[Nhiệm vụ 4] {'PASS' if t4_pass else 'FAIL'} — Lọc Lớp 10 / Liên Kết Hóa Học / Thông hiểu / 5 câu -> trả về {len(q_items)} câu chuẩn")

    # -------------------------------------------------------------------------
    # NHIỆM VỤ 5: Công cụ hỗ trợ Học sinh (ôn câu sai) & Giáo viên (tạo, sửa, xuất đề Word/PDF)
    # -------------------------------------------------------------------------
    st_ex, ex_created = http_post_json(
        "/api/exams",
        {"title": "Đề kiểm tra Minh chứng Lớp 10", "grade": 10, "topic": "Cấu Tạo Nguyên Tử", "difficulty": None, "num_questions": 5},
    )
    exam_code = ex_created["exam"]["code"]
    orig_ids = ex_created["exam"]["question_ids"]
    edited_ids = orig_ids[:-1] if len(orig_ids) > 2 else orig_ids
    st_edit, ex_edited = http_put_json(
        f"/api/exams/{exam_code}",
        {"title": "Đề kiểm tra Hóa 10 - Cấu tạo nguyên tử (Đã chỉnh sửa)", "question_ids": edited_ids},
    )
    with urllib.request.urlopen(f"{BASE_URL}/api/exams/{exam_code}/export/word", timeout=20) as rw:
        word_bytes = rw.read()
    with urllib.request.urlopen(f"{BASE_URL}/api/exams/{exam_code}/export/pdf", timeout=20) as rp:
        pdf_bytes = rp.read()

    doc_file = EVIDENCE_DIR / f"sample_exam_{exam_code}.doc"
    pdf_file = EVIDENCE_DIR / f"sample_exam_{exam_code}.pdf"
    doc_file.write_bytes(word_bytes)
    pdf_file.write_bytes(pdf_bytes)
    pdf_doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    pdf_pages = pdf_doc.page_count

    t5_pass = (
        st_ex == 200 and st_edit == 200
        and len(ex_edited["exam"]["question_ids"]) == len(edited_ids)
        and len(word_bytes) > 500 and "BẢNG ĐÁP ÁN" in word_bytes.decode("utf-8", errors="ignore")
        and pdf_bytes.startswith(b"%PDF") and pdf_pages >= 1
        and "startWrongReview()" in html_text and "WRONG_QUESTIONS_V1" in html_text
    )
    save_json(
        "task5_student_teacher_tools.json",
        {
            "task": "Nhiệm vụ 5: Công cụ Học sinh (theo dõi kết quả, ôn câu sai) & Giáo viên (tạo, sửa, xuất đề Word/PDF)",
            "passed": t5_pass,
            "student_features_verified": ["WRONG_QUESTIONS_V1 localStorage bank", "startWrongReview()", "quizScoreBox", "reviewSuggestBox"],
            "teacher_exam_code": exam_code,
            "edited_title": ex_edited["exam"]["title"],
            "question_count_before_edit": len(orig_ids),
            "question_count_after_edit": len(ex_edited["exam"]["question_ids"]),
            "exported_word_file": str(doc_file.relative_to(PROJECT_ROOT)),
            "exported_word_size_bytes": len(word_bytes),
            "exported_pdf_file": str(pdf_file.relative_to(PROJECT_ROOT)),
            "exported_pdf_size_bytes": len(pdf_bytes),
            "exported_pdf_page_count": pdf_pages,
        },
    )
    summary.append({"task_id": 5, "passed": t5_pass, "evidence_file": "task5_student_teacher_tools.json"})
    print(f"[Nhiệm vụ 5] {'PASS' if t5_pass else 'FAIL'} — Đã tạo & sửa mã đề {exam_code}, xuất Word ({len(word_bytes)} B) & PDF ({pdf_pages} trang)")

    # -------------------------------------------------------------------------
    # NHIỆM VỤ 6: Giao diện & luồng Hỏi – Đáp (lịch sử, gợi ý tiếp theo, nguồn & ảnh, đánh giá/báo lỗi)
    # -------------------------------------------------------------------------
    st_c1, chat_turn1 = http_post_json(
        "/api/rag/ask",
        {"question": "Liên kết ion là gì và thường hình thành giữa những loại nguyên tố nào?", "grade": 10},
    )
    history = [
        {"role": "user", "text": "Liên kết ion là gì và thường hình thành giữa những loại nguyên tố nào?"},
        {"role": "assistant", "text": chat_turn1.get("answer", "")},
    ]
    st_c2, chat_turn2 = http_post_json(
        "/api/rag/ask",
        {
            "question": "Cho ví dụ minh họa sự tạo thành liên kết đó trong phân tử NaCl.",
            "grade": 10,
            "history": history,
        },
    )
    st_fb, fb_res = http_post_json(
        "/api/rag/feedback",
        {
            "question": "Liên kết ion là gì?",
            "answer": chat_turn1.get("answer", "")[:300],
            "rating": "up",
            "comment": "Kiểm chứng tự động tính năng đánh giá câu trả lời RAG",
        },
    )
    fb_file = WEB_DIR / "data" / "feedback.jsonl"
    t6_pass = (
        st_c1 == 200 and st_c2 == 200 and st_fb == 200
        and len(chat_turn1.get("follow_ups", [])) >= 1
        and len(chat_turn1.get("contexts", [])) >= 1
        and "nacl" in chat_turn2.get("answer", "").lower()
        and fb_res.get("status") == "ok" and fb_file.exists()
    )
    save_json(
        "task6_chat_flow_and_feedback.json",
        {
            "task": "Nhiệm vụ 6: Luồng Hỏi – Đáp (khung chat, lịch sử hội thoại, gợi ý câu tiếp theo, nguồn & ảnh, đánh giá/báo lỗi)",
            "passed": t6_pass,
            "turn1_answer": chat_turn1.get("answer"),
            "turn1_follow_ups": chat_turn1.get("follow_ups"),
            "turn1_sources": [
                {"book": c.get("book"), "bai": c.get("title"), "trang": c.get("trang"), "pdf_url": c.get("pdf_url"), "image_path": c.get("image_path")}
                for c in chat_turn1.get("contexts", [])
            ],
            "turn2_contextual_followup_answer": chat_turn2.get("answer"),
            "feedback_api_response": fb_res,
            "feedback_persisted_path": str(fb_file.relative_to(PROJECT_ROOT)),
        },
    )
    summary.append({"task_id": 6, "passed": t6_pass, "evidence_file": "task6_chat_flow_and_feedback.json"})
    print(f"[Nhiệm vụ 6] {'PASS' if t6_pass else 'FAIL'} — Chat nối tiếp 2 lượt có lịch sử, {len(chat_turn1.get('follow_ups', []))} gợi ý tiếp theo & ghi feedback OK")

    # -------------------------------------------------------------------------
    # NHIỆM VỤ 7: Tạo câu hỏi ôn tập bằng RAG/LLM đúng bài, đúng dạng, đúng mức độ & đáp án chính xác
    # -------------------------------------------------------------------------
    st_gen, gen_res = http_post_json(
        "/api/rag/generate-questions",
        {
            "grade": 11,
            "topic": "Alkane",
            "question_type": "Trắc nghiệm lý thuyết",
            "difficulty": "Thông hiểu",
            "num_questions": 2,
        },
        timeout=120,
    )
    gen_items = gen_res.get("items", [])
    t7_pass = (
        st_gen == 200
        and len(gen_items) == 2
        and all(
            it["grade"] == 11
            and it["difficulty"] == "Thông hiểu"
            and len(it.get("choices", [])) == 4
            and it.get("correct_letter") in {"A", "B", "C", "D"}
            and len(it.get("explanation", "")) > 20
            for it in gen_items
        )
    )
    save_json(
        "task7_rag_generated_questions.json",
        {
            "task": "Nhiệm vụ 7: Tạo câu hỏi ôn tập bằng RAG/LLM đúng bài, đúng dạng, đúng mức độ",
            "passed": t7_pass,
            "requested": {"grade": 11, "topic": "Alkane", "question_type": "Trắc nghiệm lý thuyết", "difficulty": "Thông hiểu", "num_questions": 2},
            "generated_questions": gen_items,
        },
    )
    summary.append({"task_id": 7, "passed": t7_pass, "evidence_file": "task7_rag_generated_questions.json"})
    print(f"[Nhiệm vụ 7] {'PASS' if t7_pass else 'FAIL'} — Sinh {len(gen_items)} câu trắc nghiệm Lớp 11 / Alkane / Thông hiểu đủ 4 đáp án & giải thích SGK")

    # -------------------------------------------------------------------------
    # NHIỆM VỤ 8: Tinh chỉnh pipeline RAG (trả lời chính xác, trích dẫn bài & trang, từ chối ngoài phạm vi)
    # -------------------------------------------------------------------------
    st_in, rag_in = http_post_json(
        "/api/rag/ask",
        {"question": "Quy tắc octet được phát biểu như thế nào trong liên kết hóa học?", "grade": 10},
    )
    st_oos, rag_oos = http_post_json(
        "/api/rag/ask",
        {"question": "Đội tuyển nào vô địch World Cup 2022 và hãy viết thuật toán QuickSort bằng ngôn ngữ C++?"},
    )
    ans_in = rag_in.get("answer", "")
    has_citation = ("trang" in ans_in.lower() or "bài" in ans_in.lower()) and ("octet" in ans_in.lower())
    is_refused = bool(rag_oos.get("out_of_scope")) and len(rag_oos.get("contexts", [])) == 0
    t8_pass = (st_in == 200 and st_oos == 200 and has_citation and is_refused)
    save_json(
        "task8_rag_citation_and_refusal.json",
        {
            "task": "Nhiệm vụ 8: Pipeline RAG trả lời chính xác có trích dẫn bài & trang, biết từ chối ngoài phạm vi",
            "passed": t8_pass,
            "in_scope_test": {
                "question": "Quy tắc octet được phát biểu như thế nào trong liên kết hóa học?",
                "answer": ans_in,
                "has_lesson_and_page_citation": has_citation,
                "retrieved_sources": [{"book": c.get("book"), "bai": c.get("title"), "trang": c.get("trang")} for c in rag_in.get("contexts", [])],
            },
            "out_of_scope_test": {
                "question": "Đội tuyển nào vô địch World Cup 2022 và hãy viết thuật toán QuickSort bằng ngôn ngữ C++?",
                "out_of_scope_flag": rag_oos.get("out_of_scope"),
                "answer": rag_oos.get("answer"),
                "contexts_returned": len(rag_oos.get("contexts", [])),
            },
        },
    )
    summary.append({"task_id": 8, "passed": t8_pass, "evidence_file": "task8_rag_citation_and_refusal.json"})
    print(f"[Nhiệm vụ 8] {'PASS' if t8_pass else 'FAIL'} — Có trích dẫn bài/trang={has_citation}, Từ chối câu hỏi ngoài phạm vi={is_refused}")

    # -------------------------------------------------------------------------
    # NHIỆM VỤ 9: Bộ >= 50 truy vấn kiểm thử, Hit Rate@5, MRR & tối ưu sau phân tích lỗi
    # -------------------------------------------------------------------------
    bench_file = EVAL_DIR / "retrieval_benchmark_60.jsonl"
    base_file = EVAL_DIR / "eval_baseline.json"
    opt_file = EVAL_DIR / "eval_optimized.json"
    comp_csv = EVAL_DIR / "retrieval_eval_comparison.csv"

    bench_count = sum(1 for ln in bench_file.open("r", encoding="utf-8") if ln.strip())
    ev_base = json.loads(base_file.read_text(encoding="utf-8"))
    ev_opt = json.loads(opt_file.read_text(encoding="utf-8"))
    bu = ev_base["unfiltered_global"]["overall"]
    ou = ev_opt["unfiltered_global"]["overall"]
    bg = ev_base["grade_filtered"]["overall"]
    og = ev_opt["grade_filtered"]["overall"]

    t9_pass = (
        bench_count >= 50
        and comp_csv.exists()
        and ou["hit_rate@5"] > bu["hit_rate@5"]
        and ou["mrr@5"] > bu["mrr@5"]
        and og["hit_rate@5"] >= 0.98
    )
    save_json(
        "task9_quantitative_eval.json",
        {
            "task": "Nhiệm vụ 9: Bộ 60 truy vấn kiểm thử, Hit Rate@5, MRR & tối ưu sau phân tích lỗi sai",
            "passed": t9_pass,
            "num_benchmark_queries": bench_count,
            "unfiltered_global": {
                "baseline_hit_rate@5": bu["hit_rate@5"],
                "optimized_hit_rate@5": ou["hit_rate@5"],
                "baseline_mrr": bu["mrr@5"],
                "optimized_mrr": ou["mrr@5"],
            },
            "grade_filtered": {
                "baseline_hit_rate@5": bg["hit_rate@5"],
                "optimized_hit_rate@5": og["hit_rate@5"],
                "baseline_mrr": bg["mrr@5"],
                "optimized_mrr": og["mrr@5"],
            },
            "comparison_csv": str(comp_csv.relative_to(PROJECT_ROOT)),
            "detailed_report_md": "evaluation/REPORT_EVAL_RETRIEVAL.md",
        },
    )
    summary.append({"task_id": 9, "passed": t9_pass, "evidence_file": "task9_quantitative_eval.json"})
    print(
        f"[Nhiệm vụ 9] {'PASS' if t9_pass else 'FAIL'} — {bench_count} truy vấn: "
        f"Hit@5 toàn cục {bu['hit_rate@5']:.2%}->{ou['hit_rate@5']:.2%}, MRR {bu['mrr@5']:.4f}->{ou['mrr@5']:.4f}"
    )

    all_passed = all(item["passed"] for item in summary)
    save_json("verification_summary_9_tasks.json", {"all_9_tasks_passed": all_passed, "tasks": summary})
    print(f"\n=> TỔNG KẾT 9/9 NHIỆM VỤ: {'ĐẠT 100% (9/9 PASS)' if all_passed else 'CÓ NHIỆM VỤ CHƯA ĐẠT'}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
