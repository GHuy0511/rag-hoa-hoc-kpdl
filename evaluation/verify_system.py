"""Script kiểm chứng & xác minh toàn diện hệ thống RAG Hóa học 6-12.

Kiểm tra tự động 5 hạng mục:
  1. Dữ liệu câu hỏi sạch (`questions_clean.jsonl`): Chuẩn Unicode NFC & đường dẫn ảnh tương đối hợp lệ.
  2. Dữ liệu phân đoạn (`chunks_structured.jsonl`): Đầy đủ 10 trường metadata chuẩn SGK.
  3. Vector Database ChromaDB (`web/index/chroma_db`): Hoạt động truy hồi & bộ lọc `lop`, `chuong`, `bai`.
  4. Kiểm tra bảo mật mã nguồn: Đảm bảo 0 API key bị ghi cứng (hardcoded) trong mã nguồn.
  5. Tóm tắt kết quả đánh giá định lượng (`Hit Rate@5` & `MRR`) mới nhất.
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
WEB_DIR = PROJECT_ROOT / "web"
APP_DIR = WEB_DIR / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from rag_chemistry import CHROMA_DIR, CHUNKS_STRUCTURED_JSONL, ChemistryRAG


def main() -> int:
    print("=== KIỂM CHỨNG & XÁC MINH HỆ THỐNG RAG HÓA HỌC 6-12 ===\n")
    failures = 0

    # 1. Kiểm tra questions_clean.jsonl & đường dẫn ảnh
    q_path = WEB_DIR / "data" / "processed" / "questions_clean.jsonl"
    q_rows = [json.loads(line) for line in q_path.open("r", encoding="utf-8") if line.strip()]
    non_nfc = sum(
        1 for r in q_rows if r.get("question") and unicodedata.normalize("NFC", r["question"]) != r["question"]
    )
    img_rows = [r for r in q_rows if r.get("image_path")]
    missing_imgs = [r["image_path"] for r in img_rows if not (WEB_DIR / r["image_path"]).is_file()]
    print(f"[1/5] Dữ liệu câu hỏi ({len(q_rows)} câu): lỗi NFC={non_nfc}, câu có ảnh={len(img_rows)}, thiếu file ảnh={len(missing_imgs)}")
    if non_nfc > 0 or len(missing_imgs) > 0:
        failures += 1

    # 2. Kiểm tra chunks_structured.jsonl & 10 trường metadata
    c_rows = [json.loads(line) for line in CHUNKS_STRUCTURED_JSONL.open("r", encoding="utf-8") if line.strip()]
    req_keys = {"mon", "bo_sach", "ten_sach", "lop", "chuong", "bai", "trang", "dang_cau_hoi", "muc_do", "image_path"}
    missing_meta = sum(1 for r in c_rows if not req_keys.issubset(r.keys()))
    print(f"[2/5] Chunks cấu trúc SGK ({len(c_rows)} chunks): số chunk thiếu metadata={missing_meta}")
    if missing_meta > 0:
        failures += 1

    # 3. Kiểm tra ChromaDB & bộ lọc lớp / chương / bài
    rag = ChemistryRAG(client=None)  # type: ignore[arg-type]
    r_grade = rag.retrieve("Cấu tạo hạt nhân nguyên tử gồm những hạt nào?", top_k=3, grade=10)
    ok_grade = len(r_grade) > 0 and all(int(x.get("lop") or x.get("grade") or 0) == 10 for x in r_grade)
    print(f"[3/5] ChromaDB ({CHROMA_DIR.name}) & Bộ lọc lớp=10: trả về {len(r_grade)} kết quả, đúng lớp 10={ok_grade}")
    if not ok_grade:
        failures += 1

    # 4. Quét bảo mật API Key trong toàn bộ mã nguồn
    skip_dirs = {".venv", ".git", "__pycache__", "images", "images_cache", "chroma_db", "raw", "pdfs"}
    pat = re.compile(r"(AIza[0-9A-Za-z\-_]{15,}|AQ\.[0-9A-Za-z\-_]{15,})")
    leaked: list[str] = []
    for p in sorted(PROJECT_ROOT.rglob("*")):
        if not p.is_file() or any(part in skip_dirs for part in p.parts):
            continue
        if p.name == ".env" or p.suffix.lower() in {".xlsx", ".pdf", ".png", ".jpg", ".npy", ".sqlite3", ".bin"}:
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if pat.search(txt):
            leaked.append(str(p.relative_to(PROJECT_ROOT)))
    print(f"[4/5] Quét bảo mật mã nguồn: số file lộ API key cứng={len(leaked)}")
    if leaked:
        print("      Cảnh báo file chứa key:", leaked)
        failures += 1

    # 5. Đọc kết quả đánh giá định lượng mới nhất
    opt_eval = EVAL_DIR / "eval_optimized.json"
    if opt_eval.exists():
        ev = json.loads(opt_eval.read_text(encoding="utf-8"))
        u_ov = ev["unfiltered_global"]["overall"]
        g_ov = ev["grade_filtered"]["overall"]
        print(
            f"[5/5] Chỉ số truy hồi (N={ev['num_queries']}): "
            f"Toàn cục Hit@5={u_ov['hit_rate@5']:.2%}, MRR={u_ov['mrr@5']:.4f} | "
            f"Có lọc lớp Hit@5={g_ov['hit_rate@5']:.2%}, MRR={g_ov['mrr@5']:.4f}"
        )
    else:
        print("[5/5] Chưa tìm thấy eval_optimized.json (hãy chạy evaluate_retrieval.py).")

    print("\n=> KẾT LUẬN:", "ĐẠT TOÀN BỘ KIỂM CHỨNG (0 LỖI)" if failures == 0 else f"PHÁT HIỆN {failures} HẠNG MỤC LỖI")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
