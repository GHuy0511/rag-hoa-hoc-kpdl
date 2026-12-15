"""Hệ thống RAG Đa phương thức (Text + Image) cho môn Hóa học lớp 6-12.

Chức năng chính:
  1. Nạp tri thức từ SGK đã thu thập (`data/textbooks/sgk_hoa_6_12.jsonl`) và các file PDF/TXT/MD trong `data/raw/`.
  2. Chia đoạn (Chunking) giữ ngữ cảnh và tạo Vector Index bằng Gemini Embedding (`gemini-embedding-001`).
  3. Truy xuất lai (Hybrid Retrieval: Cosine Similarity + Keyword Overlap) có hỗ trợ lọc theo lớp.
  4. Tải & đọc ảnh minh họa từ Google Drive (`Thư mục ảnh trên Drive`) kết hợp ngữ cảnh SGK để trả lời qua `gemini-2.5-flash`.
  5. Đánh giá tự động trên bộ dữ liệu `Hóa_data.xlsx` và xuất báo cáo `eval_results.csv`.

Cách chạy:
  python rag_chemistry.py --build-index
  python rag_chemistry.py --ask "Tính chất vật lý của vàng là gì?" --grade 6
  python rag_chemistry.py --chat
  python rag_chemistry.py --eval --n 20
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
TEXTBOOK_JSONL = DATA_DIR / "textbooks" / "sgk_hoa_6_12.jsonl"
RAW_DIR = DATA_DIR / "raw"
IMAGE_CACHE_DIR = DATA_DIR / "images_cache"
INDEX_DIR = BASE_DIR / "index"
CHUNKS_PATH = INDEX_DIR / "chunks.jsonl"
EMBEDDINGS_PATH = INDEX_DIR / "embeddings.npy"
VOCAB_PATH = INDEX_DIR / "vocab.json"
DATASET_PATH = BASE_DIR / "Hóa_data.xlsx"

EMBED_MODEL = "gemini-embedding-001"
GEN_MODEL = "gemini-2.5-flash"


def get_client(api_key: str | None = None) -> genai.Client:
    load_dotenv(BASE_DIR / ".env")
    key = api_key or os.getenv("GEMINI_API_KEY", "").strip()
    if not key or key == "your_gemini_api_key_here":
        raise ValueError(
            "Chưa cấu hình GEMINI_API_KEY! Hãy đặt biến môi trường GEMINI_API_KEY, "
            "tạo file .env từ .env.example, hoặc truyền --api-key."
        )
    return genai.Client(api_key=key)


def chunk_text(text: str, max_chars: int = 2800, overlap: int = 250) -> list[str]:
    """Chia văn bản theo đoạn (paragraph) với overlap để giữ ngữ cảnh công thức Hóa học."""
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        if len(current) + len(para) + 1 <= max_chars:
            current = f"{current}\n{para}".strip() if current else para
        else:
            if current:
                chunks.append(current)
                tail = current[-overlap:] if overlap > 0 and len(current) > overlap else ""
                current = f"{tail}\n{para}".strip() if tail else para
            else:
                # Đoạn đơn lẻ quá dài -> cắt theo cửa sổ
                for start in range(0, len(para), max_chars - overlap):
                    chunks.append(para[start : start + max_chars])
                current = ""
    if current:
        chunks.append(current)
    return chunks


def load_raw_documents() -> list[dict[str, Any]]:
    """Đọc thêm các file PDF/TXT/MD nếu người dùng bỏ vào `data/raw/`."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    docs: list[dict[str, Any]] = []
    for path in sorted(RAW_DIR.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        text = ""
        if suffix in (".txt", ".md"):
            text = path.read_text(encoding="utf-8", errors="ignore")
        elif suffix == ".pdf":
            try:
                import fitz  # PyMuPDF

                with fitz.open(path) as pdf:
                    text = "\n".join(page.get_text("text") for page in pdf)
            except Exception as exc:
                print(f"[CẢNH BÁO] Không đọc được PDF {path.name}: {exc}")
                continue
        if len(text.strip()) >= 80:
            grade_match = re.search(r"(6|7|8|9|10|11|12)", path.stem)
            docs.append(
                {
                    "grade": int(grade_match.group(1)) if grade_match else 0,
                    "subject": "Hóa học",
                    "book": path.stem,
                    "title": path.stem,
                    "url": str(path),
                    "content": text,
                }
            )
    return docs


def load_all_chunks() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if TEXTBOOK_JSONL.exists():
        with TEXTBOOK_JSONL.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
    else:
        print(f"[CẢNH BÁO] Chưa thấy {TEXTBOOK_JSONL}. Hãy chạy: python scripts/crawl_textbooks.py")

    records.extend(load_raw_documents())
    # Gom giải thích từ Hóa_data.xlsx theo (Lớp, Sách, Chủ đề) để giảm số lượng chunk khi embed
    if DATASET_PATH.exists():
        try:
            df_xl = pd.read_excel(DATASET_PATH)
            grouped: dict[tuple[int, str, str], list[str]] = {}
            for _, row in df_xl.iterrows():
                expl = str(row.get("Giải thích ngắn", "")).strip()
                q_txt = str(row.get("Câu hỏi", "")).strip()
                if len(expl) < 20:
                    continue
                g = int(row["Lớp"]) if pd.notna(row["Lớp"]) else 10
                b = str(row.get("Tên nguồn", "")).strip()
                t = str(row.get("Vùng hoặc đối tượng liên quan", "")).strip() or "Hóa học"
                grouped.setdefault((g, b, t), []).append(f"- {q_txt} => {row.get('Đáp án đúng', '')}. Giải thích: {expl}")
            for (g, b, t), items in grouped.items():
                records.append(
                    {
                        "grade": g,
                        "subject": "Hóa học" if g >= 10 else "Khoa học tự nhiên",
                        "book": b,
                        "title": f"Tổng hợp {t}",
                        "url": str(DATASET_PATH),
                        "content": "\n".join(items),
                    }
                )
        except Exception as exc:
            print(f"[CẢNH BÁO] Không nạp được Hóa_data.xlsx vào index: {exc}")

    if not records:
        raise FileNotFoundError("Không có tài liệu nào để đánh chỉ mục (index)!")

    chunks: list[dict[str, Any]] = []
    for rec in records:
        for i, piece in enumerate(chunk_text(rec["content"])):
            chunks.append(
                {
                    "id": len(chunks),
                    "grade": int(rec.get("grade", 0)),
                    "book": rec.get("book", ""),
                    "title": rec.get("title", ""),
                    "url": rec.get("url", ""),
                    "chunk_idx": i,
                    "text": f"[{rec.get('book', '')} - {rec.get('title', '')}]\n{piece}",
                }
            )
    return chunks


def embed_texts(client: genai.Client, texts: list[str], batch_size: int = 45) -> np.ndarray:
    """Tạo vector embedding theo batch, tự động tuân thủ giới hạn Free Tier (100 req/phút)."""
    vectors: list[list[float]] = []
    for start in tqdm(range(0, len(texts), batch_size), desc="Embedding chunks"):
        batch = texts[start : start + batch_size]
        for attempt in range(8):
            try:
                resp = client.models.embed_content(model=EMBED_MODEL, contents=batch)
                for emb in resp.embeddings:
                    vectors.append(emb.values)
                break
            except Exception as exc:
                msg = str(exc)
                m_delay = re.search(r"retry in (\d+(?:\.\d+)?)s", msg, flags=re.IGNORECASE)
                wait = max(62, int(float(m_delay.group(1))) + 3) if m_delay else 62
                print(f"\n[Retry {attempt + 1}/8] Chạm giới hạn tốc độ API, đợi {wait}s...")
                time.sleep(wait)
        else:
            raise RuntimeError("Embedding thất bại sau 8 lần thử.")
        # Nghỉ nhẹ giữa các batch để giữ dưới 100 req/phút
        if start + batch_size < len(texts):
            time.sleep(30)

    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


def build_tfidf_vectors(texts: list[str], max_features: int = 2500) -> tuple[np.ndarray, dict[str, Any]]:
    """Tạo ma trận Vector TF-IDF chuẩn hóa L2 bằng NumPy (tốc độ <1s, không tốn quota API)."""
    from collections import Counter
    import math

    tokenized = [re.findall(r"[a-zA-Z0-9À-ỹ]+", t.lower()) for t in texts]
    n_docs = len(tokenized)
    df_counts: Counter[str] = Counter()
    for toks in tokenized:
        df_counts.update(set(toks))

    # Lọc từ xuất hiện >= 2 tài liệu, lấy top max_features
    candidates = [(tok, df) for tok, df in df_counts.items() if df >= 2]
    candidates.sort(key=lambda x: x[1], reverse=True)
    selected = candidates[:max_features]

    vocab = {tok: i for i, (tok, _) in enumerate(selected)}
    idf = np.array([math.log((n_docs + 1) / (df + 1)) + 1.0 for _, df in selected], dtype=np.float32)

    mat = np.zeros((n_docs, len(vocab)), dtype=np.float32)
    for row_idx, toks in enumerate(tokenized):
        tf = Counter(toks)
        for tok, cnt in tf.items():
            col_idx = vocab.get(tok)
            if col_idx is not None:
                mat[row_idx, col_idx] = (1.0 + math.log(cnt)) * idf[col_idx]

    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    mat = mat / norms
    return mat, {"vocab": vocab, "idf": idf.tolist()}


def vectorize_query_tfidf(query: str, vocab_data: dict[str, Any]) -> np.ndarray:
    from collections import Counter
    import math

    vocab = vocab_data["vocab"]
    idf = vocab_data["idf"]
    vec = np.zeros(len(vocab), dtype=np.float32)
    tf = Counter(re.findall(r"[a-zA-Z0-9À-ỹ]+", query.lower()))
    for tok, cnt in tf.items():
        idx = vocab.get(tok)
        if idx is not None:
            vec[idx] = (1.0 + math.log(cnt)) * float(idf[idx])
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


def build_index(client: genai.Client | None = None, use_gemini_embed: bool = False) -> None:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    chunks = load_all_chunks()
    print(f"[*] Tổng số chunks cần index: {len(chunks)}")

    if use_gemini_embed and client is not None:
        embeddings = embed_texts(client, [c["text"] for c in chunks])
        if VOCAB_PATH.exists():
            VOCAB_PATH.unlink()
    else:
        embeddings, vocab_data = build_tfidf_vectors([c["text"] for c in chunks])
        VOCAB_PATH.write_text(json.dumps(vocab_data, ensure_ascii=False), encoding="utf-8")

    with CHUNKS_PATH.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    np.save(EMBEDDINGS_PATH, embeddings)
    print(f"[HOÀN TẤT] Đã lưu Vector Index tại {INDEX_DIR} ({embeddings.shape})")


class ChemistryRAG:
    def __init__(self, client: genai.Client):
        if not CHUNKS_PATH.exists() or not EMBEDDINGS_PATH.exists():
            raise FileNotFoundError(
                "Chưa có Vector Index! Hãy chạy `python rag_chemistry.py --build-index` trước."
            )
        self.client = client
        self.chunks: list[dict[str, Any]] = [
            json.loads(line) for line in CHUNKS_PATH.open("r", encoding="utf-8") if line.strip()
        ]
        self.embeddings: np.ndarray = np.load(EMBEDDINGS_PATH)
        self.vocab_data: dict[str, Any] | None = (
            json.loads(VOCAB_PATH.read_text(encoding="utf-8")) if VOCAB_PATH.exists() else None
        )

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        return set(re.findall(r"[a-zA-Z0-9À-ỹ]+", text.lower()))

    def retrieve(
        self, query: str, top_k: int = 5, grade: int | None = None, alpha: float = 0.8
    ) -> list[dict[str, Any]]:
        """Truy xuất lai: alpha * cosine_similarity + (1 - alpha) * keyword_overlap."""
        if self.vocab_data is not None:
            q_vec = vectorize_query_tfidf(query, self.vocab_data)
        else:
            resp = self.client.models.embed_content(model=EMBED_MODEL, contents=query)
            q_vec = np.asarray(resp.embeddings[0].values, dtype=np.float32)
            q_norm = np.linalg.norm(q_vec)
            if q_norm > 0:
                q_vec = q_vec / q_norm

        sem_scores = self.embeddings @ q_vec
        q_tokens = self._tokenize(query)

        scored: list[tuple[float, int]] = []
        for idx, chunk in enumerate(self.chunks):
            c_tokens = self._tokenize(chunk["text"])
            kw_score = len(q_tokens & c_tokens) / max(len(q_tokens), 1)
            score = alpha * float(sem_scores[idx]) + (1.0 - alpha) * kw_score
            if grade is not None and chunk["grade"] == grade:
                score += 0.08  # Ưu tiên nhẹ đúng lớp học
            scored.append((score, idx))

        scored.sort(key=lambda x: x[0], reverse=True)
        results: list[dict[str, Any]] = []
        for score, idx in scored[:top_k]:
            item = dict(self.chunks[idx])
            item["score"] = round(score, 4)
            results.append(item)
        return results

    @staticmethod
    def load_image(image_source: str | None) -> Image.Image | None:
        """Tải ảnh từ đường dẫn local hoặc link Google Drive (có cache)."""
        if not image_source or not isinstance(image_source, str):
            return None
        image_source = image_source.strip()
        if not image_source:
            return None

        local_path = Path(image_source)
        if local_path.exists():
            return Image.open(local_path).convert("RGB")

        match = re.search(r"/d/([^/]+)|[?&]id=([^&]+)", image_source)
        if match:
            file_id = match.group(1) or match.group(2)
            IMAGE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            cache_file = IMAGE_CACHE_DIR / f"{file_id}.png"
            if cache_file.exists():
                return Image.open(cache_file).convert("RGB")
            dl_url = f"https://drive.google.com/uc?export=download&id={file_id}"
            req = urllib.request.Request(dl_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                raw = resp.read()
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            img.save(cache_file, format="PNG")
            return img
        return None

    def answer(
        self,
        question: str,
        choices: str | None = None,
        image_source: str | None = None,
        grade: int | None = None,
        source_book: str | None = None,
        source_page: str | None = None,
        history: list[dict[str, str]] | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        if not choices and not image_source:
            q_clean = re.sub(r"[^\wÀ-ỹ\s]", "", question.lower()).strip()
            greetings = {"xin chao", "xin chào", "chao", "chào", "chao ban", "chào bạn", "hello", "hi", "hey", "alo"}
            thanks = {"cam on", "cảm ơn", "thank", "thanks", "ok", "oke", "cam on ban", "cảm ơn bạn"}
            if q_clean in greetings:
                return {
                    "answer": "Chào bạn! Mình là trợ lý ôn tập môn Hóa học (lớp 6–12). Bạn muốn hỏi về bài học, phản ứng hay công thức Hóa học nào hôm nay?",
                    "contexts": [],
                    "has_image": False,
                    "out_of_scope": False,
                }
            if q_clean in thanks:
                return {
                    "answer": "Không có chi! Nếu bạn cần giải đáp thêm kiến thức Hóa học lớp 6–12 thì cứ nhắn mình nhé.",
                    "contexts": [],
                    "has_image": False,
                    "out_of_scope": False,
                }

        # Nếu có lịch sử hội thoại, ghép thêm ngữ cảnh câu trước để truy xuất chính xác câu hỏi nối tiếp
        retrieval_query = question
        if history and not choices:
            recent_user_turns = [h["text"] for h in history[-4:] if h.get("role") == "user"]
            if recent_user_turns:
                retrieval_query = " ".join(recent_user_turns[-2:]) + " " + question

        contexts = self.retrieve(retrieval_query, top_k=top_k, grade=grade)
        context_block = "\n\n---\n\n".join(
            f"[Nguồn {i + 1} | Lớp {c['grade']} | {c['book']} | {c['title']}]\n{c['text']}"
            for i, c in enumerate(contexts)
        )
        ref_hint = ""
        if source_book or source_page:
            ref_hint = f"\nThông tin nguồn câu hỏi: {source_book or ''} — {source_page or ''}.\n"

        if choices:
            prompt = (
                "Bạn là trợ lý học tập chuyên môn HÓA HỌC (chương trình phổ thông lớp 6–12).\n"
                "Hãy trả lời câu hỏi trắc nghiệm dựa trên NGỮ CẢNH SÁCH GIÁO KHOA được cung cấp và HÌNH ẢNH đính kèm (nếu có).\n"
                "Yêu cầu trình bày:\n"
                "1. Dòng đầu tiên ghi: `ĐÁP ÁN: <A/B/C/D>`.\n"
                "2. **Căn cứ sách giáo khoa:** Ghi rõ tên sách, bài học và số trang (ví dụ: *Theo SGK ..., Trang ...*).\n"
                "3. **Trích dẫn nội dung gốc từ SGK:** Trích dẫn đoạn kiến thức liên quan từ NGỮ CẢNH SÁCH GIÁO KHOA (dùng dấu `>` ở đầu dòng).\n"
                "4. **Giải thích dễ hiểu:** Diễn đạt lại mượt mà, rõ ràng vì sao đáp án đó đúng (kết hợp chi tiết trong ảnh nếu có).\n"
                f"{ref_hint}\n"
                f"### NGỮ CẢNH SÁCH GIÁO KHOA:\n{context_block}\n\n"
                f"### CÂU HỎI:\n{question}\n\n"
                f"### CÁC PHƯƠNG ÁN:\n{choices}\n"
            )
        else:
            hist_block = ""
            if history:
                lines = []
                for h in history[-6:]:
                    role_label = "Học sinh" if h.get("role") == "user" else "Trợ lý"
                    lines.append(f"- {role_label}: {h.get('text', '')[:400]}")
                hist_block = "\n### LỊCH SỬ TRÒ CHUYỆN GẦN ĐÂY:\n" + "\n".join(lines) + "\n"

            prompt = (
                "Bạn là một gia sư AI thông minh, thân thiện và tự nhiên như Gemini, CHỈ CHUYÊN VỀ MÔN HÓA HỌC (lớp 6–12).\n"
                "Nguyên tắc trò chuyện:\n"
                "- Trả lời tự nhiên, mạch lạc, linh hoạt theo đúng ngữ cảnh câu hỏi (KHÔNG rập khuôn đánh số 1-2-3 máy móc).\n"
                "- Nếu học sinh hỏi nối tiếp (ví dụ: 'tại sao vậy?', 'cho ví dụ đi', 'viết phương trình đó'), hãy nối tiếp tự nhiên dựa trên LỊCH SỬ TRÒ CHUYỆN.\n"
                "- Nếu câu hỏi hoàn toàn KHÔNG thuộc môn Hóa học (toán, văn, sử, địa, lập trình, giải trí...) thì từ chối lịch sự bằng dòng:\n"
                "`NGOÀI PHẠM VI: Mình chỉ hỗ trợ các câu hỏi liên quan đến môn Hóa học (lớp 6–12). Bạn hãy hỏi về Hóa học nhé!`\n"
                "- Với câu hỏi Hóa học: diễn đạt mượt mà, dễ hiểu dựa trên NGỮ CẢNH SÁCH GIÁO KHOA bên dưới; khi nêu kiến thức lý thuyết, "
                "hãy lồng ghép tự nhiên tên sách/bài học/trang trích dẫn (và trích 1 câu ngắn từ sách nếu cần) để học sinh đối chiếu.\n"
                "- Ở cuối câu trả lời Hóa học hợp lệ, thêm đúng 1 dòng bắt đầu bằng `GOI_Y:` chứa 3 câu hỏi tiếp theo ngắn gọn (cách nhau bằng dấu `|`) để học sinh có thể bấm hỏi tiếp.\n"
                f"{ref_hint}{hist_block}\n"
                f"### NGỮ CẢNH SÁCH GIÁO KHOA:\n{context_block}\n\n"
                f"### CÂU HỎI HIỆN TẠI:\n{question}\n"
            )

        contents: list[Any] = [prompt]
        img = None
        if image_source:
            try:
                img = self.load_image(image_source)
                if img is not None:
                    contents.append(img)
            except Exception as exc:
                print(f"[CẢNH BÁO] Không tải được ảnh ({image_source}): {exc}")

        for attempt in range(6):
            try:
                resp = self.client.models.generate_content(
                    model=GEN_MODEL,
                    contents=contents,
                    config=types.GenerateContentConfig(temperature=0.1),
                )
                ans_text = resp.text or ""
                is_oos = "NGOÀI PHẠM VI:" in ans_text.upper()
                follow_ups: list[str] = []
                if not is_oos and not choices:
                    m_fu = re.search(r"(?:^|\n)GOI_Y\s*:\s*(.+)$", ans_text, flags=re.IGNORECASE)
                    if m_fu:
                        follow_ups = [x.strip() for x in m_fu.group(1).split("|") if x.strip()][:3]
                        ans_text = ans_text[: m_fu.start()].strip()
                return {
                    "answer": ans_text,
                    "contexts": [] if is_oos else contexts,
                    "has_image": img is not None,
                    "out_of_scope": is_oos,
                    "follow_ups": follow_ups,
                }
            except Exception as exc:
                m_d = re.search(r"retry in (\d+(?:\.\d+)?)s", str(exc), flags=re.IGNORECASE)
                wait = max(25, int(float(m_d.group(1))) + 3) if m_d else min(65, 15 * (attempt + 1))
                print(f"[Retry {attempt + 1}/6] Lỗi Gemini ({exc}), đợi {wait}s...")
                time.sleep(wait)
        raise RuntimeError("Gọi Gemini API thất bại sau 6 lần thử.")

    def generate_questions(
        self,
        grade: int,
        topic: str = "",
        difficulty: str = "Thông hiểu",
        num_questions: int = 3,
    ) -> list[dict[str, Any]]:
        """Sinh bộ câu hỏi trắc nghiệm ôn tập mới bằng RAG + Gemini từ đúng ngữ cảnh SGK."""
        query = f"Lớp {grade} {topic or 'Hóa học'} lý thuyết trọng tâm"
        contexts = self.retrieve(query, top_k=5, grade=grade)
        context_block = "\n\n---\n\n".join(
            f"[Nguồn | Lớp {c['grade']} | {c['book']} | {c['title']}]\n{c['text']}"
            for c in contexts
        )
        num_questions = max(1, min(5, int(num_questions)))
        prompt = (
            f"Bạn là giáo viên Hóa học. Dựa CHẶT CHẼ vào NGỮ CẢNH SÁCH GIÁO KHOA bên dưới, hãy tạo {num_questions} câu hỏi trắc nghiệm "
            f"cho Lớp {grade}, chủ đề '{topic or 'Tổng hợp'}', mức độ '{difficulty}'.\n"
            "Yêu cầu:\n"
            "- Mỗi câu có đúng 4 phương án A, B, C, D rõ ràng và chỉ 1 đáp án đúng.\n"
            "- Đáp án và giải thích phải chính xác 100% theo SGK, ghi rõ tên sách và bài học.\n"
            "- Trả về DUY NHẤT một mảng JSON hợp lệ (không bọc ```json hay chữ thừa) theo cấu trúc:\n"
            '[{"question":"...","choices":["A. ...","B. ...","C. ...","D. ..."],"correct_letter":"A","explanation":"...","source_book":"...","source_page":"Trang ..."}]\n\n'
            f"### NGỮ CẢNH SÁCH GIÁO KHOA:\n{context_block}"
        )
        for attempt in range(4):
            try:
                resp = self.client.models.generate_content(
                    model=GEN_MODEL,
                    contents=prompt,
                    config=types.GenerateContentConfig(temperature=0.2),
                )
                raw = (resp.text or "").strip()
                m = re.search(r"\[.*\]", raw, flags=re.DOTALL)
                items = json.loads(m.group(0)) if m else []
                cleaned: list[dict[str, Any]] = []
                for idx, it in enumerate(items[:num_questions]):
                    ch_list = it.get("choices") or []
                    parsed_choices = []
                    for c_str in ch_list:
                        mc = re.match(r"^([ABCD])[\.\)\:]\s*(.+)$", str(c_str).strip(), flags=re.I)
                        if mc:
                            parsed_choices.append({"letter": mc.group(1).upper(), "text": mc.group(2).strip()})
                    if len(parsed_choices) < 2:
                        continue
                    cleaned.append(
                        {
                            "id": 900000 + int(time.time() * 10) % 90000 + idx,
                            "grade": grade,
                            "topic": topic or "Tổng hợp",
                            "difficulty": difficulty,
                            "source_book": str(it.get("source_book") or (contexts[0]["book"] if contexts else f"SGK Hóa học {grade}")),
                            "source_page": str(it.get("source_page") or "Trang 1"),
                            "image_url": "",
                            "question": str(it.get("question", "")).strip(),
                            "choices_raw": "\n".join(str(x) for x in ch_list),
                            "choices": parsed_choices,
                            "correct_letter": str(it.get("correct_letter", "A")).strip().upper()[:1],
                            "explanation": str(it.get("explanation", "")).strip(),
                            "generated_by_rag": True,
                        }
                    )
                return cleaned
            except Exception as exc:
                wait = min(30, 5 * (attempt + 1))
                print(f"[Retry {attempt + 1}/4] Sinh câu hỏi lỗi ({exc}), đợi {wait}s...")
                time.sleep(wait)
        raise RuntimeError("Không thể sinh câu hỏi bằng RAG lúc này.")


def extract_choice_letter(text: str) -> str:
    m = re.search(r"ĐÁP\s*ÁN\s*:\s*([ABCD])", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m = re.search(r"\b([ABCD])\.", text.strip())
    return m.group(1).upper() if m else ""


def evaluate_dataset(rag: ChemistryRAG, n: int = 20, seed: int = 42) -> None:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy {DATASET_PATH}")
    df = pd.read_excel(DATASET_PATH)
    sample = df.sample(n=min(n, len(df)), random_state=seed)

    results: list[dict[str, Any]] = []
    correct = 0
    grade_hits = 0

    for _, row in tqdm(sample.iterrows(), total=len(sample), desc="Đánh giá RAG"):
        grade = int(row["Lớp"])
        question = str(row["Câu hỏi"])
        choices = str(row["Các phương án"])
        gold_full = str(row["Đáp án đúng"]).strip()
        gold_letter = gold_full[0].upper() if gold_full and gold_full[0].upper() in "ABCD" else ""
        img_url = row["Thư mục ảnh trên Drive"] if pd.notna(row["Thư mục ảnh trên Drive"]) else None

        out = rag.answer(question=question, choices=choices, image_source=img_url, grade=grade)
        pred_letter = extract_choice_letter(out["answer"])
        is_correct = bool(gold_letter and pred_letter == gold_letter)
        correct += int(is_correct)
        hit = any(c["grade"] == grade for c in out["contexts"])
        grade_hits += int(hit)

        results.append(
            {
                "Lớp": grade,
                "Chủ đề": row.get("Chủ đề", ""),
                "Câu hỏi": question,
                "Đáp án đúng": gold_letter,
                "Dự đoán": pred_letter,
                "Đúng?": is_correct,
                "Có ảnh?": out["has_image"],
                "Retrieval đúng lớp?": hit,
                "Phản hồi": out["answer"],
            }
        )

    out_csv = BASE_DIR / "eval_results.csv"
    pd.DataFrame(results).to_csv(out_csv, index=False, encoding="utf-8-sig")
    total = len(results)
    print("\n=== KẾT QUẢ ĐÁNH GIÁ RAG ===")
    print(f"Số mẫu kiểm thử       : {total}")
    print(f"Accuracy (trắc nghiệm): {correct}/{total} ({correct / total:.1%})")
    print(f"Grade Retrieval Hit   : {grade_hits}/{total} ({grade_hits / total:.1%})")
    print(f"Chi tiết đã lưu tại   : {out_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Hệ thống RAG Đa phương thức Hóa học 6-12")
    parser.add_argument("--api-key", type=str, default=None, help="Gemini API Key")
    parser.add_argument("--build-index", action="store_true", help="Tạo Vector Index từ SGK")
    parser.add_argument("--ask", type=str, default=None, help="Hỏi một câu trực tiếp")
    parser.add_argument("--image", type=str, default=None, help="Đường dẫn ảnh hoặc link Drive")
    parser.add_argument("--grade", type=int, default=None, help="Lọc/ưu tiên theo lớp (6-12)")
    parser.add_argument("--chat", action="store_true", help="Chế độ hỏi đáp tương tác")
    parser.add_argument("--eval", action="store_true", help="Đánh giá trên Hóa_data.xlsx")
    parser.add_argument("--n", type=int, default=20, help="Số câu dùng để đánh giá")
    args = parser.parse_args()

    if args.build_index:
        build_index(client=None, use_gemini_embed=False)
        return

    client = get_client(args.api_key)

    rag = ChemistryRAG(client)

    if args.ask:
        res = rag.answer(args.ask, image_source=args.image, grade=args.grade)
        print("\n=== TRẢ LỜI ===\n")
        print(res["answer"])
        print("\n=== NGUỒN TRUY XUẤT ===")
        for i, c in enumerate(res["contexts"], 1):
            print(f"{i}. [Lớp {c['grade']}] {c['title']} (score={c['score']})")
        return

    if args.eval:
        evaluate_dataset(rag, n=args.n)
        return

    if args.chat:
        print("=== HỆ THỐNG RAG HÓA HỌC 6-12 (gõ 'exit' để thoát) ===")
        while True:
            q = input("\nCâu hỏi: ").strip()
            if q.lower() in ("exit", "quit", "q"):
                break
            if not q:
                continue
            img = input("Link Drive / đường dẫn ảnh (Enter để bỏ qua): ").strip() or None
            g_str = input("Lớp (6-12, Enter để bỏ qua): ").strip()
            g = int(g_str) if g_str.isdigit() else None
            res = rag.answer(q, image_source=img, grade=g)
            print("\n" + res["answer"])
        return

    parser.print_help()


if __name__ == "__main__":
    main()
