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
PROJECT_ROOT = BASE_DIR.parent
DATA_DIR = BASE_DIR / "data"
TEXTBOOK_JSONL = DATA_DIR / "textbooks" / "sgk_hoa_6_12.jsonl"
CHUNKS_STRUCTURED_JSONL = DATA_DIR / "processed" / "chunks_structured.jsonl"
RAW_DIR = DATA_DIR / "raw"
IMAGES_DIR = DATA_DIR / "images"
IMAGE_CACHE_DIR = DATA_DIR / "images_cache"
INDEX_DIR = BASE_DIR / "index"
CHROMA_DIR = INDEX_DIR / "chroma_db"
CHROMA_COLLECTION = "hoa_hoc_6_12"
CHUNKS_PATH = INDEX_DIR / "chunks.jsonl"
EMBEDDINGS_PATH = INDEX_DIR / "embeddings.npy"
VOCAB_PATH = INDEX_DIR / "vocab.json"
DATASET_PATH = (BASE_DIR / "Hóa_data.xlsx") if (BASE_DIR / "Hóa_data.xlsx").exists() else (PROJECT_ROOT / "Hóa_data.xlsx")

VN_EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EMBED_MODEL = "gemini-embedding-001"
GEN_MODEL = "gemini-2.5-flash"

_VN_EMBEDDER: Any = None


def get_vn_embedder() -> Any:
    global _VN_EMBEDDER
    if _VN_EMBEDDER is None:
        from sentence_transformers import SentenceTransformer

        _VN_EMBEDDER = SentenceTransformer(VN_EMBED_MODEL)
    return _VN_EMBEDDER


def get_client(api_key: str | None = None) -> genai.Client:
    load_dotenv(PROJECT_ROOT / ".env")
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


def _load_structured_chunks() -> list[dict[str, Any]]:
    """Nạp chunks đã chuẩn hóa & gắn metadata đầy đủ từ chunks_structured.jsonl."""
    if CHUNKS_STRUCTURED_JSONL.exists():
        items: list[dict[str, Any]] = []
        with CHUNKS_STRUCTURED_JSONL.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                lop = int(row.get("lop") or 10)
                ten_sach = str(row.get("ten_sach") or "")
                bai = str(row.get("bai") or "")
                items.append(
                    {
                        "id": str(row.get("id") or f"chunk_{len(items)}"),
                        "text": str(row.get("text") or ""),
                        "mon": str(row.get("mon") or "Hóa học"),
                        "bo_sach": str(row.get("bo_sach") or ""),
                        "ten_sach": ten_sach,
                        "lop": lop,
                        "chuong": str(row.get("chuong") or ""),
                        "bai": bai,
                        "trang": str(row.get("trang") or ""),
                        "dang_cau_hoi": str(row.get("dang_cau_hoi") or "Lý thuyết"),
                        "muc_do": str(row.get("muc_do") or ""),
                        "image_path": str(row.get("image_path") or ""),
                        # Tương thích ngược với các hàm cũ
                        "book": ten_sach,
                        "grade": lop,
                        "title": bai,
                    }
                )
        if items:
            return items
    return load_all_chunks()


def build_index(client: genai.Client | None = None, use_gemini_embed: bool = False) -> None:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    chunks = _load_structured_chunks()
    print(f"[*] Tổng số chunks cần index: {len(chunks)}")

    with CHUNKS_PATH.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    if use_gemini_embed and client is not None:
        embeddings = embed_texts(client, [c["text"] for c in chunks])
        if VOCAB_PATH.exists():
            VOCAB_PATH.unlink()
        np.save(EMBEDDINGS_PATH, embeddings)
        print(f"[HOÀN TẤT] Đã lưu Gemini Vector Index tại {INDEX_DIR} ({embeddings.shape})")
        return

    import chromadb

    embedder = get_vn_embedder()
    texts = [c["text"] for c in chunks]
    print(f"[*] Đang tạo embedding tiếng Việt bằng {VN_EMBED_MODEL}...")
    embeddings = np.asarray(
        embedder.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True),
        dtype=np.float32,
    )
    np.save(EMBEDDINGS_PATH, embeddings)

    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        chroma_client.delete_collection(CHROMA_COLLECTION)
    except Exception:
        pass
    collection = chroma_client.create_collection(
        name=CHROMA_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )

    batch_size = 500
    for start in range(0, len(chunks), batch_size):
        end = min(start + batch_size, len(chunks))
        batch = chunks[start:end]
        ids = [str(c.get("id") or f"chunk_{i}") for i, c in enumerate(batch, start=start)]
        docs = [c["text"] for c in batch]
        embs = embeddings[start:end].tolist()
        metas = [
            {
                "mon": str(c.get("mon") or "Hóa học"),
                "bo_sach": str(c.get("bo_sach") or ""),
                "ten_sach": str(c.get("ten_sach") or c.get("book") or ""),
                "lop": int(c.get("lop") or c.get("grade") or 10),
                "chuong": str(c.get("chuong") or ""),
                "bai": str(c.get("bai") or c.get("title") or ""),
                "trang": str(c.get("trang") or ""),
                "dang_cau_hoi": str(c.get("dang_cau_hoi") or ""),
                "muc_do": str(c.get("muc_do") or ""),
                "image_path": str(c.get("image_path") or ""),
                "book": str(c.get("book") or c.get("ten_sach") or ""),
                "grade": int(c.get("grade") or c.get("lop") or 10),
                "title": str(c.get("title") or c.get("bai") or ""),
            }
            for c in batch
        ]
        collection.add(ids=ids, documents=docs, embeddings=embs, metadatas=metas)

    print(f"[HOÀN TẤT] Đã lưu ChromaDB Vector Index tại {CHROMA_DIR} ({len(chunks)} chunks)")


class ChemistryRAG:
    def __init__(self, client: genai.Client):
        has_chroma = CHROMA_DIR.exists()
        has_numpy = CHUNKS_PATH.exists() and EMBEDDINGS_PATH.exists()
        if not has_chroma and not has_numpy:
            raise FileNotFoundError(
                "Chưa có Vector Index! Hãy chạy `python app/rag_chemistry.py --build-index` trước."
            )
        self.client = client
        self.collection: Any = None
        self.embedder: Any = None
        if has_chroma:
            import chromadb

            chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
            self.collection = chroma_client.get_collection(CHROMA_COLLECTION)
            self.embedder = get_vn_embedder()

        self.chunks: list[dict[str, Any]] = (
            [json.loads(line) for line in CHUNKS_PATH.open("r", encoding="utf-8") if line.strip()]
            if CHUNKS_PATH.exists()
            else []
        )
        self.chunk_by_id: dict[str, int] = {
            str(c.get("id") or f"chunk_{i}"): i for i, c in enumerate(self.chunks)
        }
        self.embeddings: np.ndarray | None = np.load(EMBEDDINGS_PATH) if EMBEDDINGS_PATH.exists() else None
        self.vocab_data: dict[str, Any] | None = (
            json.loads(VOCAB_PATH.read_text(encoding="utf-8")) if VOCAB_PATH.exists() else None
        )
        self._init_bm25_index()

    _STOPWORDS: set[str] = {
        "là", "gì", "như", "thế", "nào", "ra", "sao", "của", "và", "các", "những",
        "có", "trong", "được", "với", "khi", "tại", "vì", "cho", "hãy", "nêu", "theo",
        "bằng", "từ", "đến", "hay", "hoặc", "về", "một", "số", "nhiều", "ít", "này",
        "đó", "thì", "mà", "để", "cách", "ý", "nghĩa", "khác", "nhau", "giữa", "loại",
    }

    # Từ điển ánh xạ hai chiều Danh pháp Hóa học Tiếng Việt truyền thống <-> IUPAC (GDPT 2018)
    _CHEM_SYNONYMS: list[tuple[str, str]] = [
        (r"\brượu\s+etylic\b", "ethylic alcohol ethanol c2h5oh"),
        (r"\bancol\s+etylic\b", "ethylic alcohol ethanol c2h5oh"),
        (r"\baxit\s+axetic\b", "acetic acid ch3cooh"),
        (r"\baxit\s+sunfuric\b", "sulfuric acid h2so4"),
        (r"\baxit\s+clohiđric\b|\baxit\s+clohidric\b", "hydrochloric acid hcl"),
        (r"\baxit\s+nitric\b", "nitric acid hno3"),
        (r"\baxit\s+cacboxylic\b", "carboxylic acid"),
        (r"\bamino\s+axit\b", "amino acid"),
        (r"\baxit\s+béo\b", "acid béo"),
        (r"\baxit\b", "acid"),
        (r"\bbazơ\b|\bbazo\b", "base kiềm"),
        (r"\boxit\b", "oxide"),
        (r"\bkhí\s+oxi\b|\bnguyên\s+tố\s+oxi\b|\bđơn\s+chất\s+oxi\b", "oxygen o2"),
        (r"\bamoniac\b", "ammonia nh3"),
        (r"\bamoni\b", "ammonium nh4"),
        (r"\blưu\s+huỳnh\b", "sulfur"),
        (r"\bnitơ\b", "nitrogen n2"),
        (r"\bphotpho\b", "phosphorus"),
        (r"\bbạc\s+nitrat\b", "silver nitrate agno3"),
        (r"\bclorua\s+vôi\b", "calcium oxychloride clorua vôi"),
        (r"\bclorua\b", "chloride"),
        (r"\bsunfat\b", "sulfate so4"),
        (r"\bbacl2\b", "barium chloride bacl2 ba2+"),
        (r"\bba\(no3\)2\b", "barium nitrate ba2+"),
        (r"\banđehit\b|\bandehit\b", "aldehyde hợp chất carbonyl"),
        (r"\bxeton\b", "ketone hợp chất carbonyl"),
        (r"\bcacbonyl\b", "carbonyl"),
        (r"\beste\s+hóa\b|\beste\s+hoá\b", "ester hóa ester hoá"),
        (r"\beste\b", "ester"),
        (r"\bancol\b", "alcohol"),
        (r"\bhiđrocacbon\b|\bhidrocacbon\b", "hydrocarbon"),
        (r"\bankan\b", "alkane"),
        (r"\banken\b", "alkene hydrocarbon không no"),
        (r"\bankin\b", "alkyne hydrocarbon không no"),
        (r"\baren\b", "arene"),
        (r"\bcacbohiđrat\b|\bcacbohidrat\b", "carbohydrate"),
        (r"\bglucozơ\b|\bglucozo\b", "glucose"),
        (r"\bfructozơ\b|\bfructozo\b", "fructose"),
        (r"\bsaccarozơ\b|\bsaccarozo\b", "saccharose"),
        (r"\bxenlulozơ\b|\bxenlulozo\b", "cellulose"),
        (r"\bamin\b", "amine"),
        (r"\banilin\b", "aniline"),
        (r"\bpeptit\b", "peptide"),
        (r"\bpolime\b", "polymer"),
        (r"\bnilon\b", "nylon"),
        (r"\bso2\b", "sulfur dioxide"),
        (r"\bh2so4\b", "sulfuric acid"),
        (r"\bnh3\b", "ammonia"),
        (r"\bnox\b|\bno2\b", "nitrogen oxide mưa acid"),
        (r"\bch2=ch2\b|\bc2h4\b", "ethylene alkene"),
        (r"\bc2h5oh\b", "ethylic alcohol ethanol"),
        (r"\bch3cooh\b", "acetic acid"),
    ]

    _NON_CHEM_KHTN_PATTERNS: tuple[str, ...] = (
        "đột biến", "nhiễm sắc thể", "di truyền", "mendel", "tiến hóa", "tiến hoá",
        "nguyên phân", "giảm phân", "khóa lưỡng phân", "tế bào", "quang hợp",
        "thực vật", "động vật", "hệ hô hấp", "dinh dưỡng và tiêu hóa", "cảm ứng điện từ",
        "đoạn mạch", "cường độ dòng điện", "khúc xạ", "thấu kính", "lăng kính",
        "truyền âm", "phản xạ âm", "quãng đường", "từ gene đến tính trạng",
    )

    @classmethod
    def expand_chemistry_query(cls, query: str) -> str:
        """Mở rộng truy vấn với thuật ngữ IUPAC / công thức tương đương trong SGK GDPT 2018."""
        q_low = re.sub(r"\bso4\s+2-\b", "so42-", query.lower())
        additions: list[str] = []
        for pat, repl in cls._CHEM_SYNONYMS:
            if re.search(pat, q_low, flags=re.IGNORECASE):
                additions.append(repl)
        if not additions:
            return query
        return f"{query} ({' '.join(additions)})"

    @classmethod
    def _tokenize_bm25(cls, text: str) -> list[str]:
        """Tách từ giữ nguyên công thức hóa học, thuật ngữ tiếng Việt và tạo bigram chuyên ngành."""
        norm = re.sub(r"\bso4\s+2-\b", "so42-", text.lower())
        # Trích xuất các công thức/ký hiệu phức tạp trước (CH2=CH2, Cu(OH)2, [Cu(NH3)4]2+, Ca2+, nylon-6,6...)
        chem_formulas = re.findall(
            r"\[?[a-z]{1,3}[0-9]*(?:[\(\)\=\-\+][a-z0-9\+\-,]+)+\]?",
            norm,
        )
        words = [
            w
            for w in re.findall(r"[a-z0-9à-ỹ]+", norm)
            if w not in cls._STOPWORDS and (len(w) > 1 or w in {"k", "s", "p", "c", "n", "h", "o", "f", "i"})
        ]
        bigrams = [f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1)]
        return words + chem_formulas + bigrams

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        return set(re.findall(r"[a-zA-Z0-9À-ỹ]+", text.lower()))

    def _compute_quality_factor(self, chunk: dict[str, Any]) -> float:
        """Giảm nhiễu các chunk chỉ chứa tiêu đề rỗng (stub) hoặc bài Sinh/Lý trong KHTN 6-9."""
        raw_text = str(chunk.get("text") or "")
        body = raw_text.split("]\n", 1)[-1].strip() if "]\n" in raw_text else raw_text.strip()
        # Loại bỏ dòng heading ## lặp lại tên bài để đo độ dài nội dung thực sự
        body_lines = [
            ln.strip()
            for ln in body.splitlines()
            if ln.strip() and not ln.strip().startswith("## ")
        ]
        clean_body = "\n".join(body_lines)
        if len(clean_body) < 75 or clean_body.lower().startswith("xem thử lý thuyết"):
            return 0.35

        lop = int(chunk.get("lop") or chunk.get("grade") or 10)
        bai_low = f"{chunk.get('chuong', '')} {chunk.get('bai', '')} {chunk.get('title', '')}".lower()
        if lop <= 9 and any(p in bai_low for p in self._NON_CHEM_KHTN_PATTERNS):
            return 0.40

        if str(chunk.get("dang_cau_hoi") or "") == "Lý thuyết SGK" and len(clean_body) >= 120:
            return 1.07
        return 1.0

    def _init_bm25_index(self) -> None:
        """Khởi tạo chỉ mục Okapi BM25 trong bộ nhớ cho 2.402 chunks (< 50 ms)."""
        from collections import Counter
        import math

        self.bm25_tf: list[Counter[str]] = []
        self.bm25_dl: list[int] = []
        self.bm25_idf: dict[str, float] = {}
        self.chunk_quality: list[float] = []
        self.title_tokens: list[set[str]] = []

        n_docs = len(self.chunks)
        if n_docs == 0:
            self.bm25_avgdl = 1.0
            return

        df: Counter[str] = Counter()
        for c in self.chunks:
            header = f"{c.get('chuong', '')} {c.get('bai', '')} {c.get('title', '')}"
            toks = self._tokenize_bm25(f"{header}\n{c.get('text', '')}")
            tf = Counter(toks)
            self.bm25_tf.append(tf)
            self.bm25_dl.append(len(toks))
            self.chunk_quality.append(self._compute_quality_factor(c))
            self.title_tokens.append(set(self._tokenize_bm25(header)))
            for tok in tf:
                df[tok] += 1

        self.bm25_avgdl = max(sum(self.bm25_dl) / n_docs, 1.0)
        for tok, freq in df.items():
            self.bm25_idf[tok] = math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))

    def _score_bm25(
        self,
        q_tokens: list[str],
        grade: int | None = None,
        chuong_q: str = "",
        bai_q: str = "",
        k1: float = 1.5,
        b: float = 0.75,
    ) -> dict[int, float]:
        """Tính điểm Okapi BM25 trên các chunks thỏa bộ lọc lớp/chương/bài."""
        scores: dict[int, float] = {}
        if not q_tokens or not self.chunks:
            return scores
        unique_q = list(dict.fromkeys(q_tokens))
        for idx, c in enumerate(self.chunks):
            c_lop = int(c.get("lop") or c.get("grade") or 0)
            if grade is not None and c_lop != int(grade):
                continue
            if chuong_q and chuong_q not in str(c.get("chuong") or "").lower():
                continue
            if bai_q and bai_q not in str(c.get("bai") or c.get("title") or "").lower():
                continue

            tf_map = self.bm25_tf[idx]
            dl = self.bm25_dl[idx]
            denom_norm = k1 * (1.0 - b + b * dl / self.bm25_avgdl)
            s = 0.0
            for tok in unique_q:
                f = tf_map.get(tok, 0)
                if f > 0:
                    idf = self.bm25_idf.get(tok, 0.0)
                    s += idf * (f * (k1 + 1.0)) / (f + denom_norm)
            if s > 0.0:
                scores[idx] = s
        return scores

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        grade: int | None = None,
        chuong: str | None = None,
        bai: str | None = None,
        alpha: float = 0.55,
    ) -> list[dict[str, Any]]:
        """Truy xuất lai 2 luồng (ChromaDB Dense + Okapi BM25 + Mở rộng danh pháp Việt-IUPAC + RRF)."""
        expanded_query = self.expand_chemistry_query(query)
        q_bm25_tokens = self._tokenize_bm25(expanded_query)
        q_title_set = set(q_bm25_tokens)
        chuong_q = chuong.strip().lower() if chuong else ""
        bai_q = bai.strip().lower() if bai else ""

        if self.collection is not None and self.embedder is not None:
            q_vec = self.embedder.encode([expanded_query], normalize_embeddings=True)[0].tolist()

            conditions: list[dict[str, Any]] = []
            if grade is not None:
                conditions.append({"lop": int(grade)})
            if chuong and chuong.strip():
                conditions.append({"chuong": chuong.strip()})
            if bai and bai.strip():
                conditions.append({"bai": bai.strip()})

            where_filter: dict[str, Any] | None = None
            if len(conditions) == 1:
                where_filter = conditions[0]
            elif len(conditions) > 1:
                where_filter = {"$and": conditions}

            n_fetch = max(top_k * 16, 80)
            res = self.collection.query(
                query_embeddings=[q_vec],
                n_results=n_fetch,
                where=where_filter,
                include=["documents", "metadatas", "distances"],
            )

            docs = (res.get("documents") or [[]])[0]
            if not docs and (chuong or bai):
                fallback_where = {"lop": int(grade)} if grade is not None else None
                res = self.collection.query(
                    query_embeddings=[q_vec],
                    n_results=80,
                    where=fallback_where,
                    include=["documents", "metadatas", "distances"],
                )
                docs = (res.get("documents") or [[]])[0]

            ids = (res.get("ids") or [[]])[0]
            metas = (res.get("metadatas") or [[]])[0]
            dists = (res.get("distances") or [[]])[0]

            # Luồng 1: Dense candidates từ ChromaDB
            dense_sim_by_idx: dict[int, float] = {}
            dense_rank_by_idx: dict[int, int] = {}
            extra_items: dict[str, tuple[str, dict[str, Any], float, int]] = {}

            for r_pos, (cid, doc, meta, dist) in enumerate(zip(ids, docs, metas, dists), start=1):
                m_chuong = str(meta.get("chuong") or "")
                m_bai = str(meta.get("bai") or meta.get("title") or "")
                if chuong_q and chuong_q not in m_chuong.lower():
                    continue
                if bai_q and bai_q not in m_bai.lower():
                    continue
                sem_sim = max(0.0, 1.0 - float(dist))
                c_idx = self.chunk_by_id.get(str(cid))
                if c_idx is not None:
                    dense_sim_by_idx[c_idx] = sem_sim
                    dense_rank_by_idx[c_idx] = r_pos
                else:
                    extra_items[str(cid)] = (doc, meta, sem_sim, r_pos)

            # Luồng 2: Lexical candidates từ Okapi BM25 toàn cục (có lọc lớp/chương/bài)
            bm25_raw = self._score_bm25(q_bm25_tokens, grade=grade, chuong_q=chuong_q, bai_q=bai_q)
            bm25_sorted = sorted(bm25_raw.items(), key=lambda x: x[1], reverse=True)[:n_fetch]
            max_bm25 = bm25_sorted[0][1] if bm25_sorted else 1.0
            bm25_rank_by_idx = {idx: pos for pos, (idx, _) in enumerate(bm25_sorted, start=1)}

            # Hợp nhất 2 luồng ứng viên (Hybrid Score + Reciprocal Rank Fusion + Quality Filter)
            candidate_indices = set(dense_sim_by_idx.keys()) | {idx for idx, _ in bm25_sorted}
            scored_items: list[tuple[float, dict[str, Any]]] = []

            for c_idx in candidate_indices:
                chunk = self.chunks[c_idx]
                sem_sim = dense_sim_by_idx.get(c_idx, 0.0)
                bm25_norm = bm25_raw.get(c_idx, 0.0) / max(max_bm25, 1e-9)

                # Điểm khớp tiêu đề bài/chương (weighted by IDF)
                t_overlap = q_title_set & self.title_tokens[c_idx]
                title_idf_sum = sum(self.bm25_idf.get(t, 0.0) for t in t_overlap)
                q_idf_total = max(sum(self.bm25_idf.get(t, 0.0) for t in q_title_set), 1e-6)
                title_score = min(1.0, title_idf_sum / (0.5 * q_idf_total))

                rrf = 0.0
                if c_idx in dense_rank_by_idx:
                    rrf += 1.0 / (60.0 + dense_rank_by_idx[c_idx])
                if c_idx in bm25_rank_by_idx:
                    rrf += 1.0 / (60.0 + bm25_rank_by_idx[c_idx])

                hybrid = alpha * sem_sim + (1.0 - alpha) * (0.82 * bm25_norm + 0.18 * title_score) + 2.5 * rrf
                final_score = hybrid * self.chunk_quality[c_idx]

                item = dict(chunk)
                item["id"] = str(chunk.get("id") or f"chunk_{c_idx}")
                item["score"] = round(final_score, 4)
                scored_items.append((final_score, item))

            for cid, (doc, meta, sem_sim, r_pos) in extra_items.items():
                rrf = 1.0 / (60.0 + r_pos)
                final_score = alpha * sem_sim + 2.5 * rrf
                item = dict(meta)
                item["id"] = cid
                item["text"] = doc
                item["score"] = round(final_score, 4)
                scored_items.append((final_score, item))

            scored_items.sort(key=lambda x: x[0], reverse=True)

            # Đa dạng hóa nguồn ngữ cảnh (tránh 3-5 câu trắc nghiệm trùng chủ đề chiếm hết top_k)
            diversified: list[tuple[float, dict[str, Any]]] = []
            seen_topic_counts: dict[tuple[int, str, str], int] = {}
            for raw_s, it in scored_items:
                t_key = (
                    int(it.get("lop") or it.get("grade") or 0),
                    str(it.get("bai") or it.get("title") or ""),
                    str(it.get("dang_cau_hoi") or ""),
                )
                cnt = seen_topic_counts.get(t_key, 0)
                seen_topic_counts[t_key] = cnt + 1
                if cnt > 0 and t_key[2] == "Trắc nghiệm":
                    adj_s = raw_s * (0.68 ** cnt)
                else:
                    adj_s = raw_s
                it_copy = dict(it)
                it_copy["score"] = round(adj_s, 4)
                diversified.append((adj_s, it_copy))

            diversified.sort(key=lambda x: x[0], reverse=True)
            return [it for _, it in diversified[:top_k]]

        # Fallback NumPy nếu chưa build ChromaDB
        q_tokens = self._tokenize(expanded_query)
        if self.vocab_data is not None:
            q_vec_np = vectorize_query_tfidf(expanded_query, self.vocab_data)
        else:
            resp = self.client.models.embed_content(model=EMBED_MODEL, contents=expanded_query)
            q_vec_np = np.asarray(resp.embeddings[0].values, dtype=np.float32)
            q_norm = np.linalg.norm(q_vec_np)
            if q_norm > 0:
                q_vec_np = q_vec_np / q_norm

        sem_scores = self.embeddings @ q_vec_np
        scored: list[tuple[float, int]] = []
        for idx, chunk in enumerate(self.chunks):
            if grade is not None and int(chunk.get("grade") or chunk.get("lop") or 0) != int(grade):
                continue
            if chuong and chuong.strip().lower() not in str(chunk.get("chuong") or "").lower():
                continue
            if bai and bai.strip().lower() not in str(chunk.get("bai") or chunk.get("title") or "").lower():
                continue
            c_tokens = self._tokenize(chunk["text"])
            kw_score = len(q_tokens & c_tokens) / max(len(q_tokens), 1)
            score = (alpha * float(sem_scores[idx]) + (1.0 - alpha) * kw_score) * self.chunk_quality[idx]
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
        rel_path = BASE_DIR / image_source
        if rel_path.exists():
            return Image.open(rel_path).convert("RGB")

        match = re.search(r"/d/([^/]+)|[?&]id=([^&]+)", image_source)
        if match:
            file_id = match.group(1) or match.group(2)
            pre_dl = IMAGES_DIR / f"{file_id}.png"
            if pre_dl.exists():
                return Image.open(pre_dl).convert("RGB")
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
        chuong: str | None = None,
        bai: str | None = None,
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

        contexts = self.retrieve(retrieval_query, top_k=top_k, grade=grade, chuong=chuong, bai=bai)
        context_block = "\n\n---\n\n".join(
            f"[Nguồn {i + 1} | Lớp {c['grade']} | {c['book']} | {c['title']} | {c.get('trang') or 'Trang 1'}]\n{c['text']}"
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
                "- Với câu hỏi Hóa học: diễn đạt mượt mà, chính xác, dễ hiểu dựa trên NGỮ CẢNH SÁCH GIÁO KHOA bên dưới; "
                "BẮT BUỘC đính kèm trích dẫn rõ **Tên sách, Tên bài học và Số trang** (ví dụ: *Theo SGK Hóa học 10 Cánh diều — Bài 10: Liên kết ion, Trang 55*) để học sinh đối chiếu.\n"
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
        question_type: str = "Trắc nghiệm lý thuyết",
    ) -> list[dict[str, Any]]:
        """Sinh bộ câu hỏi trắc nghiệm ôn tập mới bằng RAG + Gemini đúng bài, đúng dạng, đúng mức độ."""
        query = f"Lớp {grade} {topic or 'Hóa học'} {question_type} lý thuyết trọng tâm"
        contexts = self.retrieve(query, top_k=5, grade=grade, bai=topic if topic else None)
        if not contexts and topic:
            contexts = self.retrieve(query, top_k=5, grade=grade)
        context_block = "\n\n---\n\n".join(
            f"[Nguồn | Lớp {c['grade']} | {c['book']} | {c['title']} | {c.get('trang') or 'Trang 1'}]\n{c['text']}"
            for c in contexts
        )
        num_questions = max(1, min(5, int(num_questions)))
        prompt = (
            f"Bạn là giáo viên Hóa học. Dựa CHẶT CHẼ vào NGỮ CẢNH SÁCH GIÁO KHOA bên dưới, hãy tạo {num_questions} câu hỏi ôn tập "
            f"cho Lớp {grade}, bài/chủ đề '{topic or 'Tổng hợp'}', dạng câu hỏi '{question_type}', mức độ '{difficulty}'.\n"
            "Yêu cầu:\n"
            f"- Phải bám sát đúng bài '{topic or 'Hóa học'}', đúng dạng '{question_type}' và đúng mức độ nhận thức '{difficulty}'.\n"
            "- Mỗi câu có đúng 4 phương án A, B, C, D rõ ràng và chỉ 1 đáp án đúng duy nhất.\n"
            "- Đáp án và giải thích phải chính xác 100% theo SGK, ghi rõ tên sách, bài học và số trang lấy từ ngữ cảnh.\n"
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
                            "topic": topic or (contexts[0]["title"] if contexts else "Tổng hợp"),
                            "question_type": question_type,
                            "difficulty": difficulty,
                            "source_book": str(it.get("source_book") or (contexts[0]["book"] if contexts else f"SGK Hóa học {grade}")),
                            "source_page": str(it.get("source_page") or (contexts[0].get("trang") if contexts else "Trang 1") or "Trang 1"),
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

    eval_dir = PROJECT_ROOT / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    out_csv = eval_dir / "eval_results.csv"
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
