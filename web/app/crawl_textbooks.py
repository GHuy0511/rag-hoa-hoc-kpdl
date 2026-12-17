"""Thu thập lý thuyết SGK Hóa học / KHTN lớp 6-12 (Cánh Diều & Chân Trời Sáng Tạo) từ VietJack."""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from bs4 import BeautifulSoup, NavigableString, Tag

BOOKS = [
    {
        "grade": 6,
        "subject": "Khoa học tự nhiên",
        "book": "SGK Khoa học tự nhiên 6 Cánh diều",
        "slug": "lop_06_khtn_canh_dieu",
        "index_url": "https://vietjack.com/khoa-hoc-tu-nhien-6-cd/ly-thuyet-khoa-hoc-tu-nhien-lop-6.jsp",
    },
    {
        "grade": 7,
        "subject": "Khoa học tự nhiên",
        "book": "SGK Khoa học tự nhiên 7 Cánh diều",
        "slug": "lop_07_khtn_canh_dieu",
        "index_url": "https://vietjack.com/khoa-hoc-tu-nhien-7-cd/ly-thuyet-khoa-hoc-tu-nhien-lop-7-canh-dieu.jsp",
    },
    {
        "grade": 8,
        "subject": "Khoa học tự nhiên",
        "book": "SGK Khoa học tự nhiên 8 Cánh diều",
        "slug": "lop_08_khtn_canh_dieu",
        "index_url": "https://vietjack.com/khoa-hoc-tu-nhien-8-cd/ly-thuyet-khoa-hoc-tu-nhien-lop-8.jsp",
    },
    {
        "grade": 9,
        "subject": "Khoa học tự nhiên",
        "book": "SGK Khoa học tự nhiên 9 Cánh diều",
        "slug": "lop_09_khtn_canh_dieu",
        "index_url": "https://vietjack.com/khoa-hoc-tu-nhien-9-cd/ly-thuyet-khoa-hoc-tu-nhien-lop-9.jsp",
    },
    {
        "grade": 10,
        "subject": "Hóa học",
        "book": "SGK Hóa học 10 Cánh diều",
        "slug": "lop_10_hoa_canh_dieu",
        "index_url": "https://vietjack.com/hoa-hoc-10-cd/ly-thuyet-hoa-hoc-lop-10-canh-dieu.jsp",
    },
    {
        "grade": 11,
        "subject": "Hóa học",
        "book": "SGK Hóa học 11 Cánh diều",
        "slug": "lop_11_hoa_canh_dieu",
        "index_url": "https://vietjack.com/hoa-hoc-11-cd/ly-thuyet-hoa-hoc-lop-11.jsp",
    },
    {
        "grade": 11,
        "subject": "Hóa học",
        "book": "SGK Hóa học 11 Chân trời sáng tạo",
        "slug": "lop_11_hoa_chan_troi_sang_tao",
        "index_url": "https://vietjack.com/hoa-hoc-11-ct/ly-thuyet-hoa-hoc-lop-11.jsp",
    },
    {
        "grade": 12,
        "subject": "Hóa học",
        "book": "SGK Hóa học 12 Cánh diều",
        "slug": "lop_12_hoa_canh_dieu",
        "index_url": "https://vietjack.com/hoa-hoc-12-cd/ly-thuyet-hoa-hoc-lop-12.jsp",
    },
    {
        "grade": 12,
        "subject": "Hóa học",
        "book": "SGK Hóa học 12 Chân trời sáng tạo",
        "slug": "lop_12_hoa_chan_troi_sang_tao",
        "index_url": "https://vietjack.com/hoa-hoc-12-ct/ly-thuyet-hoa-hoc-lop-12.jsp",
    },
]

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
}

NOISE_PREFIXES = (
    "HOT",
    "NEW",
    "Trang trước",
    "Trang sau",
    "Quảng cáo",
    "(199k)",
    "Xem thêm",
    "TẢI NGAY",
    "Học online",
    "Công cụ tạo",
    "Với tóm tắt lý thuyết",
)


def fetch_html(url: str, timeout: int = 20) -> str:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def extract_lesson_links(index_url: str) -> list[str]:
    html = fetch_html(index_url)
    soup = BeautifulSoup(html, "html.parser")
    prefix_dir = index_url.rsplit("/", 1)[0].rsplit("/", 1)[-1]
    urls: list[str] = []
    seen: set[str] = set()
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if "ly-thuyet-bai-" not in href:
            continue
        full_url = urllib.parse.urljoin(index_url, href)
        if prefix_dir not in full_url:
            continue
        if full_url not in seen:
            seen.add(full_url)
            urls.append(full_url)
    return urls


def clean_inline_text(el: Tag) -> str:
    """Trích xuất text trong một block mà không làm gãy <sub>/<sup> của công thức hóa học."""
    parts: list[str] = []
    for child in el.descendants:
        if isinstance(child, NavigableString):
            text = str(child)
            parts.append(text)
    raw = "".join(parts)
    raw = re.sub(r"[ \t\r\n]+", " ", raw).strip()
    return raw


def parse_lesson_page(url: str) -> tuple[str, str]:
    html = fetch_html(url)
    soup = BeautifulSoup(html, "html.parser")
    content_div = soup.select_one("div.content") or soup.body
    if content_div is None:
        return "", ""

    for tag in content_div.select("script, style, ins, iframe, .ads, .quangcao, .nav-bottom, .next-prev"):
        tag.decompose()

    title_tag = content_div.find("h1") or soup.find("h1")
    title = clean_inline_text(title_tag) if title_tag else url.rsplit("/", 1)[-1]

    lines: list[str] = []
    stop_markers = ("Xem thêm tóm tắt lý thuyết", "Xem thêm các tài liệu học tốt", "Bài giảng:", "Săn SALE")
    for el in content_div.find_all(["h1", "h2", "h3", "h4", "p", "li", "tr"]):
        if el.find_parent(["li", "tr"]) is not None and el.name == "p":
            continue
        if el.name == "tr":
            cells = [clean_inline_text(c) for c in el.find_all(["th", "td"])]
            text = " | ".join(c for c in cells if c)
        else:
            text = clean_inline_text(el)
        if not text:
            continue
        if any(m in text for m in stop_markers):
            break
        if any(text.startswith(p) for p in NOISE_PREFIXES):
            continue
        if el.name in ("h1", "h2"):
            lines.append(f"## {text}")
        elif el.name in ("h3", "h4"):
            lines.append(f"### {text}")
        else:
            lines.append(text)

    # Loại bỏ dòng trùng liên tiếp
    deduped: list[str] = []
    for line in lines:
        if not deduped or deduped[-1] != line:
            deduped.append(line)

    return title, "\n".join(deduped)


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent / "data" / "textbooks"
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "sgk_hoa_6_12.jsonl"

    all_records: list[dict] = []
    for book in BOOKS:
        print(f"[*] Đang lấy danh sách bài: {book['book']} ...")
        try:
            lesson_urls = extract_lesson_links(book["index_url"])
        except Exception as exc:
            print(f"    [LỖI] Không đọc được mục lục {book['index_url']}: {exc}")
            continue

        print(f"    Tìm thấy {len(lesson_urls)} bài.")
        book_records: list[dict] = []
        with ThreadPoolExecutor(max_workers=8) as pool:
            future_map = {pool.submit(parse_lesson_page, u): (idx, u) for idx, u in enumerate(lesson_urls)}
            temp_results: dict[int, dict] = {}
            for fut in as_completed(future_map):
                idx, u = future_map[fut]
                try:
                    title, content = fut.result()
                    if len(content) >= 80:
                        temp_results[idx] = {
                            "grade": book["grade"],
                            "subject": book["subject"],
                            "book": book["book"],
                            "title": title,
                            "url": u,
                            "content": content,
                        }
                except Exception as exc:
                    print(f"    [BỎ QUA] {u}: {exc}")

            for idx in sorted(temp_results.keys()):
                book_records.append(temp_results[idx])

        md_path = out_dir / f"{book['slug']}.md"
        with md_path.open("w", encoding="utf-8") as f:
            f.write(f"# {book['book']}\n\n")
            for rec in book_records:
                f.write(f"---\n\n{rec['content']}\n\n")

        print(f"    -> Đã lưu {len(book_records)} bài vào {md_path.name}")
        all_records.extend(book_records)

    with jsonl_path.open("w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"\n[HOÀN TẤT] Tổng cộng {len(all_records)} bài lý thuyết đã lưu tại {jsonl_path}")


if __name__ == "__main__":
    main()
