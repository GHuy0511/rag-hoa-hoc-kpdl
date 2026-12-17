"""Đánh giá định lượng pipeline truy hồi RAG bằng Hit Rate@5 và MRR trên bộ 60 truy vấn kiểm thử.

Cách chạy:
    python app/evaluate_retrieval.py --tag baseline
    python app/evaluate_retrieval.py --tag optimized --compare baseline
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
APP_DIR = PROJECT_ROOT / "web" / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from rag_chemistry import CHUNKS_STRUCTURED_JSONL, ChemistryRAG

BENCHMARK_PATH = EVAL_DIR / "retrieval_benchmark_60.jsonl"


def build_chunk_id_lookup() -> tuple[dict[tuple[int, str, str], str], dict[str, dict[str, Any]]]:
    lookup: dict[tuple[int, str, str], str] = {}
    by_id: dict[str, dict[str, Any]] = {}
    with CHUNKS_STRUCTURED_JSONL.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            cid = str(row["id"])
            key = (int(row["lop"]), str(row.get("bai") or ""), str(row.get("text") or ""))
            lookup[key] = cid
            by_id[cid] = row
    return lookup, by_id


def resolve_chunk_id(item: dict[str, Any], lookup: dict[tuple[int, str, str], str]) -> str:
    if item.get("id"):
        return str(item["id"])
    lop = int(item.get("lop") or item.get("grade") or 0)
    bai = str(item.get("bai") or item.get("title") or "")
    txt = str(item.get("text") or "")
    return lookup.get((lop, bai, txt), "")


def evaluate_mode(
    rag: ChemistryRAG,
    queries: list[dict[str, Any]],
    lookup: dict[tuple[int, str, str], str],
    use_grade_filter: bool = False,
    top_k: int = 5,
) -> dict[str, Any]:
    per_query: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for q in queries:
        grade_arg = int(q["grade"]) if use_grade_filter else None
        results = rag.retrieve(q["query"], top_k=top_k, grade=grade_arg)
        retrieved_ids = [resolve_chunk_id(r, lookup) for r in results]
        rel_set = set(q["relevant_ids"])

        first_rank: int | None = None
        for idx, cid in enumerate(retrieved_ids, start=1):
            if cid in rel_set:
                first_rank = idx
                break

        hit_at_1 = 1.0 if (first_rank == 1) else 0.0
        hit_at_3 = 1.0 if (first_rank is not None and first_rank <= 3) else 0.0
        hit_at_5 = 1.0 if (first_rank is not None and first_rank <= 5) else 0.0
        rr = (1.0 / first_rank) if first_rank is not None else 0.0

        per_query.append(
            {
                "id": q["id"],
                "category": q["category"],
                "grade": q["grade"],
                "query": q["query"],
                "first_rank": first_rank,
                "hit@1": hit_at_1,
                "hit@3": hit_at_3,
                "hit@5": hit_at_5,
                "rr": round(rr, 6),
                "retrieved_ids": retrieved_ids,
                "top1_bai": str(results[0].get("bai") or results[0].get("title") or "") if results else "",
                "top1_lop": int(results[0].get("lop") or results[0].get("grade") or 0) if results else 0,
                "top_bais": [f"L{r.get('lop') or r.get('grade')}:{r.get('bai') or r.get('title')}" for r in results],
            }
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    n = len(per_query)

    def agg(items: list[dict[str, Any]]) -> dict[str, Any]:
        m = len(items)
        return {
            "count": m,
            "hit_rate@1": round(sum(x["hit@1"] for x in items) / m, 4),
            "hit_rate@3": round(sum(x["hit@3"] for x in items) / m, 4),
            "hit_rate@5": round(sum(x["hit@5"] for x in items) / m, 4),
            "mrr@5": round(sum(x["rr"] for x in items) / m, 4),
        }

    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_grade: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in per_query:
        by_cat[row["category"]].append(row)
        by_grade[int(row["grade"])].append(row)

    return {
        "overall": agg(per_query),
        "avg_latency_ms": round(elapsed_ms / max(n, 1), 2),
        "by_category": {k: agg(v) for k, v in sorted(by_cat.items())},
        "by_grade": {str(k): agg(v) for k, v in sorted(by_grade.items())},
        "details": per_query,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", type=str, default="baseline")
    parser.add_argument("--compare", type=str, default=None)
    args = parser.parse_args()

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    queries = [json.loads(line) for line in BENCHMARK_PATH.open("r", encoding="utf-8") if line.strip()]
    lookup, by_id = build_chunk_id_lookup()

    rag = ChemistryRAG(client=None)  # type: ignore[arg-type]

    unfiltered = evaluate_mode(rag, queries, lookup, use_grade_filter=False, top_k=5)
    grade_filtered = evaluate_mode(rag, queries, lookup, use_grade_filter=True, top_k=5)

    report = {
        "tag": args.tag,
        "num_queries": len(queries),
        "unfiltered_global": unfiltered,
        "grade_filtered": grade_filtered,
    }
    out_json = EVAL_DIR / f"eval_{args.tag}.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    u_ov = unfiltered["overall"]
    g_ov = grade_filtered["overall"]
    print(f"=== KẾT QUẢ ĐÁNH GIÁ TRUY HỒI [{args.tag.upper()}] (N={len(queries)}) ===")
    print(
        f"1. Toàn cục (Không lọc lớp): Hit@1={u_ov['hit_rate@1']:.2%} | Hit@3={u_ov['hit_rate@3']:.2%} | "
        f"Hit Rate@5={u_ov['hit_rate@5']:.2%} | MRR={u_ov['mrr@5']:.4f} | Latency={unfiltered['avg_latency_ms']} ms/query"
    )
    print(
        f"2. Có bộ lọc Lớp (grade)   : Hit@1={g_ov['hit_rate@1']:.2%} | Hit@3={g_ov['hit_rate@3']:.2%} | "
        f"Hit Rate@5={g_ov['hit_rate@5']:.2%} | MRR={g_ov['mrr@5']:.4f} | Latency={grade_filtered['avg_latency_ms']} ms/query"
    )

    print("\n--- Phân rã theo Nhóm truy vấn (Toàn cục - Không lọc lớp) ---")
    for cat, m in unfiltered["by_category"].items():
        print(f"  {cat:<26}: Hit Rate@5={m['hit_rate@5']:.2%} | MRR={m['mrr@5']:.4f} (n={m['count']})")

    misses = [d for d in unfiltered["details"] if d["first_rank"] is None]
    low_ranks = [d for d in unfiltered["details"] if d["first_rank"] is not None and d["first_rank"] > 1]
    print(f"\n--- Truy vấn trượt Top-5 toàn cục ({len(misses)} câu) ---")
    for d in misses:
        q_obj = next(q for q in queries if q["id"] == d["id"])
        gt_sample = by_id[q_obj["relevant_ids"][0]]
        print(
            f"  [{d['id']} | L{d['grade']} | {d['category']}] {d['query']}\n"
            f"     -> Kỳ vọng : L{gt_sample['lop']} - {gt_sample['bai']}\n"
            f"     -> Top-3 lấy: {d['top_bais'][:3]}"
        )

    print(f"\n--- Truy vấn đúng trong Top-5 nhưng chưa đạt Top-1 ({len(low_ranks)} câu) ---")
    for d in low_ranks:
        print(f"  [{d['id']} | rank={d['first_rank']} | {d['category']}] {d['query']} -> Top1={d['top_bais'][0]}")

    if args.compare:
        prev_path = EVAL_DIR / f"eval_{args.compare}.json"
        if prev_path.exists():
            prev = json.loads(prev_path.read_text(encoding="utf-8"))
            pu = prev["unfiltered_global"]["overall"]
            pg = prev["grade_filtered"]["overall"]
            print(f"\n=== SO SÁNH {args.compare.upper()} -> {args.tag.upper()} ===")
            print(
                f"Toàn cục Hit Rate@5 : {pu['hit_rate@5']:.2%} -> {u_ov['hit_rate@5']:.2%} "
                f"({(u_ov['hit_rate@5'] - pu['hit_rate@5']) * 100:+.2f} điểm %)"
            )
            print(
                f"Toàn cục MRR        : {pu['mrr@5']:.4f} -> {u_ov['mrr@5']:.4f} "
                f"({u_ov['mrr@5'] - pu['mrr@5']:+.4f})"
            )
            print(
                f"Có lọc lớp Hit Rate@5: {pg['hit_rate@5']:.2%} -> {g_ov['hit_rate@5']:.2%} "
                f"({(g_ov['hit_rate@5'] - pg['hit_rate@5']) * 100:+.2f} điểm %)"
            )
            print(
                f"Có lọc lớp MRR      : {pg['mrr@5']:.4f} -> {g_ov['mrr@5']:.4f} "
                f"({g_ov['mrr@5'] - pg['mrr@5']:+.4f})"
            )

            # Xuất bảng CSV đối chiếu từng câu
            prev_map = {d["id"]: d for d in prev["unfiltered_global"]["details"]}
            comp_rows = []
            for d in unfiltered["details"]:
                pd_row = prev_map.get(d["id"], {})
                comp_rows.append(
                    {
                        "query_id": d["id"],
                        "grade": d["grade"],
                        "category": d["category"],
                        "query": d["query"],
                        f"rank_{args.compare}": pd_row.get("first_rank"),
                        f"rank_{args.tag}": d["first_rank"],
                        f"hit5_{args.compare}": pd_row.get("hit@5"),
                        f"hit5_{args.tag}": d["hit@5"],
                        f"rr_{args.compare}": pd_row.get("rr"),
                        f"rr_{args.tag}": d["rr"],
                        f"top1_{args.compare}": pd_row.get("top1_bai"),
                        f"top1_{args.tag}": d["top1_bai"],
                    }
                )
            csv_out = EVAL_DIR / "retrieval_eval_comparison.csv"
            pd.DataFrame(comp_rows).to_csv(csv_out, index=False, encoding="utf-8-sig")
            print(f"Đã xuất bảng đối chiếu chi tiết 60 câu tại: {csv_out}")


if __name__ == "__main__":
    main()
