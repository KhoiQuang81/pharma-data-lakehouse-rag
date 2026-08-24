"""
BƯỚC 5: So sánh với RAG-Anything (LightRAG/MinerU pipeline)
Đánh giá trên cùng tập test.jsonl

Yêu cầu:
  pip install rag-anything lightrag-hku

Chạy:
  python step5_rag_anything.py --action index    # index PDF
  python step5_rag_anything.py --action evaluate # đánh giá
"""

import argparse
import json
import os
import time
import math
import numpy as np
from pathlib import Path

# ── Cấu hình ──────────────────────────────────────────────
DATA_DIR       = Path("data")
PDF_FILES      = sorted([str(p) for p in DATA_DIR.glob("*.pdf")])
TEST_FILE      = "data/test.jsonl"
RAG_WORK_DIR   = "./rag_anything_workdir"
TOP_K          = 5
# ──────────────────────────────────────────────────────────


def action_index():
    """Index PDF vào RAG-Anything."""
    try:
        from rag_anything import RAGAnything
    except ImportError:
        print("❌ Chưa cài: pip install rag-anything")
        return

    os.makedirs(RAG_WORK_DIR, exist_ok=True)
    rag = RAGAnything(working_dir=RAG_WORK_DIR)

    for pdf_path in PDF_FILES:
        if not os.path.exists(pdf_path):
            print(f"⚠️  Không tìm thấy: {pdf_path}")
            continue
        print(f"⏳ Index: {pdf_path}")
        t0 = time.time()
        rag.insert_file(pdf_path)
        elapsed = time.time() - t0
        print(f"   ✅ Xong ({elapsed/60:.1f} phút)")

    print(f"\n✅ Index xong! Working dir: {RAG_WORK_DIR}")


def action_evaluate():
    """Đánh giá RAG-Anything trên tập test."""
    try:
        from rag_anything import RAGAnything
    except ImportError:
        print("❌ Chưa cài: pip install rag-anything")
        return

    if not os.path.exists(RAG_WORK_DIR):
        print("❌ Chưa index. Chạy: python step5_rag_anything.py --action index")
        return

    rag = RAGAnything(working_dir=RAG_WORK_DIR)

    test_items = []
    with open(TEST_FILE, encoding="utf-8") as f:
        for line in f:
            test_items.append(json.loads(line))
    print(f"📋 Test set: {len(test_items)} cặp")

    recalls, latencies = [], []

    print("🔍 Truy vấn RAG-Anything...")
    for item in test_items[:200]:  # giới hạn 200 câu để không chạy quá lâu
        query = item["query"]
        gt    = item["image_name"]

        t0 = time.perf_counter()
        result = rag.query(query, mode="hybrid", top_k=TOP_K)
        latency_ms = (time.perf_counter() - t0) * 1000

        # RAG-Anything trả về text chunk, không phải tên ảnh
        # → đánh giá bằng cách kiểm tra tên thuốc trong kết quả
        drug_name = item.get("drug", "").lower()
        result_text = str(result).lower()
        hit = 1.0 if drug_name in result_text else 0.0

        recalls.append(hit)
        latencies.append(latency_ms)

    metrics = {
        f"Recall@{TOP_K} (proxy)": round(np.mean(recalls) * 100, 2),
        "Latency_p50_ms":          round(np.percentile(latencies, 50), 1),
        "Latency_p95_ms":          round(np.percentile(latencies, 95), 1),
        "n_evaluated":             len(recalls),
        "note": "Recall tính theo có/không tên thuốc xuất hiện trong kết quả (proxy metric vì RAG-Anything trả text, không trả page ID)"
    }

    print("\n" + "="*50)
    print("📈 KẾT QUẢ RAG-Anything")
    print("="*50)
    for k, v in metrics.items():
        print(f"  {k:30s}: {v}")
    print("="*50)

    out = "data/eval_results_rag_anything.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"\n💾 Lưu: {out}")


def print_comparison():
    """In bảng so sánh 3 model."""
    files = {
        "ColPali Fine-tuned": "data/eval_results_finetuned.json",
        "ColPali Baseline":   "data/eval_results_baseline.json",
        "RAG-Anything":       "data/eval_results_rag_anything.json",
    }

    print("\n" + "="*70)
    print("📊 BẢNG SO SÁNH CUỐI CÙNG")
    print("="*70)
    header = f"{'Model':25s}  {'Recall@5':>10s}  {'nDCG@5':>10s}  {'Latency P50':>12s}"
    print(header)
    print("-"*70)

    for name, path in files.items():
        if not os.path.exists(path):
            print(f"  {name:25s}  (chưa có kết quả)")
            continue
        with open(path) as f:
            d = json.load(f)
        r5 = d.get("Recall@5", d.get("Recall@5 (proxy)", "N/A"))
        n5 = d.get("nDCG@5", "N/A")
        p50 = d.get("Latency_p50_ms", "N/A")
        print(f"  {name:25s}  {str(r5):>10s}  {str(n5):>10s}  {str(p50):>12s}")

    print("="*70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--action", choices=["index", "evaluate", "compare"],
                        default="compare")
    args = parser.parse_args()

    if args.action == "index":
        action_index()
    elif args.action == "evaluate":
        action_evaluate()
    else:
        print_comparison()
