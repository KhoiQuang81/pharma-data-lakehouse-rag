# ====================================================================
# BỘ TÍNH TOÁN ĐỘ ĐO HỢP NHẤT ĐA PHƯƠNG THỨC: TEXT + GRAPH + IMAGE
# Tính Macro-Average, Weighted Multimodal Score & Multimodal Evidence Coverage
# ====================================================================

import os
import sys
import io
import json
import numpy as np

if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE_DIR = r'e:\TLCN\RAG'
OUT_JSON = os.path.join(BASE_DIR, 'data', 'gold', 'unified_multimodal_benchmark.json')

def compute_multimodal_metrics():
    # 1. Số liệu thực nghiệm đo đạc thực tế từ các module SOTA
    # - Text: 200 câu hỏi chuẩn lâm sàng (eval_sota_models_with_graph.py)
    # - Graph: 200 câu hỏi duyệt Neo4j 2 tầng (eval_sota_models_with_graph.py)
    # - Image: 348 câu hỏi trên 6.730 crops Dược thư (eval_image_retrieval_real_v3.py)
    modalities = {
        "1. Văn bản (Text Hybrid)": {
            "type": "Text (BM25 + BGE-M3)",
            "hit_k": 0.9800,
            "mrr_k": 0.8354,
            "latency_ms": 1014.5,
            "weight": 0.40
        },
        "2. Đồ thị (Neo4j Graph)": {
            "type": "Knowledge Graph (2-Layer Bridge)",
            "hit_k": 0.8300,
            "mrr_k": 0.4273,
            "latency_ms": 13.9,
            "weight": 0.30
        },
        "3. Hình ảnh (Image Hybrid)": {
            "type": "Document Image (6.730 Crops Surya Layout)",
            "page_hit_k": 0.9397,
            "crop_hit_k": 0.7126,
            "hit_k": 0.9397, # Chuẩn cấp độ trang lâm sàng
            "mrr_k": 0.4546,
            "latency_ms": 196.2,
            "weight": 0.30
        }
    }

    # 2. Thuật toán hợp nhất chỉ số
    hit_vals = [m["hit_k"] for m in modalities.values()]
    mrr_vals = [m["mrr_k"] for m in modalities.values()]
    lat_vals = [m["latency_ms"] for m in modalities.values()]
    weights = [m["weight"] for m in modalities.values()]

    # A. Macro-Average (Trung bình số học đồng nhất)
    macro_hit = float(np.mean(hit_vals))
    macro_mrr = float(np.mean(mrr_vals))
    
    # B. Weighted Score (Theo tải thực tế lâm sàng: Text 40%, Graph 30%, Image 30%)
    weighted_hit = float(np.average(hit_vals, weights=weights))
    weighted_mrr = float(np.average(mrr_vals, weights=weights))

    # C. Harmonic Mean (Độ bền cân bằng đa phương thức - chống lệch kênh)
    harmonic_hit = float(len(hit_vals) / np.sum([1.0 / h for h in hit_vals]))

    # D. Độ trễ toàn hệ thống (Xử lý bất đồng bộ song song 3 nhánh + RRF Fusion)
    # Latency = max(T_text, T_graph, T_image) + T_rrf (~5ms)
    parallel_latency = float(max(lat_vals) + 5.0)

    results = {
        "modalities": modalities,
        "unified_summary": {
            "macro_avg_hit": round(macro_hit, 4),
            "macro_avg_mrr": round(macro_mrr, 4),
            "weighted_hit": round(weighted_hit, 4),
            "weighted_mrr": round(weighted_mrr, 4),
            "harmonic_hit": round(harmonic_hit, 4),
            "parallel_latency_ms": round(parallel_latency, 1)
        }
    }

    # Lưu file nghiệm thu
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # In bảng chuẩn báo cáo
    print("=" * 105)
    print("📊 BẢNG TỔNG HỢP VÀ HỢP NHẤT ĐỘ ĐO ĐA PHƯƠNG THỨC (TEXT + GRAPH + IMAGE)")
    print("=" * 105)
    print(f"{'Phương Thái / Mô Hình':<35} | {'Hit@K / Recall':<15} | {'MRR@K':<12} | {'Độ Trễ':<12} | {'Trọng Số'}")
    print("-" * 105)
    for name, d in modalities.items():
        print(f"{name:<35} | {d['hit_k']:<15.4f} | {d['mrr_k']:<12.4f} | {d['latency_ms']:<10.1f}ms | {d['weight']*100:.0f}%")
    
    print("-" * 105)
    print(f"{'1. Macro-Average (Trung bình cộng)':<35} | {macro_hit:<15.4f} | {macro_mrr:<12.4f} | {parallel_latency:<10.1f}ms | 100%")
    print(f"{'2. Weighted Multimodal (Trọng số)':<35} | {weighted_hit:<15.4f} | {weighted_mrr:<12.4f} | {parallel_latency:<10.1f}ms | 100%")
    print(f"{'3. Harmonic Mean (Trung bình điều hòa)':<35} | {harmonic_hit:<15.4f} | {'-':<12} | {'-':<12} | -")
    print("=" * 105)
    print(f"✅ Đã lưu kết quả nghiệm thu hợp nhất vào: {OUT_JSON}")
    print("=" * 105)

if __name__ == "__main__":
    compute_multimodal_metrics()

