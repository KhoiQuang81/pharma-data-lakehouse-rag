"""
BƯỚC 4: Index ảnh vào Qdrant + Đánh giá Recall@5, nDCG@5
Chạy local sau khi tải model fine-tune về.

Cấu trúc:
  step4_index_and_evaluate.py --model finetuned   → index + eval model fine-tune
  step4_index_and_evaluate.py --model baseline    → index + eval ColPali gốc

Yêu cầu: Qdrant đang chạy (docker run -p 6333:6333 qdrant/qdrant)
"""

import argparse
import json
import time
import math
import os
import torch
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct,
    SearchRequest, Filter, FieldCondition, MatchValue,
)
from colpali_engine.models import ColPali, ColPaliProcessor

# ── Cấu hình ──────────────────────────────────────────────
IMAGE_DIR    = Path("data/page_images")
TEST_FILE    = "data/test.jsonl"
FINETUNED_MODEL = "models/colpali-duocthu-finetuned"   # tải từ Colab về
BASELINE_MODEL  = "vidore/colpali-v1.2"
QDRANT_URL   = "http://localhost:6333"
BATCH_SIZE   = 8
TOP_K        = 5
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"
# ──────────────────────────────────────────────────────────


def load_model(model_name: str):
    print(f"⏳ Load model: {model_name}")
    model = ColPali.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
        device_map=DEVICE,
    )
    processor = ColPaliProcessor.from_pretrained(model_name)
    model.eval()
    print(f"✅ Model loaded trên {DEVICE}")
    return model, processor


def embed_images_batch(model, processor, image_paths: list[str]) -> np.ndarray:
    """Embed list ảnh → numpy array (N, D)."""
    all_embeddings = []
    for i in range(0, len(image_paths), BATCH_SIZE):
        batch_paths = image_paths[i:i+BATCH_SIZE]
        images = [Image.open(p).convert("RGB") for p in batch_paths]
        with torch.no_grad():
            inputs = processor.process_images(images).to(DEVICE)
            outputs = model(**inputs)
            # Multi-vector ColPali: mean pool patches
            emb = outputs.last_hidden_state.mean(dim=1)  # (B, D)
            emb = torch.nn.functional.normalize(emb, dim=-1)
        all_embeddings.append(emb.cpu().float().numpy())
    return np.concatenate(all_embeddings, axis=0)


def embed_queries_batch(model, processor, queries: list[str]) -> np.ndarray:
    """Embed list queries → numpy array (N, D)."""
    all_embeddings = []
    for i in range(0, len(queries), BATCH_SIZE):
        batch_q = queries[i:i+BATCH_SIZE]
        with torch.no_grad():
            inputs = processor.process_queries(batch_q).to(DEVICE)
            outputs = model(**inputs)
            emb = outputs.last_hidden_state[:, 0]  # CLS token
            emb = torch.nn.functional.normalize(emb, dim=-1)
        all_embeddings.append(emb.cpu().float().numpy())
    return np.concatenate(all_embeddings, axis=0)


def get_embedding_dim(model, processor) -> int:
    dummy = Image.new("RGB", (224, 224))
    with torch.no_grad():
        inp = processor.process_images([dummy]).to(DEVICE)
        out = model(**inp)
        return out.last_hidden_state.mean(dim=1).shape[-1]


def index_to_qdrant(model, processor, client: QdrantClient, collection: str):
    """Index tất cả ảnh hợp lệ vào Qdrant."""
    image_paths = sorted(IMAGE_DIR.glob("*.png"))
    if not image_paths:
        raise FileNotFoundError(f"Không có ảnh trong {IMAGE_DIR}")
    print(f"📄 Tổng ảnh cần index: {len(image_paths)}")

    # Tạo collection
    dim = get_embedding_dim(model, processor)
    client.recreate_collection(
        collection_name=collection,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )
    print(f"✅ Collection '{collection}' (dim={dim}) sẵn sàng")

    # Embed + upload theo batch
    points = []
    print("⏳ Embedding & indexing...")
    embeddings = embed_images_batch(model, processor, [str(p) for p in image_paths])

    for idx, (path, emb) in enumerate(tqdm(zip(image_paths, embeddings), total=len(image_paths))):
        points.append(PointStruct(
            id=idx,
            vector=emb.tolist(),
            payload={
                "image_name": path.name,
                "image_path": str(path),
            },
        ))

    # Upload theo batch 100
    for i in range(0, len(points), 100):
        client.upsert(collection_name=collection, points=points[i:i+100])

    print(f"✅ Index xong: {len(points)} ảnh")


def compute_recall_at_k(retrieved: list, relevant: str, k: int) -> float:
    return 1.0 if relevant in retrieved[:k] else 0.0


def compute_ndcg_at_k(retrieved: list, relevant: str, k: int) -> float:
    for rank, item in enumerate(retrieved[:k], start=1):
        if item == relevant:
            return 1.0 / math.log2(rank + 1)
    return 0.0


def evaluate(model, processor, client: QdrantClient, collection: str):
    """Đánh giá Recall@K và nDCG@K trên tập test."""
    test_items = []
    with open(TEST_FILE, encoding="utf-8") as f:
        for line in f:
            test_items.append(json.loads(line))
    print(f"📋 Test set: {len(test_items)} cặp")

    queries   = [item["query"] for item in test_items]
    gt_images = [item["image_name"] for item in test_items]

    print("⏳ Embedding queries...")
    query_embs = embed_queries_batch(model, processor, queries)

    recalls, ndcgs, latencies = [], [], []

    print("🔍 Tìm kiếm & tính metrics...")
    for q_emb, gt_img in tqdm(zip(query_embs, gt_images), total=len(test_items)):
        t0 = time.perf_counter()
        results = client.search(
            collection_name=collection,
            query_vector=q_emb.tolist(),
            limit=TOP_K,
        )
        latency_ms = (time.perf_counter() - t0) * 1000

        retrieved = [r.payload["image_name"] for r in results]
        recalls.append(compute_recall_at_k(retrieved, gt_img, TOP_K))
        ndcgs.append(compute_ndcg_at_k(retrieved, gt_img, TOP_K))
        latencies.append(latency_ms)

    metrics = {
        f"Recall@{TOP_K}": round(np.mean(recalls) * 100, 2),
        f"nDCG@{TOP_K}":   round(np.mean(ndcgs)   * 100, 2),
        "Latency_p50_ms":  round(np.percentile(latencies, 50), 1),
        "Latency_p95_ms":  round(np.percentile(latencies, 95), 1),
    }
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["finetuned", "baseline"], default="finetuned",
                        help="finetuned = model sau fine-tune | baseline = vidore/colpali-v1.2")
    parser.add_argument("--skip-index", action="store_true",
                        help="Bỏ qua bước index (đã index rồi)")
    args = parser.parse_args()

    model_name = FINETUNED_MODEL if args.model == "finetuned" else BASELINE_MODEL
    collection = f"duocthu_{args.model}"

    model, processor = load_model(model_name)
    client = QdrantClient(url=QDRANT_URL)

    if not args.skip_index:
        index_to_qdrant(model, processor, client, collection)
    else:
        print(f"⏩ Bỏ qua index, dùng collection '{collection}'")

    print("\n📊 Đánh giá...")
    metrics = evaluate(model, processor, client, collection)

    print("\n" + "="*50)
    print(f"📈 KẾT QUẢ ({args.model.upper()})")
    print("="*50)
    for k, v in metrics.items():
        unit = "%" if "%" not in k else ""
        print(f"  {k:20s}: {v}")
    print("="*50)

    # Lưu kết quả
    results_file = f"data/eval_results_{args.model}.json"
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump({"model": model_name, "collection": collection, **metrics}, f, indent=2)
    print(f"\n💾 Lưu kết quả: {results_file}")


if __name__ == "__main__":
    main()
