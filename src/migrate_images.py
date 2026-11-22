import os
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, MultiVectorConfig
from tqdm import tqdm

LOCAL_PATH = r"E:\TLCN\RAG\data\gold\qdrant_image_db"
LOCAL_COLLECTION = "medical_images"
DOCKER_URL = "http://localhost:6333"
DOCKER_COLLECTION = "medical_images_colpali"

print("1. Dang ket noi voi 2 DB...")
local_client = QdrantClient(path=LOCAL_PATH)
docker_client = QdrantClient(url=DOCKER_URL)

# Tao lai collection ben Docker neu chua co
collections = [col.name for col in docker_client.get_collections().collections]
if DOCKER_COLLECTION not in collections:
    # Thu lay thong so config cua ban cu
    old_info = local_client.get_collection(LOCAL_COLLECTION)
    v_size = old_info.config.params.vectors.size
    
    docker_client.create_collection(
        collection_name=DOCKER_COLLECTION,
        vectors_config=VectorParams(
            size=v_size, 
            distance=Distance.COSINE,
            multivector_config=MultiVectorConfig(comparator="max_sim")
        ),
    )
    print(f"-> Da tao Collection Multi-Vector tren Docker: {DOCKER_COLLECTION}")

print(f"\n2. Bat dau chuyen nha tu Local -> Docker...")
# Lay tong so Vector
total_points = local_client.count(collection_name=LOCAL_COLLECTION).count
print(f"Tong so diem anh tim thay: {total_points}")

offset = None
batch_size = 100
total_migrated = 0

pbar = tqdm(total=total_points, desc="Chuyen Vector")
while True:
    records, next_offset = local_client.scroll(
        collection_name=LOCAL_COLLECTION,
        limit=batch_size,
        offset=offset,
        with_payload=True,
        with_vectors=True
    )
    
    if not records:
        break
        
    from qdrant_client.models import PointStruct
    points = [PointStruct(id=r.id, vector=r.vector, payload=r.payload) for r in records]
    docker_client.upsert(
        collection_name=DOCKER_COLLECTION,
        points=points
    )
    
    total_migrated += len(records)
    pbar.update(len(records))
    
    offset = next_offset
    if offset is None:
        break

pbar.close()
print(f"\n--- XONG! Da copy thanh cong {total_migrated} vector sang Docker! ---")

