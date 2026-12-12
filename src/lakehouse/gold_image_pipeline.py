import os
import torch
import pyarrow.parquet as pq
from PIL import Image
from tqdm import tqdm
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, MultiVectorConfig

BASE_DATA = r'E:\TLCN\RAG\data'
SILVER_IMAGE_INDEX = os.path.join(BASE_DATA, 'silver', 'image', 'image_index.parquet')
client = QdrantClient(url="http://localhost:6333") 
COLLECTION_NAME = "medical_images_colpali"

VECTOR_SIZE = 128  # ColPali dimensionality

def main():
    print("\n--- BAT DAU TIEN TRINH GOLD IMAGE (VISION RAG) ---")
    
    if not os.path.exists(SILVER_IMAGE_INDEX):
        print("-> Loi: Khong tim thay image_index.parquet.")
        return

    # 1. Khoi tao Qdrant Collection ho tro Multi-Vector (Late Interaction)
    collections = [col.name for col in client.get_collections().collections]
    if COLLECTION_NAME not in collections:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=VECTOR_SIZE, 
                distance=Distance.COSINE,
                multivector_config=MultiVectorConfig(
                    comparator="max_sim" # Bat buoc cho ColPali
                )
            ),
        )
        print(f"-> Da tao collection moi (Multi-Vector): {COLLECTION_NAME}")
    else:
        print(f"-> Collection '{COLLECTION_NAME}' dang ton tai.")

    # 2. Thu nap Model ColPali
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n2. Load ColPali Model tren {device.upper()}...")
    try:
        from colpali_engine.models import ColPali, ColPaliProcessor
    except ImportError:
        print("!! XIN CHAO! Sep chua cai ColPali, go lenh: pip install colpali-engine !!")
        return

    model_name = "vidore/colpali-v1.2"
    processor = ColPaliProcessor.from_pretrained(model_name)
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = ColPali.from_pretrained(model_name, torch_dtype=dtype).to(device).eval()
    
    # 3. Quet file Parquet
    df = pq.read_table(SILVER_IMAGE_INDEX).to_pandas()
    print(f"\n3. Bat dau ma hoa {len(df)} hinh anh...")
    
    batch_size = 4 
    total_inserted = 0
    
    for start_idx in tqdm(range(0, len(df), batch_size), desc="Ma hoa Anh"):
        batch_df = df.iloc[start_idx : start_idx + batch_size]
        
        images = []
        valid_rows = []
        for _, row in batch_df.iterrows():
            img_path = row['file_path']
            if os.path.exists(img_path):
                images.append(Image.open(img_path).convert("RGB"))
                valid_rows.append(row)
        
        if not images:
            continue
            
        with torch.no_grad():
            batch_images = processor.process_images(images).to(device)
            image_embeddings = model(**batch_images) 
            
        points = []
        import uuid
        for i, row in enumerate(valid_rows):
            multivector = image_embeddings[i].cpu().float().tolist()
            p_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, row['image_id']))
            points.append(PointStruct(
                id=p_id,
                vector=multivector,
                payload={
                    "image_id": str(row['image_id']),
                    "file_name": str(row['file_name']),
                    "source_name": str(row['source_name']),
                    "modality": "image"
                }
            ))
            
        client.upsert(collection_name=COLLECTION_NAME, points=points)
        total_inserted += len(points)
        
    print(f"\n--- THANH CONG! Da day {total_inserted:,} anh vao Qdrant ---")

if __name__ == "__main__":
    main()
