import os
from qdrant_client import QdrantClient
from neo4j import GraphDatabase
from tqdm import tqdm

QDRANT_URL = "http://localhost:6333"
NEO4J_URI = "bolt://localhost:7687"
NEO4J_AUTH = ("neo4j", "neo4jpassword")

def main():
    print("\n--- BAT DAU DONG BO QDRANT SANG NEO4J (DOCUMENT GRAPH) ---")
    
    # 1. Ket noi
    q_client = QdrantClient(url=QDRANT_URL)
    n_driver = GraphDatabase.driver(NEO4J_URI, auth=NEO4J_AUTH)
    
    # Xoa data cu tren Neo4j cho sach se
    print("1. Dang xoa rac Neo4j cu...")
    with n_driver.session() as session:
        session.run("MATCH (n) DETACH DELETE n")
        # Tao Index de tang toc do ghi 1000 lan
        session.run("CREATE INDEX IF NOT EXISTS FOR (c:Chunk) ON (c.id)")
        session.run("CREATE INDEX IF NOT EXISTS FOR (d:Document) ON (d.title)")
        session.run("CREATE INDEX IF NOT EXISTS FOR (s:Source) ON (s.name)")
        
    print("2. Lay du lieu tu Qdrant va Xay dung Do thi...")
    total_points = q_client.count(collection_name="medical_docs").count
    
    offset = None
    batch_size = 500
    pbar = tqdm(total=total_points, desc="Xay Graph Neo4j")
    
    while True:
        records, next_offset = q_client.scroll(
            collection_name="medical_docs",
            limit=batch_size,
            offset=offset,
            with_payload=True,
            with_vectors=False # Khong can load vector nang may, chi lay Payload thoi
        )
        
        if not records:
            break
            
        # Nhoi 500 cuc vao cung 1 query (UNWIND) de dat toc do ban tho
        query = '''
        UNWIND $batch AS row
        MERGE (s:Source {name: row.source_name})
        MERGE (d:Document {title: row.source_title})
        MERGE (s)-[:PUBLISHED]->(d)
        
        MERGE (c:Chunk {id: row.chunk_id})
        SET c.content = row.content, c.trust_score = row.trust_score
        MERGE (d)-[:CONTAINS]->(c)
        '''
        
        batch_data = []
        for r in records:
            p = r.payload
            batch_data.append({
                "source_name": p.get("source_name", "UNKNOWN"),
                "source_title": p.get("source_title", "UNKNOWN_DOC"),
                "chunk_id": p.get("chunk_id", str(r.id)),
                "content": str(p.get("content", ""))[:200] + "...", # Luu ban nhap thoi de RAM Neo4j khong no
                "trust_score": p.get("trust_score", 0.0)
            })
            
        with n_driver.session() as session:
            session.run(query, batch=batch_data)
            
        pbar.update(len(records))
        offset = next_offset
        if offset is None:
            break
            
    pbar.close()
    
    # ==============================
    # PHAN 3: XAY DUNG DO THI HINH ANH
    # ==============================
    print("\n3. Lay du lieu Anh tu Qdrant va Xay dung Do thi...")
    try:
        total_images = q_client.count(collection_name="medical_images_colpali").count
        offset = None
        pbar_img = tqdm(total=total_images, desc="Xay Graph Neo4j (Anh)")
        
        while True:
            records, next_offset = q_client.scroll(
                collection_name="medical_images_colpali",
                limit=batch_size,
                offset=offset,
                with_payload=True,
                with_vectors=False
            )
            if not records:
                break
                
            query_img = '''
            UNWIND $batch AS row
            MERGE (s:Source {name: row.source_name})
            
            // Mac dinh ghep vao Tai lieu Duoc Thu
            MERGE (d:Document {title: 'Tai lieu Duoc Thu Quoc Gia'})
            MERGE (s)-[:PUBLISHED]->(d)
            
            // Tao the Hinh Anh
            MERGE (img:Image {id: row.image_id})
            SET img.file_name = row.file_name, img.modality = 'image'
            
            // Ket noi Tai lieu -> Hinh Anh
            MERGE (d)-[:CONTAINS_IMAGE]->(img)
            '''
            
            batch_data = []
            for r in records:
                p = r.payload
                batch_data.append({
                    "source_name": p.get("source_name", "duoc_thu"),
                    "image_id": p.get("image_id", str(r.id)),
                    "file_name": p.get("file_name", "")
                })
                
            with n_driver.session() as session:
                session.run(query_img, batch=batch_data)
                
            pbar_img.update(len(records))
            offset = next_offset
            if offset is None:
                break
        pbar_img.close()
    except Exception as e:
        print("-> Khong co du lieu anh hoac chua tao collection anh:", e)

    n_driver.close()
    print("\n--- THANH CONG! DA NHOI TOAN BO DO THI (TEXT + IMAGE) VAO NEO4J ---")

if __name__ == "__main__":
    main()


