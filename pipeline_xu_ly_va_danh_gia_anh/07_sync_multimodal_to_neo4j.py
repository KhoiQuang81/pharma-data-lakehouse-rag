# ====================================================================
# SYNC MULTIMODAL TO NEO4J (CLEAN GRAPH GROUNDING)
# - Deduplicates all text chunks via MD5 text hash
# - Links 3,609 macro image crops to respective Pages and Documents
# - Connects Text Chunks to Graphics via [:ILLUSTRATED_BY]
# - Imports full, un-truncated commercial & Duoc Thu text
# ====================================================================

import os, sys, glob, json, re, hashlib
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

from neo4j import GraphDatabase
import pandas as pd
from tqdm import tqdm

NEO4J_URI = "bolt://localhost:7687"
NEO4J_AUTH = ("neo4j", "neo4jpassword")

MANIFEST_PATH = r"image_pipeline/split_segments_manifest.jsonl"
OCR_PATH = r"data/ocr_results.json"
SILVER_TEXT_DIR = r"data/silver/text"

def get_text_hash(text: str) -> str:
    cleaned = " ".join(str(text).split())
    return hashlib.md5(cleaned.encode("utf-8", errors="ignore")).hexdigest()

def extract_slug(url: str) -> str:
    if not url:
        return "unknown_doc"
    m = re.search(r"/([^/?#]+?)(?:\.html|\.aspx)?$", str(url).rstrip("/"))
    return m.group(1) if m else "unknown_doc"

def main():
    print("\n=== [1/4] KHOI TAO SCHEMA VA INDEX NEO4J ===")
    driver = GraphDatabase.driver(NEO4J_URI, auth=NEO4J_AUTH)
    driver.verify_connectivity()
    
    with driver.session() as session:
        print("-> Don dep nhanh du lieu cu...")
        while True:
            r = session.run("MATCH (n) WITH n LIMIT 50000 DETACH DELETE n RETURN count(n) as cnt").single()
            if r["cnt"] == 0:
                break
        
        print("-> Tao Indexes tang toc truy van...")
        session.run("CREATE INDEX IF NOT EXISTS FOR (s:Source) ON (s.name)")
        session.run("CREATE INDEX IF NOT EXISTS FOR (d:Document) ON (d.id)")
        session.run("CREATE INDEX IF NOT EXISTS FOR (d:Document) ON (d.title)")
        session.run("CREATE INDEX IF NOT EXISTS FOR (p:Page) ON (p.id)")
        session.run("CREATE INDEX IF NOT EXISTS FOR (c:Chunk) ON (c.id)")
        session.run("CREATE INDEX IF NOT EXISTS FOR (c:Chunk) ON (c.text_hash)")
        session.run("CREATE INDEX IF NOT EXISTS FOR (c:Chunk) ON (c.source_name)")
        session.run("CREATE INDEX IF NOT EXISTS FOR (img:Image) ON (img.id)")
        session.run("CREATE INDEX IF NOT EXISTS FOR (img:Image) ON (img.label)")

    seen_hashes = set()

    # -------------------------------------------------------------
    # STEP 2: DUOC THU QUOC GIA (DOCUMENT -> PAGE -> TEXT & IMAGE)
    # -------------------------------------------------------------
    print("\n=== [2/4] NAP DUOC THU QUOC GIA (PAGE, OCR TEXT & MACRO CROPS) ===")
    
    with open(OCR_PATH, "r", encoding="utf-8") as f:
        ocr_data = json.load(f)
    print(f"-> Da doc OCR: {len(ocr_data)} trang.")

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest_items = [json.loads(line) for line in f]
    print(f"-> Da doc Manifest Anh: {len(manifest_items)} macro crops.")

    with driver.session() as session:
        session.run("""
        MERGE (s:Source {name: 'duoc_thu'})
        MERGE (d:Document {id: 'duoc_thu_2022'})
        SET d.title = 'Duoc thu Quoc gia Viet Nam 2022'
        MERGE (s)-[:PUBLISHED]->(d)
        """)

        # Ingest Pages & OCR Chunks
        page_batch = []
        chunk_batch = []
        for page_name, text in ocr_data.items():
            m = re.search(r"page_(\d+)", page_name)
            p_no = int(m.group(1)) if m else 0
            page_batch.append({"page_id": page_name, "page_no": p_no, "file_name": page_name})
            
            t_clean = text.strip() if isinstance(text, str) else ""
            if t_clean:
                h = get_text_hash(t_clean)
                seen_hashes.add(h)
                chunk_batch.append({
                    "page_id": page_name,
                    "chunk_id": f"{page_name}_ocr",
                    "content": t_clean,
                    "text_hash": h,
                    "trust_score": 1.0
                })
        
        session.run("""
        UNWIND $batch AS row
        MATCH (d:Document {id: 'duoc_thu_2022'})
        MERGE (p:Page {id: row.page_id})
        SET p.page_no = row.page_no, p.file_name = row.file_name
        MERGE (d)-[:HAS_PAGE]->(p)
        """, batch=page_batch)
        print(f"-> Da tao {len(page_batch)} node :Page.")

        session.run("""
        UNWIND $batch AS row
        MATCH (p:Page {id: row.page_id})
        MERGE (c:Chunk {id: row.chunk_id})
        SET c.content = row.content, c.text_hash = row.text_hash,
            c.trust_score = row.trust_score, c.source_name = 'duoc_thu'
        MERGE (p)-[:HAS_TEXT]->(c)
        """, batch=chunk_batch)
        print(f"-> Da tao {len(chunk_batch)} node :Chunk Duoc Thu (Full text OCR).")

        # Ingest 3,609 Macro Images
        img_batch = []
        for item in manifest_items:
            is_graphic = bool("graphic" in item["label"] or "figure" in item["label"])
            img_batch.append({
                "source_page": item["source_page"],
                "crop_name": item["crop_name"],
                "label": item["label"],
                "bbox": item["bbox"],
                "width": item["width"],
                "height": item["height"],
                "is_graphic": is_graphic
            })
            
        session.run("""
        UNWIND $batch AS row
        MATCH (p:Page {id: row.source_page})
        MERGE (img:Image {id: row.crop_name})
        SET img.crop_name = row.crop_name,
            img.label = row.label,
            img.bbox = row.bbox,
            img.width = row.width,
            img.height = row.height,
            img.is_graphic = row.is_graphic,
            img.modality = 'image'
        MERGE (p)-[:HAS_IMAGE]->(img)
        """, batch=img_batch)
        print(f"-> Da tao {len(img_batch)} node :Image (3.609 Macro Crops).")

        # Multimodal Link: [:ILLUSTRATED_BY] for graphic crops
        rel_res = session.run("""
        MATCH (p:Page)-[:HAS_TEXT]->(c:Chunk)
        MATCH (p)-[:HAS_IMAGE]->(img:Image)
        WHERE img.is_graphic = true
        MERGE (c)-[:ILLUSTRATED_BY]->(img)
        RETURN count(*) as linked_count
        """).single()
        print(f"-> Da tao {rel_res['linked_count']} quan he [:ILLUSTRATED_BY] (Text <-> Graph/Chart)!")

    # -------------------------------------------------------------
    # STEP 3: NAP DU LIEU COMMERCIAL TEXT DEDUPLICATED
    # -------------------------------------------------------------
    print("\n=== [3/4] NAP DU LIEU THUONG MAI (41 FILES PARQUET) ===")
    parquet_files = sorted(glob.glob(os.path.join(SILVER_TEXT_DIR, "*.parquet")))
    
    insert_query = """
    UNWIND $batch AS row
    MERGE (s:Source {name: row.source_name})
    MERGE (d:Document {id: row.doc_id})
    ON CREATE SET d.title = row.doc_title, d.source_url = row.source_url
    MERGE (s)-[:PUBLISHED]->(d)
    
    MERGE (c:Chunk {id: row.chunk_id})
    SET c.content = row.content,
        c.text_hash = row.text_hash,
        c.trust_score = row.trust_score,
        c.source_name = row.source_name
    MERGE (d)-[:CONTAINS]->(c)
    """

    batch = []
    BATCH_SIZE = 2500
    total_commercial = 0
    skipped_dups = 0

    with driver.session() as session:
        for p_file in tqdm(parquet_files, desc="Nap Commercial Chunks"):
            df = pd.read_parquet(p_file, columns=["chunk_id", "content", "source_name", "source_url", "trust_score"])
            c_ids = df["chunk_id"].tolist()
            contents = df["content"].tolist()
            srcs = df["source_name"].tolist()
            urls = df["source_url"].tolist()
            scores = df["trust_score"].tolist()
            
            for cid, content, src, url, score in zip(c_ids, contents, srcs, urls, scores):
                c_str = str(content).strip()
                if not c_str:
                    continue
                h = get_text_hash(c_str)
                if h in seen_hashes:
                    skipped_dups += 1
                    continue
                seen_hashes.add(h)

                slug = extract_slug(url)
                doc_id = f"{src}:{slug}"
                doc_title = slug.replace("-", " ").title()

                batch.append({
                    "source_name": str(src),
                    "doc_id": doc_id,
                    "doc_title": doc_title,
                    "source_url": str(url) if url else "",
                    "chunk_id": str(cid),
                    "content": c_str,
                    "text_hash": h,
                    "trust_score": float(score) if score is not None else 0.75
                })

                if len(batch) >= BATCH_SIZE:
                    session.run(insert_query, batch=batch)
                    total_commercial += len(batch)
                    batch = []

            if batch:
                session.run(insert_query, batch=batch)
                total_commercial += len(batch)
                batch = []

    print(f"-> Da nap thanh cong {total_commercial:,} chunk thuong mai (Full content).")
    print(f"-> Loc bo {skipped_dups:,} chunk trung lap bo sung theo text_hash.")

    # -------------------------------------------------------------
    # STEP 4: AUDIT KET QUA
    # -------------------------------------------------------------
    print("\n=== [4/4] KIEM TRA LAI TOAN BO DO THI NEO4J ===")
    with driver.session() as session:
        counts = session.run("""
        MATCH (c:Chunk) WITH count(c) as chunks
        MATCH (img:Image) WITH chunks, count(img) as images
        MATCH (d:Document) WITH chunks, images, count(d) as docs
        MATCH (p:Page) WITH chunks, images, docs, count(p) as pages
        MATCH (s:Source) WITH chunks, images, docs, pages, count(s) as sources
        RETURN chunks, images, docs, pages, sources
        """).single()
        print("Node counts:", dict(counts))

        rels = session.run("""
        MATCH ()-[r:ILLUSTRATED_BY]->() WITH count(r) as illustrated
        MATCH ()-[r:HAS_IMAGE]->() WITH illustrated, count(r) as page_imgs
        MATCH ()-[r:HAS_TEXT]->() WITH illustrated, page_imgs, count(r) as page_texts
        RETURN illustrated, page_imgs, page_texts
        """).single()
        print("Multimodal Relationships:", dict(rels))

    driver.close()
    print("\n=== HOAN TAT DONG BO NEO4J CHUAN MULTIMODAL! ===")

if __name__ == "__main__":
    main()
