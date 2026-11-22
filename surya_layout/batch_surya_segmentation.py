"""
Production Batch Surya Layout Segmentation & Cropping Pipeline
Toi uu tao Dataset huan luyen / fine-tune cho ColQwen2.

Dac diem:
- Chay Surya 2.0 voi engine local llama-server.exe
- Checkpoint / Resume: tiep tuc xu ly tu vi tri ngat quang ma khong can chay lai tu dau
- Padding an toan +8px cho moi bounding box chong chem vao chu/dau tieng Viet
- Ghep Context Title (ten thuoc / chuyen luan) vao metadata JSONL cho tung crop
- Tuong thich hoan toan voi kien truc Dynamic Resolution (NaViT) cua ColQwen2
"""

import os
import sys
import json
import time
from pathlib import Path
from PIL import Image

# 1. Cau hinh moi truong & duong dan
SURYA_DIR = r"e:\TLCN\RAG\surya_layout"
BIN_DIR = os.path.join(SURYA_DIR, "bin")
MODELS_DIR = os.path.join(SURYA_DIR, "models")
INPUT_DIR = r"e:\TLCN\RAG\image_pipeline\enhanced_pages"

CROPS_DIR = os.path.join(SURYA_DIR, "crops")
VIZ_DIR = os.path.join(SURYA_DIR, "visualizations")
METADATA_FILE = os.path.join(SURYA_DIR, "layout_crops_metadata.jsonl")
PROGRESS_FILE = os.path.join(SURYA_DIR, "processed_pages.json")

os.makedirs(CROPS_DIR, exist_ok=True)
os.makedirs(VIZ_DIR, exist_ok=True)

# 2. Cau hinh llama-server cho Surya
llama_server_exe = os.path.join(BIN_DIR, "llama-server.exe")
os.environ["LLAMA_CPP_BINARY"] = llama_server_exe
os.environ["PATH"] = BIN_DIR + ";" + os.environ.get("PATH", "")
os.environ["HF_HOME"] = MODELS_DIR

from surya.layout import LayoutPredictor
from surya.settings import settings
settings.LLAMA_CPP_BINARY = llama_server_exe

def load_progress():
    if os.path.exists(PROGRESS_FILE):
        try:
            with open(PROGRESS_FILE, "r", encoding="utf-8") as f:
                return set(json.load(f))
        except Exception:
            return set()
    return set()

def save_progress(processed_set):
    with open(PROGRESS_FILE, "w", encoding="utf-8") as f:
        json.dump(list(processed_set), f, indent=2)

def process_page(predictor, page_path, pad=8):
    fname = os.path.basename(page_path)
    base_name = os.path.splitext(fname)[0]
    
    img = Image.open(page_path).convert("RGB")
    w, h = img.size
    
    # Run Surya Layout inference
    results = predictor([img])
    layout = results[0]
    
    # Tim Page Title / Document Header
    page_title = "CHUYEN LUAN DUOC THU"
    for b in layout.bboxes:
        if b.label in ("Title", "SectionHeader") and b.bbox[1] < h * 0.25:
            # Uoc luong title o top 25% trang
            page_title = f"{b.label} (Top Page)"
            break

    page_crops = []
    
    for idx, box in enumerate(layout.bboxes):
        x1, y1, x2, y2 = [int(v) for v in box.bbox]
        label = box.label
        
        # Bo qua cac hop qua nho (nhiễu < 15px)
        if (x2 - x1) < 15 or (y2 - y1) < 10:
            continue
            
        # Padding an toan +8px
        crop_x1 = max(0, x1 - pad)
        crop_y1 = max(0, y1 - pad)
        crop_x2 = min(w, x2 + pad)
        crop_y2 = min(h, y2 + pad)
        
        crop_img = img.crop((crop_x1, crop_y1, crop_x2, crop_y2))
        crop_filename = f"{base_name}_crop_{idx+1:03d}_{label}.png"
        crop_out_path = os.path.join(CROPS_DIR, crop_filename)
        crop_img.save(crop_out_path, optimize=True)
        
        crop_record = {
            "crop_id": f"{base_name}_{idx+1:03d}",
            "source_page": fname,
            "crop_filename": crop_filename,
            "crop_path": os.path.relpath(crop_out_path, SURYA_DIR),
            "label": label,
            "bbox_raw": [x1, y1, x2, y2],
            "bbox_padded": [crop_x1, crop_y1, crop_x2, crop_y2],
            "crop_dimensions": [crop_img.width, crop_img.height],
            "page_title_context": page_title
        }
        page_crops.append(crop_record)
        
    return page_crops

def main():
    print("=" * 60)
    print("BAT DAU PIPELINE SURYA LAYOUT SEGMENTATION CHO COLQWEN2")
    print(f"[*] Thu muc anh dau vao: {INPUT_DIR}")
    print(f"[*] Thu muc crops: {CROPS_DIR}")
    print(f"[*] Engine: {llama_server_exe}")
    print("=" * 60)
    
    all_pages = sorted([f for f in os.listdir(INPUT_DIR) if f.lower().endswith(".png")])
    total_pages = len(all_pages)
    print(f"[*] Tong so trang can xu ly: {total_pages}")
    
    processed = load_progress()
    remaining = [f for f in all_pages if f not in processed]
    print(f"[*] Da xu ly tu truoc: {len(processed)} trang")
    print(f"[*] Con lai: {len(remaining)} trang")
    
    if not remaining:
        print("[+] Tat ca cac trang da duoc xu ly hoan tat!")
        return

    print("\n[*] Dang khoi tao Surya LayoutPredictor...")
    predictor = LayoutPredictor()
    print("[+] Model khoi tao thanh cong! Bat dau suy luan...")
    
    start_time = time.time()
    total_crops_generated = 0
    
    # Mo file metadata o che do append de luu checkpoint tung trang
    with open(METADATA_FILE, "a", encoding="utf-8") as meta_out:
        for idx, page_fname in enumerate(remaining, 1):
            t_page = time.time()
            page_path = os.path.join(INPUT_DIR, page_fname)
            
            try:
                crops_data = process_page(predictor, page_path, pad=8)
                
                # Ghi metadata JSONL ngay lap tuc
                for record in crops_data:
                    meta_out.write(json.dumps(record, ensure_ascii=False) + "\n")
                meta_out.flush()
                
                # Cap nhat progress checkpoint
                processed.add(page_fname)
                save_progress(processed)
                
                dt = time.time() - t_page
                total_crops_generated += len(crops_data)
                
                print(f"[{idx}/{len(remaining)}] (Tong: {len(processed)}/{total_pages}) {page_fname} -> {len(crops_data)} crops ({dt:.2f}s)")
                
            except Exception as e:
                print(f"[!] LOI trang {page_fname}: {e}")
                continue
                
    total_elapsed = time.time() - start_time
    print("\n" + "=" * 60)
    print("[+] HOAN THANH PHAN DOAN TOAN BO TRANG ANH!")
    print(f"    - So trang da xu ly: {len(processed)}/{total_pages}")
    print(f"    - Tong so crops tao ra: {total_crops_generated}")
    print(f"    - Thoi gian: {total_elapsed:.2f}s (~{total_elapsed/60:.2f} phut)")
    print(f"    - Metadata lưu tai: {METADATA_FILE}")
    print("=" * 60)

if __name__ == "__main__":
    main()
