"""
Script phan doan bo cuc tai lieu bang SOTA Surya Layout
Luu tru model va ket qua truc tiep trong thu muc e:\\TLCN\\RAG\\surya_layout
"""

import os
import json
from PIL import Image, ImageDraw

# Dat thu muc tai model truc tiep trong project
SURYA_DIR = r"e:\TLCN\RAG\surya_layout"
MODELS_DIR = os.path.join(SURYA_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)
os.environ["HF_HOME"] = MODELS_DIR

from surya.layout import LayoutPredictor

def run_layout_analysis(
    input_image_path: str = r"e:\TLCN\RAG\image_preprocessing_pipeline\03_master_restored.png",
    output_dir: str = SURYA_DIR
):
    print(f"[*] Dang nap anh tu: {input_image_path}")
    if not os.path.exists(input_image_path):
        raise FileNotFoundError(f"Khong tim thay anh: {input_image_path}")
    
    img = Image.open(input_image_path).convert("RGB")
    w, h = img.size
    print(f"[*] Kich thuoc anh: {w} x {h}")

    print("[*] Dang khoi tao Surya LayoutPredictor (Model luu tai surya_layout/models)...")
    predictor = LayoutPredictor()

    print("[*] Dang chay du doan bo cuc (Layout Inference)...")
    results = predictor([img])
    layout_result = results[0]

    # Thu muc luu crops
    crops_dir = os.path.join(output_dir, "crops")
    os.makedirs(crops_dir, exist_ok=True)

    # Anh ve bounding box truc quan
    annotated_img = img.copy()
    draw = ImageDraw.Draw(annotated_img)

    # Bang mau cho tung loai nhan (Label)
    color_map = {
        "Title": (220, 20, 60),        # Do dam
        "SectionHeader": (255, 140, 0),# Cam
        "Header": (255, 165, 0),       # Cam nhat
        "Text": (30, 144, 255),        # Xanh duong
        "List": (46, 139, 87),         # Xanh la
        "Table": (148, 0, 211),        # Tim
        "Figure": (255, 20, 147),      # Hong
        "Caption": (128, 128, 128),    # Xam
        "Footer": (160, 82, 45),       # Nau
    }

    bboxes_data = []

    print(f"[*] Phat hien tong cong: {len(layout_result.bboxes)} khoi bo cuc:")
    
    for idx, box_obj in enumerate(layout_result.bboxes):
        # Surya bboxes: [x1, y1, x2, y2]
        x1, y1, x2, y2 = [int(v) for v in box_obj.bbox]
        label = box_obj.label
        color = color_map.get(label, (0, 200, 0))

        # Luu thong tin box
        box_record = {
            "index": idx + 1,
            "label": label,
            "bbox": [x1, y1, x2, y2],
            "crop_file": f"crop_{idx+1:02d}_{label}.png"
        }
        bboxes_data.append(box_record)

        # 1. Ve hinh chu nhat vien day 2px
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        # Nhan label
        label_text = f"#{idx+1} {label}"
        draw.rectangle([x1, max(0, y1 - 18), x1 + len(label_text) * 8 + 8, y1], fill=color)
        draw.text((x1 + 4, max(0, y1 - 16)), label_text, fill=(255, 255, 255))

        # 2. Cat khoi anh voi padding nhe (+4px) tranh sat chu
        pad = 4
        crop_box = (
            max(0, x1 - pad),
            max(0, y1 - pad),
            min(w, x2 + pad),
            min(h, y2 + pad)
        )
        crop_img = img.crop(crop_box)
        crop_filename = os.path.join(crops_dir, f"crop_{idx+1:02d}_{label}.png")
        crop_img.save(crop_filename)

        print(f"    [{idx+1:02d}] {label:<14} -> BBox: [{x1}, {y1}, {x2}, {y2}] -> {crop_filename}")

    # Luu anh visualization
    annotated_path = os.path.join(output_dir, "01_layout_detected_visualization.png")
    annotated_img.save(annotated_path)
    print(f"\n[+] Da luu anh truc quan hoa bo cuc tai: {annotated_path}")

    # Luu file json metadata
    json_path = os.path.join(output_dir, "layout_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(bboxes_data, f, ensure_ascii=False, indent=2)
    print(f"[+] Da luu toa do JSON tai: {json_path}")
    print(f"[+] Da cat {len(bboxes_data)} khoi anh tai: {crops_dir}")

if __name__ == "__main__":
    run_layout_analysis()
