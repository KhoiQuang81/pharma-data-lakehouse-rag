"""
Production 2-Branch Macro-Semantic Document Segmentation Pipeline
Toi uu cho Duoc thu Quoc gia Viet Nam (Chong xe vun tai lieu, giu tron ven chuyen luan).

Co che thong minh:
1. Phat hien TIEU DE CHUNG can giua dau trang (detect_centered_title_box):
   - Giu nguyen 100% be ngang tieu de (_title.png), than 2 cot ben duoi xe sach se.
2. Phat hien KHOI DO HOA VI MO (detect_tables_and_figures):
   - Gom cum ca BANG BIEU (luoi o co) lan SO DO / LUU DO / BIEU DO (cac hop chu nhat + mui ten).
   - Giu nguyen 100% be ngang cua so do va bang bieu (_table.png / _figure.png).
3. Kiem tra tinh kha thi cua ranh giua (check_gutter_feasibility - Phuong an 1):
   - Truoc khi xe bat ky dai nao thanh 2 cot, kiem tra ranh giua X co thuc su la khe trang thong suot khong.
   - Neu co net ve/mui ten/hop dam xuyen qua -> TU CHOI XE DOI, giu nguyen 100% be ngang.
   - Chi xe doi khi ranh giua la khe trang sach se (> 85% trang).
"""

import os
import sys
import time
import json
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from PIL import Image
import numpy as np
import scipy.ndimage as ndi
import cv2
from tqdm import tqdm


def find_optimal_gutter(img: Image.Image, search_range: tuple = (0.35, 0.65), sigma: float = 5.0) -> int:
    """
    Tim vi tri khe trang giua 2 cot mot cach thich ung (chong chem chu/dau tieng Viet).
    """
    gray = np.array(img.convert("L"))
    h, w = gray.shape

    y1 = int(h * 0.04)
    y2 = int(h * 0.96)
    if y2 <= y1:
        y1, y2 = 0, h
    body = gray[y1:y2, :]

    ink = np.maximum(0.0, 230.0 - body.astype(np.float32))
    col_ink = np.sum(ink, axis=0)
    col_ink_smooth = ndi.gaussian_filter1d(col_ink, sigma=sigma)

    x_start = max(0, int(w * search_range[0]))
    x_end = min(w, int(w * search_range[1]))
    if x_end <= x_start:
        return w // 2

    window = col_ink_smooth[x_start:x_end]
    min_idx = int(np.argmin(window))
    return x_start + min_idx


def check_gutter_feasibility(band: Image.Image, gx: int, max_ink_ratio: float = 0.16) -> bool:
    """
    PHUONG AN 1: Kiem tra tinh thong suot cua ranh giua.
    Chi tra ve True neu ranh giua la mot khe trang thuc su (it hon 16% so dong co muc).
    Neu co mui ten/hop chu nhat cua so do dam xuyen qua -> tra ve False (tu choi xe doi).
    """
    gray = np.array(band.convert("L"))
    h, w = gray.shape
    if h < 20:
        return False

    delta = max(4, int(w * 0.006))
    x1 = max(0, gx - delta)
    x2 = min(w, gx + delta)

    strip = (gray[:, x1:x2] < 200)
    rows_with_ink = (np.sum(strip, axis=1) > 0)
    ink_row_ratio = np.sum(rows_with_ink) / h

    return ink_row_ratio < max_ink_ratio


def detect_centered_title_box(img: Image.Image, max_y_ratio: float = 0.22):
    """
    Phat hien TIEU DE CHUNG can giua o dau trang (trai ngang qua ranh giua).
    """
    w, h = img.size
    top_limit = int(h * max_y_ratio)
    gray = np.array(img.convert("L"))
    top_gray = gray[:top_limit, :]

    thresh = cv2.threshold(top_gray, 200, 255, cv2.THRESH_BINARY_INV)[1]
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3))
    dilated = cv2.dilate(thresh, kernel, iterations=1)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    title_boxes = []
    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        if y >= 95 and 16 <= bh <= 80 and bw > w * 0.35:
            if x < w * 0.45 and (x + bw) > w * 0.55:
                title_boxes.append((x, y, bw, bh))
                
    if not title_boxes:
        return None
        
    max_bot = max(y + bh for x, y, bw, bh in title_boxes)
    ink = (top_gray[max_bot:min(top_limit, max_bot + 60), :] < 200).sum(axis=1)
    if len(ink) > 0:
        gap_offset = int(np.argmin(ink))
        split_y = max_bot + gap_offset
    else:
        split_y = max_bot + 8
        
    return split_y


def detect_tables_and_figures(gray: np.ndarray, min_area_ratio: float = 0.04):
    """
    Phat hien tat ca cac khoi BANG BIEU va SO DO / LUU DO (Flowcharts, Diagrams).
    Dung Morphological Closing de gom cum cac hop roi rac va mui ten thanh 1 khoi nguyen ven.
    """
    h, w = gray.shape
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 3)

    scale = 30
    k_horiz = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, w // scale), 1))
    k_vert = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(15, h // scale)))

    horiz_lines = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, k_horiz)
    vert_lines = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, k_vert)

    table_grid = cv2.add(horiz_lines, vert_lines)

    # Gom cum cac hop va mui ten cua so do (Flowchart) bang phep Close voi kernel theo ty le w, h
    gap_y = max(18, int(h * 0.038))
    gap_x = max(18, int(w * 0.035))
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (gap_x, gap_y))
    closed_grid = cv2.morphologyEx(table_grid, cv2.MORPH_CLOSE, k_close)

    contours, _ = cv2.findContours(closed_grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    cross_blocks = []
    min_area = (w * h) * min_area_ratio

    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        if bw * bh > min_area and bh > 55:
            crosses_gutter = (x < w * 0.45 and (x + bw) > w * 0.55)
            is_wide = (bw > w * 0.60)
            if crosses_gutter or is_wide:
                cross_blocks.append((max(0, x - 4), max(0, y - 6), min(w, x + bw + 4), min(h, y + bh + 6)))

    cross_blocks = sorted(cross_blocks, key=lambda b: b[1])
    merged = []
    for tb in cross_blocks:
        if not merged:
            merged.append(tb)
        else:
            prev = merged[-1]
            if tb[1] - prev[3] < 30:
                merged[-1] = (min(prev[0], tb[0]), prev[1], max(prev[2], tb[2]), max(prev[3], tb[3]))
            else:
                merged.append(tb)

    return merged


def segment_page_2branch(img: Image.Image):
    """
    Phan doan vi mo thong minh:
    1. Tach tieu de chung dau trang (neu co).
    2. Tach moi bang bieu va so do/bieu do nguyen ven 100% be ngang.
    3. Kiem tra tinh kha thi cua ranh giua truoc khi xe cac dai van ban con lai.
    """
    w, h = img.size
    gray = np.array(img.convert("L"))

    crops = []

    # 1. Kiem tra Tieu de chung can giua o dau trang
    title_y = detect_centered_title_box(img)
    cur_y = 0
    if title_y is not None:
        title_crop = img.crop((0, 0, w, title_y))
        crops.append(("title", title_crop, [0, 0, w, title_y]))
        cur_y = title_y

    # 2. Phat hien cac khoi Bang bieu / So do
    all_blocks = detect_tables_and_figures(gray)
    blocks = [b for b in all_blocks if b[1] >= cur_y - 20]

    # TRUONG HOP A: KHONG CO BANG HAY SO DO XEN GIUA
    if not blocks:
        body = img.crop((0, cur_y, w, h))
        gx = find_optimal_gutter(body)
        if check_gutter_feasibility(body, gx):
            c_left = body.crop((0, 0, min(w, gx + 4), h - cur_y))
            c_right = body.crop((max(0, gx - 4), 0, w, h - cur_y))
            crops.append(("col1", c_left, [0, cur_y, gx, h]))
            crops.append(("col2", c_right, [gx, cur_y, w, h]))
        else:
            # Khong phai 2 cot thuan tuy -> giu nguyen 100% full width
            crops.append(("figure_full", body, [0, cur_y, w, h]))
        return crops

    # TRUONG HOP B: CO BANG BIEU HOAC SO DO XEN GIUA
    for idx, (bx1, by1, bx2, by2) in enumerate(blocks, 1):
        # Xu ly dai van ban phia tren khoi do hoa
        if by1 - cur_y > 25:
            band = img.crop((0, cur_y, w, by1))
            gx = find_optimal_gutter(band)
            prefix = "top" if idx == 1 else f"mid{idx}"
            if check_gutter_feasibility(band, gx):
                c_left = band.crop((0, 0, min(w, gx + 4), by1 - cur_y))
                c_right = band.crop((max(0, gx - 4), 0, w, by1 - cur_y))
                crops.append((f"{prefix}_col1", c_left, [0, cur_y, gx, by1]))
                crops.append((f"{prefix}_col2", c_right, [gx, cur_y, w, by1]))
            else:
                crops.append((f"{prefix}_figure", band, [0, cur_y, w, by1]))

        # Khoi Bang bieu / So do: GIU NGUYEN 100% BE NGANG
        block_crop = img.crop((0, by1, w, by2))
        lbl = "graphic" if len(blocks) == 1 else f"graphic_{idx}"
        crops.append((lbl, block_crop, [0, by1, w, by2]))
        cur_y = by2

    # Xu ly dai van ban phia duoi khoi do hoa cuoi cung
    if h - cur_y > 25:
        band = img.crop((0, cur_y, w, h))
        gx = find_optimal_gutter(band)
        if check_gutter_feasibility(band, gx):
            c_left = band.crop((0, 0, min(w, gx + 4), h - cur_y))
            c_right = band.crop((max(0, gx - 4), 0, w, h - cur_y))
            crops.append(("bot_col1", c_left, [0, cur_y, gx, h]))
            crops.append(("bot_col2", c_right, [gx, cur_y, w, h]))
        else:
            crops.append(("bot_figure", band, [0, cur_y, w, h]))

    return crops


def process_single_page(fpath: str, output_dir: str):
    try:
        fname = os.path.basename(fpath)
        base = os.path.splitext(fname)[0]
        img = Image.open(fpath)
        crops = segment_page_2branch(img)

        records = []
        for label, crop_img, bbox in crops:
            crop_fname = f"{base}_{label}.png"
            out_p = os.path.join(output_dir, crop_fname)
            crop_img.save(out_p, optimize=True)

            rec = {
                "source_page": fname,
                "crop_name": crop_fname,
                "label": label,
                "bbox": bbox,
                "width": crop_img.width,
                "height": crop_img.height
            }
            records.append(rec)

        return fname, len(records), records, None
    except Exception as e:
        return os.path.basename(fpath), 0, [], str(e)


def run_pipeline(
    input_dir: str = r"E:\TLCN\RAG\image_pipeline\enhanced_pages_filtered",
    output_dir: str = r"E:\TLCN\RAG\image_pipeline\split_half_pages",
    manifest_path: str = r"E:\TLCN\RAG\image_pipeline\split_segments_manifest.jsonl",
    max_workers: int = 12
):
    if not os.path.exists(input_dir):
        fallback = r"E:\TLCN\RAG\image_pipeline\enhanced_pages"
        if os.path.exists(fallback):
            input_dir = fallback
        else:
            raise FileNotFoundError(f"Khong tim thay thu muc anh tai: {input_dir}")

    os.makedirs(output_dir, exist_ok=True)
    all_files = [
        os.path.join(input_dir, f)
        for f in os.listdir(input_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]
    total = len(all_files)

    print("=" * 68)
    print(f"[*] BAT DAU PIPELINE MACRO: HO TRO BANG + SO DO LUU DO (PA1)")
    print(f"[*] Thu muc dau vao:  {input_dir}")
    print(f"[*] Thu muc dau ra:   {output_dir}")
    print(f"[*] Tong so trang:    {total} trang")
    print(f"[*] So luong worker:  {max_workers}")
    print("=" * 68)

    t0 = time.time()
    total_crops = 0
    errors = 0

    with open(manifest_path, "w", encoding="utf-8") as manifest_f:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(process_single_page, fpath, output_dir): fpath
                for fpath in all_files
            }

            with tqdm(total=total, desc="Phan doan Macro", unit="trang") as pbar:
                for fut in as_completed(futures):
                    fname, count, records, err = fut.result()
                    if err is None:
                        total_crops += count
                        for r in records:
                            manifest_f.write(json.dumps(r, ensure_ascii=False) + "\n")
                        manifest_f.flush()
                    else:
                        errors += 1
                        print(f"\n[!] Loi trang {fname}: {err}")
                    pbar.update(1)

    elapsed = time.time() - t0
    print("\n" + "=" * 68)
    print(f"[+] HOAN THANH PHAN DOAN TOAN BO KHO ANH!")
    print(f"    - So trang goc xu ly: {total - errors}/{total}")
    print(f"    - Tong so anh crop tao ra: {total_crops} anh")
    print(f"    - So loi: {errors}")
    print(f"    - Thoi gian chay: {elapsed:.2f}s (~{elapsed/60:.2f} phut)")
    print(f"    - Toc do: {total / max(elapsed, 0.001):.1f} trang/giay")
    print(f"    - Metadata manifest: {manifest_path}")
    print("=" * 68)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Macro Document Segmentation with PA1 Gutter Check")
    parser.add_argument("--input", "-i", default=r"E:\TLCN\RAG\image_pipeline\enhanced_pages_filtered")
    parser.add_argument("--output", "-o", default=r"E:\TLCN\RAG\image_pipeline\split_half_pages")
    parser.add_argument("--manifest", "-m", default=r"E:\TLCN\RAG\image_pipeline\split_segments_manifest.jsonl")
    parser.add_argument("--workers", "-w", type=int, default=min(12, os.cpu_count() or 4))

    args = parser.parse_args()
    run_pipeline(
        input_dir=args.input,
        output_dir=args.output,
        manifest_path=args.manifest,
        max_workers=args.workers
    )
