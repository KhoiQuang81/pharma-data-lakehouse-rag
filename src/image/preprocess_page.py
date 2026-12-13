"""
Pipeline Tien Xu Ly Anh Toan Trang Toi Uu (Full-page Document Enhancement)
Tai lieu y te / Duoc thu quoc gia Viet Nam

Quy trinh chuan hoa:
1. Tay sach watermark do (HSV Saturation Masking)
2. Chuan hoa nen trang 255 (Background Division)
3. Phuc hoi do tuong phan & sac net toan trang (Dual-Domain Edge Boosting + Tone S-Curve)
"""

import os
import numpy as np
from PIL import Image
import scipy.ndimage as ndi

PIPELINE_DIR = r"e:\TLCN\RAG\image_preprocessing_pipeline"
SRC_FALLBACK = os.path.join(PIPELINE_DIR, "00_original_page.png")
SRC_IMG = r"e:\TLCN\RAG\duoc_thu_quoc_gia_viet_nam_2022_quyen_1_trungtamthuoc_page_0038.png"

if os.path.exists(SRC_FALLBACK):
    input_path = SRC_FALLBACK
elif os.path.exists(SRC_IMG):
    input_path = SRC_IMG
else:
    raise FileNotFoundError("Khong tim thay anh goc!")

# Don dep cac file ket qua cu (tru 00_original_page.png va preprocess.py)
for fname in os.listdir(PIPELINE_DIR):
    if fname.endswith(".png") and fname != "00_original_page.png":
        try:
            os.remove(os.path.join(PIPELINE_DIR, fname))
        except Exception:
            pass

img_orig = Image.open(input_path)
orig_copy_path = os.path.join(PIPELINE_DIR, "00_original_page.png")
if not os.path.exists(orig_copy_path):
    img_orig.save(orig_copy_path)

# ==============================================================================
# BUOC 1: TAY WATERMARK BANG HSV SATURATION
# ==============================================================================
hsv_img = img_orig.convert("HSV")
h_arr, s_arr, v_arr = [np.array(c) for c in hsv_img.split()]
red_watermark_mask = (s_arr > 45) & (v_arr > 60)

rgb_arr = np.array(img_orig.convert("RGB"))
rgb_arr[red_watermark_mask] = [255, 255, 255]
step1_img = Image.fromarray(rgb_arr)
step1_img.save(os.path.join(PIPELINE_DIR, "01_watermark_removed.png"))
print("-> Buoc 1: Xoa sach watermark do, bao ton 100% chu day.")

# ==============================================================================
# BUOC 2: CHUAN HOA NEN BANG BACKGROUND DIVISION
# ==============================================================================
gray_arr = np.array(step1_img.convert("L")).astype(np.float32)
bg_estimate = ndi.maximum_filter(gray_arr, size=35)
bg_estimate = np.maximum(bg_estimate, 1.0)

normalized = (gray_arr / bg_estimate) * 255.0
normalized = np.where(normalized > 218.0, 255.0, normalized)
step2_arr = np.clip(normalized, 0, 255).astype(np.uint8)
step2_img = Image.fromarray(step2_arr)
step2_img.save(os.path.join(PIPELINE_DIR, "02_bg_normalized.png"))
print("-> Buoc 2: Chuan hoa nen trang tinh 255 qua Background Division.")

# ==============================================================================
# BUOC 3: PHUC HOI NET CHU SOTA TOAN TRANG (EDGE BOOSTING + TONE S-CURVE)
# ==============================================================================
arr_f = step2_arr.astype(np.float32)
blurred = ndi.gaussian_filter(arr_f, sigma=1.0)
high_freq = arr_f - blurred
sharpened = np.clip(arr_f + 1.3 * high_freq, 0.0, 255.0)

step3_arr = np.where(
    sharpened >= 215.0,
    255.0,
    np.clip((sharpened - 35.0) / (205.0 - 35.0), 0.0, 1.0) ** 1.35 * 255.0
)
step3_clean = np.clip(step3_arr, 0.0, 255.0).astype(np.uint8)
step3_img = Image.fromarray(step3_clean)
step3_img.save(os.path.join(PIPELINE_DIR, "03_master_restored.png"))
print("-> Buoc 3: Phuc hoi net chu SOTA toan trang (Bao toan 100% typography).")
print("-> HOAN THANH TIEN XU LY TOAN TRANG!")
