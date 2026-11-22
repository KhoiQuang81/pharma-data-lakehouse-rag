# ====================================================================
# BƯỚC 5: TỰ ĐỘNG SINH CẶP DỮ LIỆU HUẤN LUYỆN (SYNTHETIC IMAGE RETRIEVAL PAIRS)
# Tạo tập dữ liệu (Query Tiếng Việt ➔ Target Image Crop / BBox)
# Dành cho Huấn luyện Fine-tune ColPali / BGE-M3 trên Colab
# ====================================================================

import os
import sys
import io
import re
import json
import random

if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE_DATA = r'e:\TLCN\RAG\data'
SURYA_DIR = r'e:\TLCN\RAG\surya_layout'
OOV_PATH = os.path.join(BASE_DATA, 'gold', 'oov_medical_vocab.json')
INDEX_PATH = os.path.join(BASE_DATA, 'gold', 'image_inverted_index.json')
OCR_PATH = os.path.join(BASE_DATA, 'ocr_results.json')
OUT_PAIRS = os.path.join(BASE_DATA, 'gold', 'train_image_retrieval_pairs.json')

# Các mẫu câu hỏi lâm sàng đa dạng phục vụ Retrieval
TEMPLATES_GENERAL = [
    "Thông tin chuyên khảo và hướng dẫn sử dụng {term}",
    "Tra cứu tài liệu Dược thư quốc gia về hoạt chất {term}",
    "Tìm bảng biểu và thông số dược lý của {term}",
    "Dược động học và cơ chế tác dụng của {term}",
    "Liều dùng và cách sử dụng an toàn {term}"
]

TEMPLATES_TABLE = [
    "Bảng tra cứu liều lượng và chế độ dùng của {term}",
    "Bảng tương tác thuốc và tác dụng phụ của {term}",
    "Bảng thông số lâm sàng liên quan đến {term}"
]

TEMPLATES_CLINICAL = [
    "Chỉ định điều trị và chống chỉ định của {term}",
    "Tác dụng không mong muốn khi sử dụng {term}",
    "Lưu ý thận trọng trên bệnh nhân dùng {term}"
]

def clean_term(term: str) -> str:
    return term.replace('-', ' ').strip().capitalize()

def generate_pairs():
    print("=" * 90)
    print("🚀 BƯỚC 5: TỰ ĐỘNG SINH CẶP HUẤN LUYỆN (QUERY ➔ TARGET IMAGE CROP)")
    print("=" * 90)

    # 1. Nạp dữ liệu
    print(">> Đang nạp danh sách từ OOV và Chỉ mục ngược...")
    with open(OOV_PATH, 'r', encoding='utf-8') as f:
        oov_data = json.load(f)
    with open(INDEX_PATH, 'r', encoding='utf-8') as f:
        index_data = json.load(f)
    with open(OCR_PATH, 'r', encoding='utf-8') as f:
        ocr_data = json.load(f)

    oov_terms = oov_data.get('terms', [])
    print(f"   Đã nạp {len(oov_terms)} thuật ngữ OOV mục tiêu.")

    pairs = []
    seen_queries = set()
    pair_id = 1

    random.seed(42)

    for item in oov_terms:
        raw_term = item['term']
        display_term = clean_term(raw_term)
        occurrences = index_data.get(raw_term, [])

        if not occurrences:
            continue

        # Lấy tối đa 3 vị trí tiêu biểu nhất cho mỗi từ
        sample_locs = occurrences[:3]

        for loc in sample_locs:
            page_name = loc['page']
            crop_id = loc['crop_id']
            crop_file = loc['crop_file']
            bbox = loc['bbox']
            label = loc.get('label', 'Text')
            topic = loc.get('topic', 'Chuyên khảo Y Dược')

            # Chọn mẫu câu hỏi phù hợp theo loại crop (Table vs Text)
            if label == 'Table':
                tpls = TEMPLATES_TABLE + TEMPLATES_GENERAL
            else:
                tpls = TEMPLATES_CLINICAL + TEMPLATES_GENERAL

            # Sinh 2 câu hỏi cho mỗi vị trí crop
            selected_tpls = random.sample(tpls, min(2, len(tpls)))
            for tpl in selected_tpls:
                query = tpl.format(term=display_term)
                if query in seen_queries:
                    continue
                seen_queries.add(query)

                # Tìm câu ngữ cảnh xung quanh từ trong OCR trang scan
                page_text = ocr_data.get(page_name, "")
                context_snippet = ""
                for sent in page_text.split('\n'):
                    if raw_term.lower() in sent.lower():
                        context_snippet = sent.strip()
                        break

                pairs.append({
                    'id': f"PAIR_{pair_id:05d}",
                    'query': query,
                    'target_crop_id': crop_id,
                    'target_crop_file': crop_file,
                    'target_crop_path': os.path.join("crops", crop_file) if crop_file else "",
                    'target_page': page_name,
                    'bbox': bbox,
                    'label': label,
                    'topic': topic,
                    'matched_oov_term': raw_term,
                    'context_evidence': context_snippet[:200]
                })
                pair_id += 1

    # Chia tập Train (85%) và Val (15%)
    random.shuffle(pairs)
    split_idx = int(len(pairs) * 0.85)
    train_set = pairs[:split_idx]
    val_set = pairs[split_idx:]

    output_payload = {
        'total_pairs': len(pairs),
        'train_count': len(train_set),
        'val_count': len(val_set),
        'description': 'Dataset cặp (Query ➔ Image Crop) được sinh từ 500 thuật ngữ y tế OOV của Dược thư Quốc gia.',
        'train_samples': train_set,
        'val_samples': val_set
    }

    with open(OUT_PAIRS, 'w', encoding='utf-8') as f:
        json.dump(output_payload, f, ensure_ascii=False, indent=2)

    print(f"\n✅ Đã sinh thành công {len(pairs):,} cặp dữ liệu (Query ➔ Target Image Crop).")
    print(f"   • Tập Train: {len(train_set):,} mẫu (85%)")
    print(f"   • Tập Val:   {len(val_set):,} mẫu (15%)")
    print(f"   • File xuất: {OUT_PAIRS}")

    print("\n  🔍 MẪU 3 CẶP DỮ LIỆU ĐẦU TIÊN:")
    for sample in pairs[:3]:
        print(f"    - ID: {sample['id']}")
        print(f"      Query:  \"{sample['query']}\"")
        print(f"      Target: {sample['target_crop_file']} (Page: {sample['target_page']}, BBox: {sample['bbox']})")
        print(f"      Term:   {sample['matched_oov_term']}")
        print()

if __name__ == "__main__":
    generate_pairs()

