# ====================================================================
# PIPELINE ĐA PHƯƠNG THỨC: BƯỚC 2 + 3 + 4
# 1. Bóc tách Topic & Lập Cây Mục lục Phân cấp (Hierarchical TOC)
# 2. Xây dựng Chỉ mục ngược Đa phương thức (Inverted Index with BBoxes)
# 3. Quét & Phát hiện Thuật ngữ Y tế OOV (Tokenizer Fragmentation)
# ====================================================================

import os
import sys
import io
import re
import json
import string
from collections import defaultdict
from transformers import AutoTokenizer

if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE_DATA = r'e:\TLCN\RAG\data'
SURYA_DIR = r'e:\TLCN\RAG\surya_layout'
OCR_PATH = os.path.join(BASE_DATA, 'ocr_results.json')
CROPS_META_PATH = os.path.join(SURYA_DIR, 'layout_crops_metadata.jsonl')
EMBED_MODEL_PATH = r'e:\TLCN\RAG\bge-m3-med-vi'

OUT_TOC = os.path.join(BASE_DATA, 'gold', 'hierarchical_image_toc.json')
OUT_INDEX = os.path.join(BASE_DATA, 'gold', 'image_inverted_index.json')
OUT_OOV = os.path.join(BASE_DATA, 'gold', 'oov_medical_vocab.json')

os.makedirs(os.path.join(BASE_DATA, 'gold'), exist_ok=True)

# --------------------------------------------------------------------
# BƯỚC 2: BÓC TÁCH TOPIC & LẬP CÂY MỤC LỤC PHÂN CẤP (HIERARCHICAL TOC)
# --------------------------------------------------------------------
def build_hierarchical_toc(ocr_data, crops_by_page):
    print(">> [BƯỚC 2/4] Đang phân tích Topic trang & Lập Cây Mục lục Phân cấp...")
    
    # 1. Lọc topic của từng trang
    page_topics = {}
    sorted_pages = sorted(ocr_data.keys())

    # Stopwords loại bỏ khi lấy topic từ đầu trang
    header_blacklist = ["trung tam thuoc", "central pharmacy", "dtqgvn", "vietnamese national formulary", "https", "page"]

    for page_name in sorted_pages:
        text = ocr_data[page_name]
        lines = [l.strip() for l in text.split('\n') if l.strip()]
        
        # Tìm tiêu đề có ý nghĩa trong 8 dòng đầu tiên
        best_topic = "Chuyên đề Y Dược học"
        for line in lines[:8]:
            clean_l = line.lower()
            if any(b in clean_l for b in header_blacklist) or len(line) < 4 or line.isdigit():
                continue
            # Nếu là dòng in hoa hoặc có dấu hiệu tiêu đề
            if line.isupper() or len(line.split()) <= 8:
                best_topic = line
                break
        page_topics[page_name] = best_topic

    # 2. Gom nhóm các trang liên tiếp cùng chuyên mục thành Cây Mục lục
    toc_tree = []
    current_section = None

    for page_name in sorted_pages:
        topic = page_topics[page_name]
        page_num_match = re.search(r'page_(\d+)', page_name)
        page_num = int(page_num_match.group(1)) if page_num_match else 0
        crops = crops_by_page.get(page_name, [])

        if current_section is None or current_section['topic'] != topic:
            if current_section is not None:
                toc_tree.append(current_section)
            current_section = {
                'topic': topic,
                'start_page': page_num,
                'end_page': page_num,
                'pages': [page_name],
                'total_crops': len(crops),
                'tables_count': sum(1 for c in crops if c.get('label') == 'Table')
            }
        else:
            current_section['end_page'] = page_num
            current_section['pages'].append(page_name)
            current_section['total_crops'] += len(crops)
            current_section['tables_count'] += sum(1 for c in crops if c.get('label') == 'Table')

    if current_section is not None:
        toc_tree.append(current_section)

    with open(OUT_TOC, 'w', encoding='utf-8') as f:
        json.dump({'book': 'Dược Thư Quốc Gia Việt Nam 2022', 'total_sections': len(toc_tree), 'sections': toc_tree}, f, ensure_ascii=False, indent=2)

    print(f"[OK] Đã tạo Cây Mục Lục: {len(toc_tree)} chuyên đề / đầu mục trên {len(sorted_pages)} trang scan.")
    return page_topics

# --------------------------------------------------------------------
# BƯỚC 3: XÂY DỰNG CHỈ MỤC NGƯỢC (INVERTED INDEX WITH BBOX)
# --------------------------------------------------------------------
def build_inverted_index(ocr_data, crops_by_page, page_topics):
    print(">> [BƯỚC 3/4] Đang xây dựng Chỉ Mục Ngược (Inverted Index) từ OCR & Crop Bounding Boxes...")
    
    # inverted_index: token -> list of occurrences
    inverted_index = defaultdict(list)
    
    # Stopwords tiếng Việt cơ bản để giữ index tinh gọn
    stopwords = {"và", "hoặc", "của", "cho", "trong", "với", "các", "những", "được", "có", "là", "khi", "ở", "tại", "từ", "này", "đến", "theo", "đã", "sẽ"}

    for page_name, crops in crops_by_page.items():
        topic = page_topics.get(page_name, "")
        
        # Đưa từng khối crop vào index
        for crop in crops:
            crop_id = crop.get('crop_id')
            label = crop.get('label')
            bbox = crop.get('bbox_raw')
            crop_file = crop.get('crop_filename')

            # Nếu là Table hoặc Picture thì gắn tag đặc biệt
            tokens = set()
            if label in ['Table', 'Picture', 'Diagram']:
                tokens.add(f"_type_{label.lower()}")
                tokens.add(label.lower())

            # Bóc tách text liên quan từ OCR trang
            # (Hoặc từ context tiêu đề)
            page_text = ocr_data.get(page_name, "")
            words = re.findall(r'\b[a-zA-ZÀ-ỹ0-9\-\_]{3,}\b', page_text.lower())
            
            for w in set(words):
                if w in stopwords or len(w) <= 2:
                    continue
                # Giới hạn tối đa 30 vị trí mỗi từ để giữ index tốc độ cao
                if len(inverted_index[w]) < 30:
                    inverted_index[w].append({
                        'page': page_name,
                        'crop_id': crop_id,
                        'crop_file': crop_file,
                        'label': label,
                        'bbox': bbox,
                        'topic': topic
                    })

    # Lưu Inverted Index
    with open(OUT_INDEX, 'w', encoding='utf-8') as f:
        json.dump(inverted_index, f, ensure_ascii=False)

    print(f"[OK] Đã lập Chỉ Mục Ngược: {len(inverted_index):,} thuật ngữ độc nhất được lập bản đồ tọa độ pixel.")
    return inverted_index

# --------------------------------------------------------------------
# BƯỚC 4: QUÉT & PHÁT HIỆN TỪ OOV MÔ HÌNH CHƯA HIỂU (TOKEN FRAGMENTATION)
# --------------------------------------------------------------------
def detect_oov_medical_terms(inverted_index):
    print(">> [BƯỚC 4/4] Đang quét Tokenizer phát hiện thuật ngữ Y tế OOV (bị băm vụn)...")
    
    tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL_PATH)
    oov_candidates = []

    for word in inverted_index.keys():
        # Chỉ xét các từ có độ dài >= 5 ký tự và không chứa ký tự lạ
        if len(word) < 5 or word.startswith('_') or word.isdigit():
            continue
        
        subwords = tokenizer.tokenize(word)
        
        # Nếu một từ chuyên ngành y tế bị cắt thành >= 3 subwords:
        # Ví dụ: 'ciprofloxacin' -> ['ci', '##pro', '##flo', '##xacin']
        # Chứng tỏ mô hình nền KHÔNG CÓ từ này trong từ điển gốc!
        if len(subwords) >= 3:
            appearances = len(inverted_index[word])
            sample_page = inverted_index[word][0]['page']
            oov_candidates.append({
                'term': word,
                'subword_count': len(subwords),
                'subwords': subwords,
                'frequency_in_corpus': appearances,
                'sample_page': sample_page
            })

    # Sắp xếp theo tần suất xuất hiện trong Dược thư
    oov_candidates = sorted(oov_candidates, key=lambda x: (x['frequency_in_corpus'], x['subword_count']), reverse=True)

    with open(OUT_OOV, 'w', encoding='utf-8') as f:
        json.dump({
            'total_oov_terms_found': len(oov_candidates),
            'criteria': 'Subwords count >= 3 (Over-fragmented in BGE-M3)',
            'terms': oov_candidates[:500]  # Top 500 từ quan trọng nhất
        }, f, ensure_ascii=False, indent=2)

    print(f"[OK] Đã phát hiện {len(oov_candidates):,} thuật ngữ Y Dược bị băm nát (OOV).")
    print(f"   Đã lưu Top 500 từ cần nạp Vocab & Fine-tune vào: {OUT_OOV}")
    
    # In mẫu 10 từ OOV điển hình
    print("\n  MẪU 10 THUẬT NGỮ Y TẾ BỊ MÔ HÌNH BĂM VỤN CẦN FINE-TUNE:")
    for item in oov_candidates[:10]:
        print(f"    - '{item['term']}': bị băm thành {item['subwords']} (xuất hiện {item['frequency_in_corpus']} lần)")

# --------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------
def main():
    print("=" * 100)
    print("KHỞI ĐỘNG PIPELINE BÓC TÁCH MỤC LỤC, CHỈ MỤC NGƯỢC & PHÁT HIỆN TỪ OOV")
    print("=" * 100)

    # 1. Nạp OCR data
    print(">> Đang nạp OCR toàn bộ 1.828 trang Dược thư...")
    with open(OCR_PATH, 'r', encoding='utf-8') as f:
        ocr_data = json.load(f)

    # 2. Nạp Crops metadata
    print(">> Đang nạp 6.730 Crops metadata...")
    crops_by_page = defaultdict(list)
    with open(CROPS_META_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                crops_by_page[item['source_page']].append(item)

    # Thực thi Bước 2, 3, 4
    page_topics = build_hierarchical_toc(ocr_data, crops_by_page)
    inverted_index = build_inverted_index(ocr_data, crops_by_page, page_topics)
    detect_oov_medical_terms(inverted_index)

    print("\n" + "=" * 100)
    print("HOÀN TẤT TOÀN BỘ BƯỚC 2, 3, 4!")
    print(f"  1. Cây Mục Lục:      {OUT_TOC}")
    print(f"  2. Chỉ Mục Ngược:    {OUT_INDEX}")
    print(f"  3. Danh sách OOV:    {OUT_OOV}")
    print("=" * 100)

if __name__ == "__main__":
    main()

