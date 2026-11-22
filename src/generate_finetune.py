import os
import json
import pandas as pd
import random
import re

# Đường dẫn
parquet_dir = r"e:\TLCN\RAG\data\silver\text"
output_file = r"e:\TLCN\RAG\data\finetune_data_large.json"

print(f"Đang đọc dữ liệu từ: {parquet_dir}...")
parquet_files = [os.path.join(parquet_dir, f) for f in os.listdir(parquet_dir) if f.endswith('.parquet')]

all_texts = []
for f in parquet_files:
    df = pd.read_parquet(f)
    if 'content' in df.columns:
        # Lọc các đoạn text đủ dài (lớn hơn 100 ký tự)
        valid_texts = df[df['content'].str.len() > 100]['content'].tolist()
        all_texts.extend(valid_texts)

print(f"Tổng số đoạn văn bản thu thập được: {len(all_texts)}")

# Chọn ngẫu nhiên 1000 đoạn văn bản để làm dữ liệu train (có thể chỉnh sửa)
sample_size = min(1000, len(all_texts))
sampled_texts = random.sample(all_texts, sample_size)

dataset = []
for text in sampled_texts:
    # Kỹ thuật Inverse Cloze Task (ICT): Lấy câu đầu tiên làm Query, đoạn văn là Positive
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    
    if len(sentences) >= 2:
        query = sentences[0]
        # Xóa các ký tự xuống dòng rác
        query = query.replace('\n', ' ').strip()
        positive = text.replace('\n', ' ').strip()
        
        # Chỉ lấy những câu hỏi đủ dài và không quá dài
        if 20 < len(query) < 200:
            dataset.append({
                "query": query,
                "positive": positive
            })

# Lưu ra file JSON
with open(output_file, 'w', encoding='utf-8') as f:
    json.dump(dataset, f, ensure_ascii=False, indent=2)

print(f"✅ Đã tạo thành công {len(dataset)} cặp dữ liệu huấn luyện!")
print(f"Lưu tại: {output_file}")
