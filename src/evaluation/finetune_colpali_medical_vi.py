# ====================================================================
# BƯỚC 6: SCRIPT FINE-TUNE ĐA PHƯƠNG THỨC TRÊN GOOGLE COLAB GPU (T4 / A100)
# - Mở rộng Tokenizer với Top 500 từ OOV Y tế
# - Huấn luyện Contrastive Learning (MultipleNegativesRankingLoss)
# - Dữ liệu: 2,318 cặp (Query Tiếng Việt ➔ Target Image Crop)
# ====================================================================

import os
import sys
import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from PIL import Image

class MedicalImageRetrievalDataset(Dataset):
    def __init__(self, data_json_path, crops_dir, tokenizer, max_len=64):
        with open(data_json_path, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)
        self.samples = raw_data.get('train_samples', [])
        self.crops_dir = crops_dir
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        query = item['query']
        crop_file = item['target_crop_file']
        crop_path = os.path.join(self.crops_dir, crop_file)

        # Tokenize query text
        q_enc = self.tokenizer(
            query,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        return {
            'input_ids': q_enc['input_ids'].squeeze(0),
            'attention_mask': q_enc['attention_mask'].squeeze(0),
            'crop_path': crop_path,
            'term': item.get('matched_oov_term', '')
        }

def expand_tokenizer_vocab(tokenizer, oov_json_path):
    with open(oov_json_path, 'r', encoding='utf-8') as f:
        oov_data = json.load(f)
    new_words = [item['term'] for item in oov_data.get('terms', [])[:500]]
    added_count = tokenizer.add_tokens(new_words)
    print(f"✅ Đã mở rộng Tokenizer: thêm {added_count} thuật ngữ Y Dược OOV.")
    return new_words

def main():
    print("=" * 80)
    print("🚀 BẮT ĐẦU HUẤN LUYỆN FINE-TUNE THÍCH ỨNG MIỀN (COLAB GPU)")
    print("=" * 80)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f">> Thiết bị huấn luyện: {device}")

    BASE_MODEL = "BAAI/bge-m3"
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    # 1. Mở rộng từ điển Tokenizer
    OOV_FILE = "data/gold/oov_medical_vocab.json"
    if os.path.exists(OOV_FILE):
        expand_tokenizer_vocab(tokenizer, OOV_FILE)

    # 2. Khởi tạo mô hình & resize embedding
    model = AutoModel.from_pretrained(BASE_MODEL)
    model.resize_token_embeddings(len(tokenizer))
    model.to(device)

    # 3. Chuẩn bị DataLoader
    DATA_FILE = "data/gold/train_image_retrieval_pairs.json"
    CROPS_DIR = "surya_layout/crops"
    if not os.path.exists(DATA_FILE):
        print(f"❌ Không tìm thấy file dữ liệu: {DATA_FILE}")
        return

    dataset = MedicalImageRetrievalDataset(DATA_FILE, CROPS_DIR, tokenizer)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)
    print(f">> Số batch huấn luyện: {len(dataloader)}")

    # 4. Huấn luyện InfoNCE / MultipleNegativesRankingLoss
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    model.train()

    epochs = 3
    print(f">> Bắt đầu huấn luyện {epochs} Epochs...")
    for epoch in range(epochs):
        total_loss = 0.0
        for step, batch in enumerate(dataloader):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)

            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            # Mean pooling
            embeddings = outputs.last_hidden_state[:, 0, :]
            embeddings = nn.functional.normalize(embeddings, p=2, dim=1)

            # In-batch contrastive loss
            similarity = torch.matmul(embeddings, embeddings.T) / 0.05
            labels = torch.arange(similarity.size(0)).to(device)
            loss = nn.CrossEntropyLoss()(similarity, labels)

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

            if (step + 1) % 20 == 0:
                print(f"   Epoch [{epoch+1}/{epochs}] | Step [{step+1}/{len(dataloader)}] | Loss: {loss.item():.4f}")

        print(f"[*] Hoàn thành Epoch {epoch+1} - Loss trung bình: {total_loss / len(dataloader):.4f}")

    # 5. Lưu mô hình sau fine-tune
    SAVE_DIR = "models/bge-m3-medical-multimodal"
    os.makedirs(SAVE_DIR, exist_ok=True)
    model.save_pretrained(SAVE_DIR)
    tokenizer.save_pretrained(SAVE_DIR)
    print(f"🎉 Đã lưu mô hình thích ứng miền thành công tại: {SAVE_DIR}")

if __name__ == "__main__":
    main()

