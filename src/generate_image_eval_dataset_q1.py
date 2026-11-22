import os
import glob
import json
import random
import time
import base64
from openai import OpenAI

# ================= CAU HINH =================
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
IMAGE_DIR = r"E:\TLCN\RAG\data\page_images"
OUTPUT_JSON = r"E:\TLCN\RAG\src\eval_dataset_real_ai.json"
NUM_PER_BOOK = 50
MODEL_NAME = "qwen/qwen3.8-27b"
# ============================================

client = OpenAI(
  base_url="https://api.groq.com/openai/v1",
  api_key=GROQ_API_KEY,
)

def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def generate_questions():
    print(f">> [1/3] DANG QUET THU MUC ANH: {IMAGE_DIR}")
        
    book1_images = glob.glob(os.path.join(IMAGE_DIR, "*quyen_1*.png"))
    book2_images = glob.glob(os.path.join(IMAGE_DIR, "*quyen_2*.png"))
    
    print(f"  -> Tim thay {len(book1_images)} anh Cuon 1, {len(book2_images)} anh Cuon 2.")
    
    random.shuffle(book1_images)
    random.shuffle(book2_images)
    
    real_dataset = []
    
    def process_book(images_list, book_name, target_count):
        count = 0
        for img_path in images_list:
            if count >= target_count:
                break
            try:
                img_name = os.path.basename(img_path)
                base64_image = encode_image(img_path)
                
                prompt = '''Ban la mot chuyen gia y te. Hay doc noi dung buc anh (Duoc Thu Quoc Gia).
LUAT QUAN TRONG NHAT: Neu la Anh Bia, Muc luc, Loi noi dau, Index hoac khong co kien thuc y khoa -> Tra ve duy nhat: SKIP
Neu la NOI DUNG Y KHOA: Tim thong tin quan trong nhat, dat 1 cau hoi NGAN GON. KHONG DUOC phep chua ten thuoc neu khong can thiet. CHI TRA VE CAU HOI, KHONG GIAI THICH.'''
                
                completion = client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/png;base64,{base64_image}"
                                    }
                                }
                            ]
                        }
                    ]
                )
                
                question = completion.choices[0].message.content.strip().replace('"', '')
                
                if question.upper() == "SKIP" or "SKIP" in question.upper():
                    print(f"  [{book_name}] BO QUA trang khong phai noi dung: {img_name}")
                    continue
                
                print(f"  [{book_name} - {count+1}/{target_count}] {img_name} -> {question}")
                real_dataset.append({
                    'id': f'q_{book_name.replace(" ", "").lower()}_{count}',
                    'question': question,
                    'relevant_docs': [img_name],
                    'type': 'Image'
                })
                count += 1
                
            except Exception as e:
                print(f"  [LOI] {img_name}: {e}")
                time.sleep(1)
                
    print("\n>> [2/3] DANG KICH HOAT GROQ QUET 50 CAU CUON 1...")
    process_book(book1_images, "Cuon 1", NUM_PER_BOOK)
    
    print("\n>> [2/3] DANG KICH HOAT GROQ QUET 50 CAU CUON 2...")
    process_book(book2_images, "Cuon 2", NUM_PER_BOOK)
            
    print("\n>> [3/3] DANG LUU VAO FILE JSON...")
    with open(OUTPUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(real_dataset, f, ensure_ascii=False, indent=4)
        
    print(f"HOAN TAT! Da luu {len(real_dataset)} cau hoi vao: {OUTPUT_JSON}")

if __name__ == '__main__':
    generate_questions()
