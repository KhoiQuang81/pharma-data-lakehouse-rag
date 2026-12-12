import os
import json
import time
from openai import OpenAI

# ================= CAU HINH =================
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
INPUT_JSON = r"E:\TLCN\RAG\src\eval_dataset_real_ai.json"
OUTPUT_JSON = r"E:\TLCN\RAG\src\eval_dataset_real_ai_expanded.json"
MODEL_NAME = "openai/gpt-oss-20b"
# ============================================

client = OpenAI(
  base_url="https://api.groq.com/openai/v1",
  api_key=GROQ_API_KEY,
)

def expand_queries():
    print(f">> NAP BO DU LIEU TU: {INPUT_JSON}")
    with open(INPUT_JSON, 'r', encoding='utf-8') as f:
        dataset = json.load(f)
        
    print(f">> BAT DAU EXPAND {len(dataset)} CAU HOI...\n")
    
    expanded_dataset = []
    
    for i, item in enumerate(dataset):
        original_q = item['question']
        
        prompt = f'''Ban la chuyen gia Duoc ly. Hay viet lai cau hoi sau bang cach bo sung them 3-5 tu khoa dong nghia, thuat ngu y khoa lien quan chat che nhat de toi uu hoa cong cu tim kiem.
Cau hoi goc: "{original_q}"
LUAT TRA LOI: CHI tra ve dung 1 cau chua cau hoi goc va cac tu khoa bo sung, KHONG giai thich, KHONG xuong dong, KHONG ngoac kep.
Vi du: 
- Cau goc: "Tac dung phu Paracetamol" 
- Tra ve: "Tac dung phu, doc tinh tren gan, phan ung co hai, di ung cua thuoc giam dau ha sot Paracetamol Acetaminophen"'''

        try:
            completion = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3
            )
            
            expanded_q = completion.choices[0].message.content.strip()
            print(f"[{i+1}/{len(dataset)}] Goc: {original_q}")
            print(f"       -> Mo rong: {expanded_q}\n")
            
            new_item = item.copy()
            new_item['question'] = expanded_q
            expanded_dataset.append(new_item)
            
        except Exception as e:
            print(f"[{i+1}/{len(dataset)}] [LOI]: {e}")
            expanded_dataset.append(item)
            time.sleep(1)
            
    print(f">> DANG LUU VAO: {OUTPUT_JSON}")
    with open(OUTPUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(expanded_dataset, f, ensure_ascii=False, indent=4)
        
    print("HOAN TAT!")

if __name__ == '__main__':
    expand_queries()