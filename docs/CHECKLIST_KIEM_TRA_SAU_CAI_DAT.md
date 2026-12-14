# Checklist Kiểm tra Toàn bộ Đồ án Sau khi Cài đặt trên Máy mới

Sau khi clone nhánh **`Kan`** và giải nén xong gói Google Drive vào **`E:\TLCN\RAG`**, chạy lần lượt **8 bước kiểm tra** dưới đây. Nếu **cả 8 bước đều khớp kết quả ĐẠT (PASS)** nghĩa là máy mới đã chạy **100% giống hệt máy gốc**, sẵn sàng demo và chạy lại thực nghiệm.

---

## Bước 1 — Kiểm tra đủ Thư mục & Dữ liệu Giải nén
Mở PowerShell tại `E:\TLCN\RAG` và chạy:
```powershell
cd E:\TLCN\RAG
$checks = @(
  'bge-m3-med-vi\README.md',
  'data\silver\text\text_part_000.parquet',
  'data\silver\llamaparse_tables\duoc_thu_llamaparse_55_tables.parquet',
  'data\gold\image_inverted_index.json',
  'surya_layout\layout_crops_metadata.jsonl',
  'image_pipeline\split_segments_manifest.jsonl',
  'unified_eval\unified_benchmark.jsonl',
  'docker_volumes\qdrant_data',
  'docker_volumes\neo4j_data'
)
foreach ($p in $checks) {
  Write-Output ("{0,-68} : {1}" -f $p, $(if (Test-Path $p) {'PASS'} else {'THIEU'}))
}
Write-Output ("So anh crop Surya : " + (Get-ChildItem surya_layout\crops -File -ErrorAction SilentlyContinue).Count)
Write-Output ("So anh cat VPP    : " + (Get-ChildItem image_pipeline\split_half_pages -File -ErrorAction SilentlyContinue).Count)
```
**Kết quả ĐẠT (PASS):**
- Tất cả 9 dòng đều báo **`PASS`** (không có dòng nào `THIEU`).
- `So anh crop Surya` = **`6730`** · `So anh cat VPP` = **`3609`**.

---

## Bước 2 — Kiểm tra Docker: Qdrant (`250.573` vector) & Neo4j (Đồ thị 2 tầng)
Bật Docker Desktop, chạy `docker compose up -d` tại `E:\TLCN\RAG`, đợi 20 giây rồi chạy kiểm tra:
```powershell
cd E:\TLCN\RAG
@'
import requests
from neo4j import GraphDatabase

# 1. Kiem tra Qdrant
info = requests.get("http://localhost:6333/collections/medical_docs", timeout=5).json()["result"]
print(f"[QDRANT] status={info['status']} | points={info['points_count']:,} | dim={info['config']['params']['vectors']['size']}")

# 2. Kiem tra Neo4j
drv = GraphDatabase.driver("bolt://localhost:7687", auth=("neo4j", "neo4jpassword"))
with drv.session() as s:
    nodes = {r["l"]: r["c"] for r in s.run("MATCH (n) RETURN labels(n)[0] AS l, count(n) AS c").data()}
    rels  = {r["t"]: r["c"] for r in s.run("MATCH ()-[r]->() RETURN type(r) AS t, count(r) AS c").data()}
print("[NEO4J] Nodes:", nodes)
print("[NEO4J] Bridge edges:", rels.get("EVIDENCE_FROM", 0) + rels.get("HAS_MONOGRAPH", 0))
drv.close()
'@ | .venv\Scripts\python.exe -
```
**Kết quả ĐẠT (PASS):**
- `[QDRANT]`: `status=green | points=250,573 | dim=1024`
- `[NEO4J]`: `Chunk=204738`, `Document=13323`, `Image=3609`, `Page=1828`, `Drug=46`, `Disease=20`, `Source=5` · `Bridge edges=1335`.

---

## Bước 3 — Kiểm tra Ollama Local (`qwen2.5:3b`)
Đảm bảo đã mở Ollama lắng nghe cho Docker:
```powershell
$env:OLLAMA_HOST='0.0.0.0:11434'; ollama serve
```
Mở cửa sổ PowerShell khác kiểm tra:
```powershell
(Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/tags').models | Select-Object name
netstat -ano | Select-String ':11434' | Select-String 'LISTENING'
```
**Kết quả ĐẠT (PASS):**
- Có mô hình **`qwen2.5:3b`** trong danh sách.
- Cổng `11434` lắng nghe trên **`0.0.0.0:11434`** hoặc **`[::]:11434`** (để Dify trong Docker gọi được qua `http://host.docker.internal:11434`).

---

## Bước 4 — Kiểm tra FastAPI Gateway (cổng `8001`)
Khởi chạy Gateway ở 1 cửa sổ PowerShell riêng:
```powershell
cd E:\TLCN\RAG
.venv\Scripts\python.exe -m uvicorn src.api.api_gateway:app --host 0.0.0.0 --port 8001
```
Mở cửa sổ PowerShell khác kiểm tra trạng thái:
```powershell
Invoke-RestMethod -Uri 'http://localhost:8001/health' | ConvertTo-Json
```
**Kết quả ĐẠT (PASS):**
- `"status": "healthy"`
- `"qdrant_connected": true`
- `"neo4j_connected": true`
- `"macro_images_available": true`
- `"total_macro_crops": 3609`

---

## Bước 5 — Kiểm tra API Truy xuất Đa phương thức + Ảnh khoanh đỏ BBox
Chạy lệnh gọi thẳng endpoint tổng hợp `hybrid-all` (lần đầu tiên sẽ mất ~30–60 giây để nạp `bge-m3-med-vi` vào RAM; các lần sau chỉ ~1–2 giây):
```powershell
cd E:\TLCN\RAG
@'
import requests
r = requests.post(
    "http://localhost:8001/api/v1/retrieve/hybrid-all",
    json={"query": "Paracetamol có những chống chỉ định và tương tác thuốc nguy hiểm nào?", "top_k_text": 3, "top_k_images": 1},
    timeout=90,
)
print("HTTP:", r.status_code)
d = r.json()
print("SAFETY_ALERT :", (d.get("safety_alert") or "")[:120])
print("GRAPH_FACTS  :", len(d.get("clinical_facts") or []))
imgs = d.get("referenced_images") or []
print("IMAGES       :", len(imgs))
if imgs:
    url = imgs[0]["image_url"]
    print("IMAGE_URL    :", url)
    print("IMAGE_FETCH  :", requests.get(url, timeout=10).status_code)
'@ | .venv\Scripts\python.exe -
```
**Kết quả ĐẠT (PASS):**
- `HTTP: 200`
- `SAFETY_ALERT` có cảnh báo `Paracetamol -> CONTRAINDICATED_IN -> Suy gan nặng`
- `GRAPH_FACTS >= 1`, `IMAGES >= 1`
- `IMAGE_URL` trỏ tới ảnh `annotated_p1273...png` và `IMAGE_FETCH: 200` (mở URL đó trên trình duyệt thấy ảnh trang 1273 có khung đỏ khoanh đúng vùng tương tác!).

---

## Bước 6 — Kiểm tra DSPy Hybrid Router (Live Demo 3 bước câu bỏ dấu)
```powershell
cd E:\TLCN\RAG
.venv\Scripts\python.exe src\dspy_module\demo_dspy_live.py
```
**Kết quả ĐẠT (PASS):**
- Chạy hết 3 bước không báo lỗi.
- **Trước DSPy (Regex):** câu bỏ dấu bị nhận sai (`general` / không khớp).
- **Sau DSPy Few-shot (`k=5`):** nhận đúng `100%` ý định lâm sàng qua Ollama `qwen2.5:3b` và gọi đúng ngữ cảnh trên cổng `8001`.

---

## Bước 7 — Kiểm tra Bộ dữ liệu Đánh giá Hợp nhất 548 câu
```powershell
cd E:\TLCN\RAG
.venv\Scripts\python.exe unified_eval\verify_unified_parity.py
```
**Kết quả ĐẠT (PASS):**
- Xác nhận đủ **548 bản ghi** (`200` câu văn bản/đồ thị + `348` truy vấn ảnh 3 mức) và **khớp 100% (`0,0000` sai lệch)** với bộ dữ liệu tách rời gốc.

---

## Bước 8 — Kiểm tra Giao diện Chatbot Dify (Bản Local & Bản Cloud)
1. Trong Dify Studio (`http://localhost/apps`), chọn **Import DSL file**:
   - Nạp **`06_dify_chatbot_local_ollama.yml`** (bản **100% Local Offline**, cần vào *Settings → Model Provider → Ollama* thêm `qwen2.5:3b` với Base URL `http://host.docker.internal:11434`).
   - *(Tùy chọn)* Nạp **`05_dify_chatbot_cloud_api.yml`** (bản **Cloud API**, cần nhập API Key Gemini/OpenRouter trong *Model Provider*).
2. Nhấn **Publish** → mở link **Run App** và hỏi thử 3 câu:
   - `Paracetamol có những chống chỉ định và tương tác thuốc nguy hiểm nào?`
   - `Liều dùng Amoxicillin cho người lớn và trẻ em như thế nào?`
   - `paracetamol uong chung voi warfarin co sao khong`

**Kết quả ĐẠT (PASS):**
- Trả lời đầy đủ **5 mục chuẩn** (Tên thuốc & Hoạt chất → Chỉ định/Liều dùng/Chống chỉ định → Cảnh báo an toàn & Tương tác → `📌 Nguồn trích dẫn & Link đối soát` → `🖼️ Minh chứng Dược thư gốc`).
- **Ảnh trang Dược thư gốc có khoanh đỏ Bounding Box hiển thị trực tiếp ngay trong khung chat.**

---

## Bảng tóm tắt nghiệm thu nhanh
| Bước | Hạng mục kiểm tra | Tiêu chí ĐẠT |
| :---: | :--- | :--- |
| 1 | Thư mục & ảnh cắt | 9/9 `PASS`, `6.730` Surya crops, `3.609` VPP crops |
| 2 | Qdrant & Neo4j | Qdrant `250.573` vectors (`green`), Neo4j `204.738` Chunks / `46` Drugs / `1.335` cầu nối |
| 3 | Ollama Local | Có `qwen2.5:3b`, lắng nghe `0.0.0.0:11434` |
| 4 | FastAPI Gateway `8001` | `/health` trả `healthy`, Qdrant & Neo4j `true` |
| 5 | Hybrid Retrieval + Ảnh BBox | `HTTP 200`, có `safety_alert` + ảnh khoanh đỏ `200 OK` |
| 6 | DSPy Live Demo | Chạy sạch 3 bước, cứu đúng câu bỏ dấu |
| 7 | Unified Benchmark 548 câu | `verify_unified_parity.py` khớp `100%` |
| 8 | Chatbot Dify | Trả lời đủ 5 mục + hiện ảnh khoanh đỏ BBox trong khung chat |
