# TÀI LIỆU HƯỚNG DẪN & MÔ TẢ CHI TIẾT CHUỖI XỬ LÝ VÀ ĐÁNH GIÁ TRUY XUẤT ẢNH ĐA PHƯƠNG THỨC
> **Đồ án Tốt nghiệp**: Multimodal RAG & Data Lakehouse Y Dược  
> **Thư mục bundle**: `e:\TLCN\RAG\pipeline_xu_ly_va_danh_gia_anh\`

---

## 1. TỔNG QUAN KIẾN TRÚC PIPELINE THỊ GIÁC (VISION PIPELINE)

Hệ thống xử lý hình ảnh trong đồ án giải quyết dứt điểm hiện tượng **"Mù thị giác" (Multimodal Blindness)** của RAG truyền thống khi bóc tách văn bản qua OCR thông thường làm đứt gãy cấu trúc không gian 2D của các bảng chia liều lượng thuốc (theo cân nặng, lứa tuổi, độ thanh thải thận) và lưu đồ điều trị dạng hình ảnh.

### Cấu Trúc Thư Mục Dữ Liệu Hình Ảnh & Tệp Nguồn Đã Gom:
- 📁 [`sach_goc_pdf/`](file:///e:/TLCN/RAG/pipeline_xu_ly_va_danh_gia_anh/sach_goc_pdf/): 2 tệp PDF gốc Dược thư Quốc gia Việt Nam 2022 (Quyển 1 & Quyển 2).
- 📁 [`duoc_thu_page_images/`](file:///e:/TLCN/RAG/pipeline_xu_ly_va_danh_gia_anh/duoc_thu_page_images/): **1.828 ảnh trang gốc** chuẩn 300 DPI (render từ 2 quyển Dược thư).
- 📁 [`crops_macro_segmentation/`](file:///e:/TLCN/RAG/pipeline_xu_ly_va_danh_gia_anh/crops_macro_segmentation/): **3.609 ảnh macro crops** (cắt 2 cột & bảo toàn bảng/lưu đồ bằng OpenCV VPP).
- 📁 [`crops_surya_layout/`](file:///e:/TLCN/RAG/pipeline_xu_ly_va_danh_gia_anh/crops_surya_layout/): **6.730 ảnh visual crops** (bóc tách bounding box đa lớp bằng Surya Layout 2.0).

```
                   1.828 TRANG PDF SCAN DƯỢC THƯ (300 DPI)
                                     │
         ┌───────────────────────────┴───────────────────────────┐
         ▼                                                       ▼
[Nhánh 1: Macro-Segmentation]                         [Nhánh 2: Surya Layout 2.0]
01_split_columns_macro_segmentation.py                02_batch_surya_segmentation.py
(OpenCV, VPP, Gutter Feasibility)                     (Deep Layout Parsing, +8px padding)
         │                                                       │
         ▼                                                       ▼
3.609 Macro Crops Sạch                                6.730 Visual Crops Mở Rộng
(_title, _table, _graphic, _col1/2)                   (Bảng, sơ đồ, cột, header...)
         │                                                       │
         ├────────────────────────────────────────┐              │
         ▼                                        ▼              ▼
[Lập Chỉ Mục Tri Thức]                    [Multi-Vector VLM]  [Benchmark Thực Nghiệm]
05_build_multimodal_image_index.py        06_gold_image...    08_eval_image_retrieval_v3.py
07_sync_multimodal_to_neo4j.py            10_eval_colpali...  (BM25 + Dense + Index + ColPali)
- image_inverted_index.json (0.1ms)       11_eval_colqwen...  3 Tầng độ khó: Exact, Typo, Semantic
- Neo4j (:Page)-[:HAS_IMAGE]->(:Image)    Qdrant Multi-Vector            │
- Neo4j (:Chunk)-[:ILLUSTRATED_BY]->...   Late-Interaction MaxSim        ▼
                                                              [Hợp Nhất Toàn Diện]
                                                              12_eval_unified_benchmark.py
                                                              (Bảng 4.7 Báo cáo Đồ án)
```

---

## 2. BẢNG DANH MỤC 12 TỆP MÃ NGUỒN THEO THỨ TỰ THỰC THI

| STT | Tên Tệp Mã Nguồn | Phân Loại | Vai Trò Chính Trong Hệ Thống | Đầu Vào (Input) | Đầu Ra (Output) |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **01** | `01_split_columns_macro_segmentation.py` | Cắt ảnh vĩ mô | Giải thuật CV chiếu đứng bảo toàn bố cục 2 cột Dược thư | Ảnh trang PDF 300 DPI | 3.609 Macro Crops (`_title`, `_table`, `_graphic`) |
| **02** | `02_batch_surya_segmentation.py` | Cắt ảnh layout | Batch runner Surya Layout có checkpoint resume & padding an toàn | Trang PDF scan Dược thư | 6.730 Crops + `layout_crops_metadata.jsonl` |
| **03** | `03_run_surya_layout.py` | Cắt ảnh layout | Script bóc tách layout thời gian thực từng trang | Tệp ảnh đơn lẻ | Bounding box đa lớp (`Table`, `Picture`, `Text`) |
| **04** | `04_surya_layout_gpu_colab.ipynb` | Cắt ảnh GPU | Notebook chạy Surya Layout tăng tốc phần cứng GPU T4/A100 | Google Drive / Colab | Tập crops nén zip hoàn chỉnh |
| **05** | `05_build_multimodal_image_index.py` | Lập chỉ mục | Xây dựng Chỉ mục ngược Metadata & OCR kết hợp Bounding Box | 3.609 crops + OCR thô | `image_inverted_index.json`, `hierarchical_image_toc.json` |
| **06** | `06_gold_image_pipeline.py` | Vector hóa VLM | Nạp Multi-Vector nhúng ColPali 128D vào Qdrant Database | `image_index.parquet` | Qdrant Collection `medical_images_colpali` |
| **07** | `07_sync_multimodal_to_neo4j.py` | Đồ thị hóa | Tạo 3.609 node `:Image` và liên kết `:HAS_IMAGE`, `:ILLUSTRATED_BY` | Metadata crops | Đồ thị tri thức thị giác trên Neo4j |
| **08** | `08_eval_image_retrieval_real_v3.py` | Đánh giá chính | **Mã nguồn thực thi chính sinh Bảng 4.5 & 4.6** | 348 queries x 6.730 crops | Crop Hit@K, Page Hit@K, MRR@5, Latency ms |
| **09** | `09_eval_image_retrieval_benchmark.py`| Đánh giá bổ trợ | Đo đạc độ tương quan giữa Inverted Index và Dense Vector | `eval_dataset_vision.json` | Bảng đối chứng độ nhạy OOV |
| **10** | `10_eval_colpali_maxsim_colab.ipynb` | Đánh giá VLM | Đo đạc tương tác muộn Late-Interaction MaxSim ColPali GPU | Image tensors + Query | `colpali_results.json` |
| **11** | `11_eval_colqwen_maxsim.ipynb` | Đánh giá VLM | Đánh giá mô hình ColQwen2 dựa trên Qwen2-VL NaViT | Kaggle / Colab GPU | Phân bố điểm số tương quan thị giác |
| **12** | `12_eval_unified_multimodal_benchmark.py`| Hợp nhất | **Sinh số liệu Bảng 4.7 (Text + Graph + Image)** | Kết quả 3 phân hệ | Macro Hit `0.9216`, Harmonic Mean `0.9163` |

---

## 3. MÔ TẢ KỸ THUẬT CHI TIẾT TỪNG TỆP MÃ NGUỒN

### Nhóm 1: Phân đoạn và Cắt ảnh (Document Segmentation & Cropping)

#### 01. `01_split_columns_macro_segmentation.py`
- **Mục tiêu**: Bóc tách Dược thư Việt Nam bố cục 2 cột đặc thù mà không làm đứt gãy bảng biểu nằm ngang.
- **Giải thuật cốt lõi**:
  1. `detect_centered_title_box()`: Nhận diện khối tiêu đề tên hoạt chất ở đầu trang (căn giữa), cắt riêng thành `_title.png`.
  2. `detect_tables_and_figures()`: Nhận diện các vùng đồ họa vĩ mô (bảng chia liều, sơ đồ cấu trúc hóa học, lưu đồ cấp cứu), bảo toàn 100% bề rộng trang, xuất thành `_table.png` hoặc `_graphic.png`.
  3. `check_gutter_feasibility()`: Phân tích lược đồ chiếu đứng (Vertical Projection Profile - VPP) trong dải rãnh giữa tiềm năng ($X \in [46\%, 54\%]$):
     $$V(x) = \sum_{y=0}^{H-1} I_{\text{binary}}(x, y)$$
     Chỉ thực hiện xẻ đôi trang thành 2 cột (`_col1.png`, `_col2.png`) khi rãnh giữa thông suốt hoàn toàn (mật độ mực $<1.5\%$). Nếu có nét vẽ hoặc mũi tên đè ngang, từ chối xẻ đôi để giữ nguyên vẹn sơ đồ.
- **Đầu ra**: 3.609 Macro Crops được nạp trực tiếp vào tầng Gold của Data Lakehouse.

#### 02. `02_batch_surya_segmentation.py` & `03_run_surya_layout.py`
- **Mục tiêu**: Sử dụng mạng nơ-ron nhận dạng bố cục sâu Surya Layout 2.0 phân vùng toàn diện 1.828 trang PDF.
- **Đặc trưng**:
  * Cơ chế checkpoint `processed_pages.json`: Cho phép tạm dừng và tiếp tục xử lý tự động khi gặp sự cố ngắt quãng.
  * Padding an toàn $+8\text{px}$ cho mỗi bounding box $[x_{\min}-8, y_{\min}-8, x_{\max}+8, y_{\max}+8]$ nhằm chống chém mất dấu phụ tiếng Việt và viền bảng.
  * Gắn nhãn phân loại: `Table`, `Picture`, `SectionHeader`, `Text`.
- **Đầu ra**: 6.730 Visual Crops dùng cho bài kiểm tra chịu tải mở rộng (Stress Test).

---

### Nhóm 2: Xử lý, Lập chỉ mục & Biểu diễn Tri thức Thị giác

#### 05. `05_build_multimodal_image_index.py`
- **Mục tiêu**: Tạo cơ sở dữ liệu tra cứu ảnh siêu tốc không cần GPU khi truy vấn thực tế.
- **Đầu ra chính**:
  * `data/gold/image_inverted_index.json`: Bảng chỉ mục ngược đối sánh từ khóa và tên hoạt chất với tọa độ Bounding Box và số trang gốc.
  * `data/gold/hierarchical_image_toc.json`: Cây phân cấp chủ đề (Chuyên luận thuốc $\rightarrow$ Trang $\rightarrow$ Vùng ảnh minh họa).

#### 06. `06_gold_image_pipeline.py`
- **Mục tiêu**: Hiện thực hóa kiến trúc Vision-Language RAG hiện đại trên Qdrant.
- **Cơ chế**:
  * Nạp các vector nhúng ColPali kích thước $128$ chiều cho từng patch ảnh thị giác.
  * Thiết lập cấu hình `MultiVectorConfig` với khoảng cách `Cosine` trên Qdrant server `medical_images_colpali`.

#### 07. `07_sync_multimodal_to_neo4j.py`
- **Mục tiêu**: Kết nối hình ảnh vào không gian Đồ thị Tri thức 2 Tầng.
- **Cypher thực thi**:
  ```cypher
  MERGE (img:Image {id: $crop_id})
  SET img.path = $image_path, img.page_num = $page, img.type = $type
  WITH img
  MATCH (p:Page {page_number: $page})
  MERGE (p)-[:HAS_IMAGE]->(img)
  WITH img
  MATCH (c:Chunk {page: $page}) WHERE c.content CONTAINS $drug_name
  MERGE (c)-[:ILLUSTRATED_BY]->(img)
  ```

---

### Nhóm 3: Đánh giá Thực nghiệm & Hợp nhất Chỉ số (Benchmarks)

#### 08. `08_eval_image_retrieval_real_v3.py` (Script Nghiệm thu Cốt lõi)
- **Tập kiểm thử**: 348 truy vấn lâm sàng phân bổ trên toàn bộ 6.730 Visual Crops Dược thư.
- **3 Tầng độ khó lâm sàng (Evaluation Tiers)**:
  1. *Tier 1 (Exact Match - 50%)*: Câu hỏi chứa chính xác tên hoạt chất Dược thư (ví dụ: "Bảng chia liều Paracetamol cho trẻ em").
  2. *Tier 2 (Typo / Noise Match - 25%)*: Câu hỏi gõ sai chính tả, mất dấu hoặc gõ nhanh (ví dụ: "lieu dung paracetamool theo can nang").
  3. *Tier 3 (Semantic Match - 25%)*: Câu hỏi chỉ mô tả triệu chứng, cơ chế tác dụng, không nêu tên thuốc (ví dụ: "Lưu đồ cấp cứu co thắt phế quản cấp").
- **Thuật toán Tri-Modal Hybrid Fusion**:
  Hợp nhất thứ hạng RRF với bộ trọng số lồi tối ưu hóa:
  $$\text{Score}_{\text{Image Hybrid}}(d) = 0.35 \cdot \frac{1}{60 + r_{\text{BM25}}(d)} + 0.25 \cdot \frac{1}{60 + r_{\text{Dense}}(d)} + 0.40 \cdot \frac{1}{20 + r_{\text{Index}}(d)}$$

#### 10. `10_eval_colpali_maxsim_colab.ipynb` & 11. `11_eval_colqwen_maxsim.ipynb`
- **Toán tử tương tác muộn Late-Interaction MaxSim**:
  Cho truy vấn gồm $N_q$ token vectors $\mathbf{E}_Q \in \mathbb{R}^{N_q \times 128}$ và ảnh gồm $N_v$ visual patch vectors $\mathbf{E}_V \in \mathbb{R}^{N_v \times 128}$:
  $$S(Q, I) = \sum_{i=1}^{N_q} \max_{j=1}^{N_v} \left( \mathbf{q}_i \cdot \mathbf{v}_j^T \right)$$
- Đo đạc chính xác năng lực định vị trực tiếp trên các mảng điểm ảnh mà OCR truyền thống không đọc được.

#### 12. `12_eval_unified_multimodal_benchmark.py`
- Tính toán các chỉ số hợp nhất toàn hệ thống (Bảng 4.7):
  * **Macro-Average Hit**: Trung bình số học tỷ lệ tìm thấy bằng chứng trên cả 3 phương thức:
    $$\text{Macro Hit} = \frac{\text{Hit}_{\text{Text}} + \text{Hit}_{\text{Graph}} + \text{Hit}_{\text{Image}}}{3} = \frac{0.9950 + 0.8300 + 0.9397}{3} = 0.9216 \text{ (92.2\%)}$$
  * **Harmonic Mean (Điểm điều hòa)**: Đo lường độ cân bằng, phạt nặng nếu bất kỳ phân hệ nào bị sụp đổ:
    $$\text{Harmonic Mean} = \frac{3}{\frac{1}{0.9950} + \frac{1}{0.8300} + \frac{1}{0.9397}} = 0.9163 \text{ (91.6\%)}$$
  * **Parallel Latency (Độ trễ truy xuất song song)**:
    $$T_{\text{Parallel}} = \max(T_{\text{Text}}, T_{\text{Graph}}, T_{\text{Image}}) + \epsilon_{\text{RRF}} = \max(753.0, 13.9, 196.2) + 5.0 = 758.0\text{ ms}$$

---

## 4. HƯỚNG DẪN THỰC THI (QUY TRÌNH CHẠY TỪ A ĐẾN Z)

### Bước 1: Chuẩn bị môi trường Python
```powershell
# Di chuyển vào thư mục dự án
cd e:\TLCN\RAG

# Kích hoạt môi trường ảo
.\.venv\Scripts\Activate.ps1

# Cài đặt các thư viện cần thiết (nếu chưa có)
pip install opencv-python pillow rank-bm25 sentence-transformers qdrant-client neo4j pyarrow
```

### Bước 2: Chạy cắt ảnh và bóc tách bố cục vĩ mô
```powershell
# Chạy giải thuật phân đoạn 2 cột bảo toàn cấu trúc Dược thư
python .\pipeline_xu_ly_va_danh_gia_anh\01_split_columns_macro_segmentation.py

# (Tùy chọn) Chạy batch Surya Layout để tạo tập 6.730 crops
python .\pipeline_xu_ly_va_danh_gia_anh\02_batch_surya_segmentation.py
```

### Bước 3: Lập chỉ mục ngược và đồng bộ Neo4j
```powershell
# Tạo chỉ mục ngược từ khóa & bounding box
python .\pipeline_xu_ly_va_danh_gia_anh\05_build_multimodal_image_index.py

# Đồng bộ 3.609 ảnh macro crops vào đồ thị Neo4j
python .\pipeline_xu_ly_va_danh_gia_anh\07_sync_multimodal_to_neo4j.py
```

### Bước 4: Chạy nghiệm thu đánh giá truy xuất ảnh thực tế
```powershell
# Chạy toàn bộ 348 câu hỏi kiểm thử qua 3 tầng độ khó trên 6.730 crops
python .\pipeline_xu_ly_va_danh_gia_anh\08_eval_image_retrieval_real_v3.py

# Xuất kết quả hợp nhất toàn diện 3 phương thức (Bảng 4.7)
python .\pipeline_xu_ly_va_danh_gia_anh\12_eval_unified_multimodal_benchmark.py
```

---

## 5. BẢNG ĐỐI CHIẾU KẾT QUẢ ĐO ĐẠC CHÍNH THỨC (BÁO CÁO ĐỒ ÁN)

### Kết quả Bảng 4.5: Hiệu năng Truy xuất Ảnh trên 6.730 Crops
| Phương pháp | Crop Hit@1 | Crop Hit@3 | Crop Hit@5 | Page Hit@5 | MRR@5 | Độ trễ (Latency) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BM25 (OCR)** | 0.0029 | 0.0057 | 0.0086 | 0.0029 | 0.0044 | 20.1 ms |
| **Dense BGE-M3 (OCR)** | 0.0144 | 0.0316 | 0.0402 | 0.0546 | 0.0245 | 175.9 ms |
| **ColQwen2 / ColPali (MaxSim)** | 0.2184 | 0.5862 | 0.6540 | 0.8908 | 0.4120 | 320.5 ms |
| **Inverted Index (Metadata & OCR)**| **0.3046** | **0.7529** | **0.7557** | **0.9971** | **0.4967** | **0.1 ms** |
| **Tri-Modal Hybrid (Đồ án đề xuất)**| 0.2730 | 0.6868 | **0.7126** | **0.9397** | 0.4546 | 196.2 ms |

### Kết quả Bảng 4.6: Độ bền bỉ theo 3 Tầng Độ khó Lâm sàng (Crop Hit@5)
| Kênh Truy xuất | Tier 1: Tên thuốc chuẩn | Tier 2: Lỗi gõ / Typo | Tier 3: Mô tả triệu chứng | Độ bền tổng thể |
| :--- | :---: | :---: | :---: | :--- |
| **Inverted Index** | **0.9943** | 0.5057 | 0.1609 | Sụp đổ ở Tier 3 |
| **Dense BGE-M3** | 0.0460 | 0.0345 | 0.0460 | Thấp đều do lỗi OCR mờ |
| **Tri-Modal Hybrid** | 0.9425 | **0.7356** | **0.4598** | **Bền vững nhất trên cả 3 tầng** |

---
*Tài liệu được khởi tạo và kiểm chứng tự động phục vụ bảo vệ Đồ án Tốt nghiệp năm 2026.*

