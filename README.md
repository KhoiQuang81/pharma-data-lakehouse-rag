# HỆ THỐNG TRUY XUẤT TĂNG CƯỜNG TẠO SINH ĐA PHƯƠNG THỨC Y KHOA (MULTIMODAL MEDICAL RAG)
## BẢN ĐỒ KIẾN TRÚC & HƯỚNG DẪN SOURCE CODE ĐỒ ÁN TỐT NGHIỆP

---

## 1. TỔNG QUAN HỆ THỐNG (SYSTEM OVERVIEW)

Hệ thống **Multimodal Medical RAG** được xây dựng nhằm giải quyết rào cản truy xuất thông tin lâm sàng phức tạp và bảo toàn định dạng bảng biểu, lưu đồ điều trị từ nguồn Dược thư Quốc gia Việt Nam cùng kho dữ liệu thương phẩm dược.

Hệ thống tích hợp 5 tầng công nghệ cốt lõi:
1. **Tầng Quản trị Vòng đời Dữ liệu (Data Lakehouse)**: Tổ chức 3 tầng Medallion (Bronze $\rightarrow$ Silver $\rightarrow$ Gold) trên MinIO và nén phân cột Apache Parquet.
2. **Tầng Thị giác Máy tính Phân đoạn Vĩ mô (Layout-Aware Macro-Segmentation)**: Kỹ thuật phân tích lược đồ chiếu đứng (Vertical Projection Profile) bóc tách bố cục 2 cột đặc thù và 3.609 vùng ảnh vĩ mô (Macro Crops).
3. **Mô hình Đồ thị Tri thức Neo Ngữ cảnh Tài liệu (Document Grounding Graph)**: Đồ thị 2 tầng trên Neo4j neo giữ 204.738 Chunks và 3.609 Images theo cấu trúc trang/văn bản.
4. **Động cơ Truy xuất Đa phương thức Lai (Hybrid Multimodal Retrieval Router)**: Kết hợp LLM Query Rewriter, BM25 Lexical, Dense Vector BGE-M3 (1024D), và cơ chế Late-Interaction MaxSim (ColPali/ColQwen2).
5. **Khung Đánh giá Benchmark SOTA Lâm sàng**: Bộ công cụ đo đạc định lượng độc lập trên các chỉ số nDCG@k, Recall@k, Hit@k, Faithfulness, Multi-hop.

---

## 2. CẤU TRÚC THƯ MỤC SOURCE CODE

```plaintext
e:\TLCN\RAG\
├── src/                                    # LÕI DỊCH VỤ VÀ THỰC NGHIỆM ĐỒ ÁN
│   ├── app.py                              # Giao diện Web Application (Streamlit/FastAPI)
│   ├── gold_text_pipeline.py               # Xây dựng bảng Gold Text Parquet từ Silver
│   ├── gold_image_pipeline.py              # Xây dựng bảng Gold Image Metadata & liên kết
│   ├── silver_pipeline.py                  # Pipeline lọc rác MD5, regex, khử trùng lặp Silver
│   ├── sync_knowledge_graph_layer2.py      # Đồng bộ đồ thị Neo4j Tầng 2 (Tri thức y khoa)
│   ├── sync_multimodal_to_neo4j.py         # Đồng bộ đồ thị Neo4j Tầng 1 (Neo ngữ cảnh ảnh/chunk)
│   ├── sync_qdrant_to_neo4j.py             # Đồng bộ liên kết Vector DB Qdrant sang Neo4j
│   ├── build_multimodal_image_index.py     # Tạo chỉ mục vector BGE-M3 cho kho ảnh vĩ mô
│   ├── eval_sota_models_adaptive.py        # Benchmark SOTA Text Retrieval (First-stage)
│   ├── eval_sota_models_adaptive_rewritten.py # Benchmark End-to-End tích hợp LLM Rewriter
│   ├── eval_sota_models_with_graph.py      # Benchmark kết hợp duyệt Đồ thị Neo4j (GraphRAG)
│   ├── eval_sota_models_non_lakehouse.py   # Benchmark đối chứng không qua Lakehouse Silver
│   ├── eval_image_retrieval_real_v3.py     # Benchmark truy xuất ảnh Tri-Modal Hybrid (Hit@k)
│   ├── eval_graphrag.py                    # Khung đánh giá suy luận đa chặng trên đồ thị
│   ├── scrapers/                           # Pipeline thu thập dữ liệu Dược phẩm
│   │   ├── pharmacity_scraper/             # Scraper Pharmacity (Bronze ingest)
│   │   └── msd_scraper/                    # Scraper cẩm nang MSD Manuals y khoa
│   └── ...                                 # Các module tiện ích sinh cặp truy vấn & dữ liệu
│
├── pipeline_xu_ly_va_danh_gia_anh/         # PIPELINE 12 BƯỚC COMPUTER VISION & EVAL ANH
│   ├── 01_split_columns_macro_segmentation.py  # Cắt 2 cột trang sách bằng Vertical Projection Profile
│   ├── 02_batch_surya_segmentation.py      # Phân tích bố cục tài liệu chuyên sâu bằng Surya
│   ├── 03_run_surya_layout.py              # Thực thi trích xuất layout vùng bảng biểu
│   ├── 04_surya_layout_gpu_colab.ipynb     # Notebook tăng tốc trích xuất layout trên Colab T4
│   ├── 05_build_multimodal_image_index.py  # Đánh chỉ mục vector đa phương thức cho vùng cắt
│   ├── 06_gold_image_pipeline.py           # Pipeline chuẩn hóa ảnh tầng Gold
│   ├── 07_sync_multimodal_to_neo4j.py      # Nạp node :Image và cạnh [:ILLUSTRATED_BY] vào Neo4j
│   ├── 08_eval_image_retrieval_real_v3.py  # Đo lường truy xuất ảnh thực tế trên tập truy vấn y khoa
│   ├── 09_eval_image_retrieval_benchmark.py # Benchmark tự động cho các tầng chỉ mục thị giác
│   ├── 10_eval_colpali_maxsim_colab.ipynb  # Thực nghiệm ColPali MaxSim đa vector trên GPU
│   ├── 11_eval_colqwen_maxsim.ipynb        # Thực nghiệm ColQwen2-VL MaxSim trên Colab/Kaggle
│   └── 12_eval_unified_multimodal_benchmark.py # Báo cáo hợp nhất chỉ số Text-Image-Graph
│
├── image_pipeline/                         # MODULE COMPUTER VISION CẮT ẢNH BẢO TOÀN CẤU TRÚC
│   └── split_columns.py                    # Thuật toán OpenCV quét rãnh trắng (Gutter Feasibility)
│
├── surya_layout/                           # QUẢN TRỊ LAYOUT BẢNG BIỂU & VÙNG QUAN TÂM
│   ├── batch_surya_segmentation.py         # Batch segmenting trên tài liệu quét
│   └── run_surya_layout.py                 # Runner phát hiện bbox Table/Figure
│
├── data/                                   # KHO DỮ LIỆU ĐÁNH GIÁ CHUẨN (BENCHMARK DATASETS)
│   ├── eval_dataset.json                   # 200 câu hỏi đánh giá lâm sàng 5 nhóm hoạt chất
│   ├── eval_graphrag_advanced.json         # Tập truy vấn đa chặng Graph traversal
│   ├── fda_contraindications.json          # Tập dữ liệu chống chỉ định FDA
│   └── mock_graph.json                     # Dữ liệu schema mẫu cho GraphRAG
│
├── docker-compose.yml                      # Cấu hình container hóa Qdrant, Neo4j, MinIO
├── requirements.txt                        # Danh mục thư viện Python dependencies
├── Bao_Cao_Do_An_MRAG.html                 # Báo cáo Khoa học Tổng kết Đồ án (Master Report)
├── danh_sach_file_code_lien_quan.html      # Bảng tra cứu trực quan các file code tương ứng báo cáo
└── so_do_do_thi_2_tang.html                # Sơ đồ tương tác cấu trúc đồ thị tri thức 2 tầng
```

---

## 3. ÁNH XẠ NGUỒN CODE VÀO 5 TẦNG KIẾN TRÚC HỆ THỐNG

### Tầng 1: Quản trị Vòng đời Dữ liệu (Data Lakehouse)
- **Scraper & Ingestion**:
  * [src/scrapers/pharmacity_scraper/crawler.py](file:///e:/TLCN/RAG/src/scrapers/pharmacity_scraper/crawler.py): Thu thập dữ liệu thương phẩm từ Pharmacity.
  * [src/scrapers/msd_scraper/](file:///e:/TLCN/RAG/src/scrapers/msd_scraper/): Thu thập cẩm nang y khoa lâm sàng MSD Manuals.
- **Tiền xử lý Silver & Khử trùng lặp**:
  * [src/silver_pipeline.py](file:///e:/TLCN/RAG/src/silver_pipeline.py): Lọc bỏ 47.663 đoạn văn bản rác thông qua mã băm MD5 và Regex, chuẩn hóa text lâm sàng.
- **Lưu trữ Gold Parquet**:
  * [src/gold_text_pipeline.py](file:///e:/TLCN/RAG/src/gold_text_pipeline.py): Đóng gói 202.910 đoạn văn bản sạch thành các phân vùng Snappy Parquet tối ưu I/O.
  * [src/gold_image_pipeline.py](file:///e:/TLCN/RAG/src/gold_image_pipeline.py): Lưu trữ metadata ảnh và tọa độ bounding box tương ứng.

### Tầng 2: Thị giác Máy tính & Phân đoạn Vĩ mô (Layout-Aware Segmentation)
- **Thuật toán chiếu đứng (Vertical Projection Profile)**:
  * [image_pipeline/split_columns.py](file:///e:/TLCN/RAG/image_pipeline/split_columns.py) & [pipeline_xu_ly_va_danh_gia_anh/01_split_columns_macro_segmentation.py](file:///e:/TLCN/RAG/pipeline_xu_ly_va_danh_gia_anh/01_split_columns_macro_segmentation.py): Quét mật độ pixel đen theo trục dọc để tìm đường rãnh trắng phân tách 2 cột (Gutter Check), chia tách chính xác 3.609 Macro Crops nguyên vẹn bảng biểu.
- **Bóc tách vùng chuyên sâu (Surya Layout)**:
  * [surya_layout/batch_surya_segmentation.py](file:///e:/TLCN/RAG/surya_layout/batch_surya_segmentation.py) & [pipeline_xu_ly_va_danh_gia_anh/03_run_surya_layout.py](file:///e:/TLCN/RAG/pipeline_xu_ly_va_danh_gia_anh/03_run_surya_layout.py): Nhận diện tọa độ vùng Bảng (Table), Sơ đồ (Figure) để lập chỉ mục chuyên biệt.

### Tầng 3: Đồ thị Tri thức Neo Ngữ cảnh Tài liệu (Neo4j Graph Engine)
- **Tầng 1 (Cấu trúc tài liệu - Grounding)**:
  * [src/sync_multimodal_to_neo4j.py](file:///e:/TLCN/RAG/src/sync_multimodal_to_neo4j.py): Tạo cấu trúc phân cấp `:Document` $\rightarrow$ `:Page` $\rightarrow$ `:Chunk` $\leftrightarrow$ `:Image` qua các quan hệ `[:CONTAINS]`, `[:NEXT_CHUNK]`, `[:ILLUSTRATED_BY]`.
- **Tầng 2 (Tri thức y khoa - Medical Knowledge)**:
  * [src/sync_knowledge_graph_layer2.py](file:///e:/TLCN/RAG/src/sync_knowledge_graph_layer2.py): Rút trích các thực thể y khoa (`:Drug`, `:ActiveIngredient`, `:Disease`, `:AdverseEffect`) và quan hệ tương tác `[:INTERACTS_WITH]`, `[:CONTRAINDICATED_FOR]`.
- **Đồng bộ hóa Vector DB**:
  * [src/sync_qdrant_to_neo4j.py](file:///e:/TLCN/RAG/src/sync_qdrant_to_neo4j.py): Neo giữ `point_id` của Qdrant trực tiếp vào thuộc tính của Node Neo4j.

### Tầng 4: Động cơ Truy xuất Lai Đa phương thức (Hybrid Retrieval Router)
- **Lập chỉ mục Dense & Lexical**:
  * [src/build_multimodal_image_index.py](file:///e:/TLCN/RAG/src/build_multimodal_image_index.py): Sinh vector nhúng BGE-M3 (1024 chiều) cho kho ảnh Macro Crops.
- **Truy xuất trực tiếp từ Pixel (Late-Interaction MaxSim)**:
  * [pipeline_xu_ly_va_danh_gia_anh/10_eval_colpali_maxsim_colab.ipynb](file:///e:/TLCN/RAG/pipeline_xu_ly_va_danh_gia_anh/10_eval_colpali_maxsim_colab.ipynb): Khảo sát cơ chế đa vector ColPali trên GPU Colab.
  * [pipeline_xu_ly_va_danh_gia_anh/11_eval_colqwen_maxsim.ipynb](file:///e:/TLCN/RAG/pipeline_xu_ly_va_danh_gia_anh/11_eval_colqwen_maxsim.ipynb): Thử nghiệm mô hình nền tảng ColQwen2-VL trên Kaggle/Colab.

### Tầng 5: Khung Đánh giá Thực nghiệm Lâm sàng (Clinical Evaluation Benchmarks)
- **Text Retrieval Benchmark**:
  * [src/eval_sota_models_adaptive.py](file:///e:/TLCN/RAG/src/eval_sota_models_adaptive.py): Đo lường độc lập 4 chiến lược: BM25 Lexical, Dense BGE-M3, Hybrid Reciprocal Rank Fusion (RRF), và Adaptive Dynamic Router.
  * [src/eval_sota_models_adaptive_rewritten.py](file:///e:/TLCN/RAG/src/eval_sota_models_adaptive_rewritten.py): Đo lường ảnh hưởng của module LLM Query Rewriting trên tập 200 câu hỏi chuẩn.
  * [src/eval_sota_models_non_lakehouse.py](file:///e:/TLCN/RAG/src/eval_sota_models_non_lakehouse.py): Thực nghiệm Ablation Study so sánh hiệu quả giữa việc có và không qua tầng lọc rác Lakehouse Silver.
- **GraphRAG Benchmark**:
  * [src/eval_sota_models_with_graph.py](file:///e:/TLCN/RAG/src/eval_sota_models_with_graph.py) & [src/eval_graphrag.py](file:///e:/TLCN/RAG/src/eval_graphrag.py): Đo lường năng lực suy luận bắc cầu (Multi-hop Reasoning) và triệt tiêu ảo giác (Faithfulness).
- **Image Retrieval Benchmark**:
  * [src/eval_image_retrieval_real_v3.py](file:///e:/TLCN/RAG/src/eval_image_retrieval_real_v3.py): Đánh giá Page Hit@k trên tập 348 queries thị giác phân tầng (50% Exact, 25% Typo, 25% Semantic).

---

## 4. HƯỚNG DẪN KHỞI CHẠY (QUICK START)

### 4.1. Khởi động Hạ tầng Docker
```bash
docker-compose up -d
```
Cụm dịch vụ bao gồm:
- **Qdrant Vector Database**: `http://localhost:6333`
- **Neo4j Graph Database**: `bolt://localhost:7687` (Web UI: `http://localhost:7474`)
- **MinIO Object Storage**: `http://localhost:9000` (Console: `http://localhost:9001`)

### 4.2. Cài đặt Môi trường Python
```bash
python -m venv .venv
source .venv/bin/activate  # Trên Linux/macOS
.venv\Scripts\activate     # Trên Windows
pip install -r requirements.txt
```

### 4.3. Chạy Đánh giá Benchmark Văn bản
```bash
python src/eval_sota_models_adaptive.py --dataset data/eval_dataset.json
python src/eval_sota_models_adaptive_rewritten.py --dataset data/eval_dataset.json
python src/eval_sota_models_with_graph.py --dataset data/eval_dataset.json
```

### 4.4. Chạy Đánh giá Truy xuất Hình ảnh
```bash
python src/eval_image_retrieval_real_v3.py
```

### 4.5. Xem Báo cáo Tổng thể
Mở file [Bao_Cao_Do_An_MRAG.html](file:///e:/TLCN/RAG/Bao_Cao_Do_An_MRAG.html) trên trình duyệt để theo dõi toàn bộ số liệu đo đạc, bảng thống kê và phân tích chi tiết của đồ án.
