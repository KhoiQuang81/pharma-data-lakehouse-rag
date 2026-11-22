# BỘ KHUNG NỘI DUNG & HƯỚNG DẪN VIẾT BÁO CÁO ĐỒ ÁN
## CHƯƠNG 1: TỔNG QUAN VỀ BÀI TOÁN RAG VÀ TỔNG QUAN TÀI LIỆU
*(Dành riêng cho Đồ án: Hệ thống Hỗ trợ Tra cứu Dược thư Y khoa Đa phương thức - Multimodal Graph-Grounded RAG)*

---

## 1.1. ĐẶT VẤN ĐỀ VÀ BỐI CẢNH BÀI TOÁN

### 1.1.1. Thách thức của Mô hình Ngôn ngữ Lớn (LLM) trong Lĩnh vực Y - Dược
* **Hiện tượng ảo giác (Hallucination):** LLM sinh văn bản dựa trên xác suất từ tiếp theo, dễ bịa đặt phác đồ điều trị, liều dùng hoặc tương tác thuốc chết người.
* **Kiến thức bị đóng băng (Knowledge Cutoff):** LLM không tự cập nhật các văn bản dược thư, thông tư sửa đổi của Bộ Y tế.
* **Thiếu khả năng kiểm toán nguồn gốc (Lack of Audit Trail):** Bác sĩ/Dược sĩ không thể tin tưởng câu trả lời nếu không trích dẫn được trang số mấy trong Dược thư Quốc gia.
* **Dữ liệu đa phương thức phức tạp:** Dược thư Quốc gia Việt Nam 2022 gồm hàng ngàn trang tài liệu chứa công thức hóa học, bảng liều lượng theo độ tuổi, lưu đồ phác đồ điều trị mà hệ thống OCR bóc tách văn bản thô (plain text) làm vỡ cấu trúc.

### 1.1.2. Giải pháp RAG (Retrieval-Augmented Generation)
* Định nghĩa RAG: Kết hợp giữa bộ máy truy hồi thông tin (Retriever) và mô hình sinh ngôn ngữ (Generator).
* Vai trò trong y tế: Đóng vai trò là "cuốn sách mở" (open-book exam) cung cấp ngữ cảnh chính xác từ tài liệu thẩm định để LLM tổng hợp, loại bỏ ảo giác.

---

## 1.2. CÁC HƯỚNG TIẾP CẬN TRONG BÀI TOÁN RAG (TAXONOMY OF RAG)

Trình bày theo sự tiến hóa công nghệ từ cơ bản đến hiện đại:

```mermaid
graph TD
    A["Naive RAG (Truyền thống)"] --> B["Advanced RAG (Lai tạo & Tái xếp hạng)"]
    B --> C["Multimodal RAG (Đa phương thức - ColPali)"]
    B --> D["GraphRAG (Đồ thị tri thức & Phả hệ nguồn)"]
    C --> E["Đồ án: Multimodal Graph-Grounded RAG"]
    D --> E
```

### 1.2.1. Naive RAG (RAG Truyền thống)
* **Nguyên lý:** Cắt nhỏ văn bản (Chunking) $\rightarrow$ Nhúng vector (Embedding) $\rightarrow$ Lưu vào Vector DB $\rightarrow$ Truy vấn bằng Cosine Similarity $\rightarrow$ Nạp Top-K vào Prompt LLM.
* **Hạn chế trong y tế:** 
  * Mất từ khóa biệt dược hiếm (ví dụ mã thuốc, tên hoạt chất viết tắt).
  * Trôi ngữ cảnh (Context fragmentation).
  * Hoàn toàn bỏ sót bảng biểu và sơ đồ phác đồ điều trị dạng ảnh.

### 1.2.2. Advanced RAG (RAG Nâng cao: Hybrid Retrieval & Re-ranking)
* **Nguyên lý:** Kết hợp truy xuất từ khóa truyền thống (BM25 - Lexical) và truy xuất ngữ nghĩa vector (Dense Retrieval) qua thuật toán **Reciprocal Rank Fusion (RRF)**.
* **2-Stage Retrieval:** Giai đoạn 1 lọc thô Top 20/50 ứng viên $\rightarrow$ Giai đoạn 2 dùng **Cross-Encoder (Reranker)** chấm điểm tương quan cặp câu hỏi - tài liệu.

### 1.2.3. Multimodal RAG (RAG Đa phương thức trên Tài liệu Y khoa)
* **Tiếp cận cũ:** OCR nhận dạng chữ $\rightarrow$ RAG text. Nhược điểm: Lỗi chính tả y khoa, mất bảng biểu, sơ đồ.
* **Tiếp cận mới (ColPali / VLM):** Nhúng trực tiếp hình ảnh trang sách thành các vector đa điểm (Late-Interaction Multi-vector), cho phép hỏi bằng chữ nhưng truy xuất trúng trang ảnh gốc chứa phác đồ.

### 1.2.4. GraphRAG (RAG Tích hợp Đồ thị)
* Khắc phục nhược điểm "mù cấu trúc" của Vector DB phẳng.
* Kết hợp đồ thị phả hệ nguồn gốc (Provenance Graph) để truy vết 2-hop: `Chunk -> Document -> Source (Bộ Y tế)`.

---

## 1.3. TỔNG QUAN CÁC CÔNG TRÌNH NGHIÊN CỨU ĐIỂN HÌNH (LITERATURE REVIEW)

> [!NOTE]
> Trích dẫn đúng 6 công trình nền tảng và SOTA dưới đây theo chuẩn IEEE/APA.

### 1. Công trình Khai sinh Khái niệm RAG
* **Bài báo:** *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (NeurIPS 2020).
* **Tác giả:** Patrick Lewis, Ethan Perez, Douwe Kiela và cộng sự (Facebook AI Research / Meta AI, University College London, NYU).
* **Đóng góp:** Đề xuất khung kiến trúc RAG end-to-end đầu tiên, chứng minh kết hợp Retriever không tham số (non-parametric) với Generator tham số hóa (parametric) vượt trội hơn việc chỉ tăng số lượng tham số của mô hình.

### 2. Công trình Nền tảng về Vector Database & Dense Retrieval
* **Bài báo:** *Dense Passage Retrieval for Open-Domain Question Answering (DPR)* (EMNLP 2020).
* **Tác giả:** Vladimir Karpukhin, Barlas Oğuz, Sewon Min, Danqi Chen và cộng sự (Facebook AI Research, University of Washington, Princeton University).
* **Đóng góp:** Đặt nền móng cho các hệ thống Vector Database hiện đại (Qdrant, Milvus). Chứng minh kiến trúc 2 bộ mã hóa (Dual-Encoder) dùng BERT vượt qua BM25 trên các tập chuẩn hỏi đáp lớn.

### 3. Công trình Chuẩn Benchmark Đánh giá Hệ thống Truy hồi Thông tin (IR)
* **Bài báo:** *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models* (NeurIPS 2021 Datasets & Benchmarks Track).
* **Tác giả:** Nandan Thakur, Nils Reimers, Andreas Rücklé, Iryna Gurevych và cộng sự (UKP Lab, TU Darmstadt, University of Waterloo).
* **Đóng góp:** Tạo ra bộ 18 tập dữ liệu chuẩn đa lĩnh vực (bao gồm Y sinh BioASQ, COVID-19). Kết luận cốt lõi: BM25 vẫn cực mạnh ở từ khóa hiếm, và mô hình lai tạo **Hybrid + Re-ranking** là giải pháp tối ưu toàn diện nhất.

### 4. Thuật toán Hợp nhất Xếp hạng Lai tạo (Reciprocal Rank Fusion - RRF)
* **Bài báo:** *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Retrieval Methods* (ACM SIGIR 2009).
* **Tác giả:** Gordon V. Cormack, Charles L. A. Clarke, Stefan Büttcher (University of Waterloo).
* **Đóng góp:** Phát minh công thức $RRF\_Score(d) = \sum \frac{1}{k + r(d)}$. Không cần chuẩn hóa điểm số khác thang đo của BM25 và Cosine, giúp tăng nDCG từ 10% - 15% khi ghép nối 2 phương pháp.

### 5. Công trình Đột phá về Multimodal Document Retrieval (ColPali)
* **Bài báo:** *ColPali: Efficient Document Retrieval with Vision Language Models* (arXiv 2024 / HuggingFace).
* **Tác giả:** Manuel Faysse, Hugues Sibille, Tony Wu và nhóm tác giả ColPali.
* **Đóng góp:** Xóa bỏ hoàn toàn pipeline OCR truyền thống. Sử dụng Vision Language Model (PaliGemma) và cơ chế ColBERT Late-Interaction (MaxSim) để tìm kiếm trực tiếp trên hình ảnh tài liệu PDF, đạt SOTA trên tập chuẩn ViDoRe.

### 6. Công trình GraphRAG của Microsoft Research
* **Bài báo:** *From Local to Global: A Graph RAG Approach to Query-Focused Summarization* (arXiv 2024).
* **Tác giả:** Darren Edge, Ha Trinh, Newman Cheng và cộng sự (Microsoft Research).
* **Đóng góp:** Chứng minh Vector RAG thất bại ở các câu hỏi mang tính tổng quan toàn cục (Global Sensemaking) và suy luận đa chặng (Multi-hop Reasoning). Đồ thị tri thức giúp chống ảo giác và nâng cao độ trung thực (Faithfulness).

---

## 1.4. BẢNG SO SÁNH TỔNG HỢP CÁC NGHIÊN CỨU

| Hướng tiếp cận | Công trình tiêu biểu | Ưu điểm | Nhược điểm trong Y tế | Áp dụng vào Đồ án |
| :--- | :--- | :--- | :--- | :--- |
| **Lexical Search (BM25)** | Robertson et al. (Okapi), Thakur et al. (BEIR 2021) | Bắt chính xác 100% tên biệt dược, mã số thuốc hiếm; tốc độ tính toán nhanh. | Không hiểu từ đồng nghĩa, viết tắt; bỏ sót ngữ cảnh ngữ nghĩa. | Làm nhánh truy hồi từ khóa (Lexical Branch) trong Hybrid pipeline. |
| **Dense Vector Retrieval** | Karpukhin et al. (DPR 2020) | Hiểu ngữ cảnh, diễn đạt tương đương của triệu chứng bệnh; tốc độ tìm kiếm Cosine cao (285 ms). | Dễ nhầm lẫn giữa các thuốc có tên tương tự nhau; cần tài nguyên lưu trữ vector. | Sử dụng mô hình `BGE-M3` chuyên y tế tiếng Việt lưu trữ trên Qdrant Server. |
| **Hybrid & Re-ranking** | Cormack et al. (RRF 2009), Nogueira et al. (Cross-Encoder) | Tối ưu toàn diện cả nDCG và Recall (Recall@10 đạt **99.0%** trên tập test thực tế). | Tăng độ trễ do phải chạy thêm mô hình Re-ranker. | Kiến trúc truy xuất 2 tầng (2-Stage Retrieval) cốt lõi của đồ án. |
| **Vision-Language RAG** | Faysse et al. (ColPali 2024) | Giữ nguyên 100% hình ảnh sơ đồ phác đồ, bảng liều dùng y khoa phức tạp. | Yêu cầu bộ nhớ GPU lớn khi sinh embedding đa vector. | Pipeline xử lý 1.703 trang ảnh Dược thư sạch (lọc bìa, mục lục). |
| **Graph-based RAG** | Edge et al. (Microsoft 2024) | Truy vết nguồn gốc (Audit trail), chống ảo giác, kiểm soát tính toàn vẹn dữ liệu. | Chi phí xây dựng Entity-Graph phức tạp. | Xây dựng đồ thị phả hệ nguồn (Provenance Graph) trên Neo4j kiểm soát 250k chunks. |

---

## 1.5. KHOẢNG TRỐNG NGHIÊN CỨU & ĐÓNG GÓP CỦA ĐỀ TÀI

### 1.5.1. Khoảng trống Nghiên cứu (Research Gaps)
1. **Khoảng trống Đa phương thức:** Đa số các hệ thống RAG y tế tiếng Việt hiện tại chỉ xử lý văn bản thô (plain text cào từ web), hoàn toàn bỏ quên dạng biểu diễn sơ đồ/bảng của Dược thư gốc.
2. **Khoảng trống Tính minh bạch nguồn gốc:** Flat Vector RAG truyền thống trả về đoạn văn bản nhưng không có cơ chế đối chiếu đa nguồn (Multi-source verification) để cảnh báo thông tin lấy từ web thương mại hay tài liệu Bộ Y tế.
3. **Khoảng trống Đánh giá thực nghiệm công bằng:** Nhiều nghiên cứu chỉ đánh giá chung chung, thiếu tập kiểm chuẩn nghiêm ngặt (Strict Relevance matching đồng thời cả Hoạt chất và Khía cạnh lâm sàng).

### 1.5.2. Đóng góp Cốt lõi của Đề tài (Contributions)
1. **Xây dựng kho dữ liệu Y - Dược chuẩn hóa:** Xử lý và lọc sạch 1.703 trang chuẩn y khoa Dược thư Quốc gia Việt Nam 2022 và hơn 250.000 chunks y tế liên kết đa nguồn.
2. **Kiến trúc Hybrid Retrieval 2 tầng SOTA:** Kết hợp BM25 chuẩn hóa tiếng Việt + BGE-M3 + RRF + Cross-Encoder Reranker, đạt Recall@10 = **99.0%** và nDCG@10 = **0.8616**.
3. **Hệ thống Kiểm định Đồ thị Neo4j (Graph Provenance):** Cung cấp khả năng truy vết xuất xứ 2-hop (Multi-hop Traceability = **100%**) và đối chiếu đa nguồn chống tin giả với độ trễ chỉ **4.8 ms**.
4. **Quy trình Thực nghiệm Khoa học Minh bạch:** Cung cấp bộ benchmark 200 câu hỏi test thực tế với tiêu chí chấm điểm khắt khe (Strict Relevance), không ngụy tạo kết quả.
