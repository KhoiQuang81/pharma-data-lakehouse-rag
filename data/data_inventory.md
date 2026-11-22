# Thống kê Dữ liệu Data Lakehouse (Tầng Bronze)

Dưới đây là bảng kiểm kê chi tiết toàn bộ dữ liệu thô (Raw Data) hiện đang có trong thư mục data của đồ án:

## 1. Nguồn Dữ Liệu Web (Scraped JSON)

Đây là các dữ liệu văn bản bán cấu trúc (HTML/JSON) được cào từ các trang y tế uy tín, chuẩn bị cho xử lý Text Embedding (BGE-M3):

| Nguồn Dữ Liệu | Số lượng bài (Files) | Trạng thái | Ghi chú |
| :--- | :--- | :--- | :--- |
| **Pharmacity** | 7.210 file | Hoàn thành | Dữ liệu sản phẩm thuốc, thực phẩm chức năng. |
| **Nhà thuốc Long Châu** | 5.783 file | Hoàn thành | Dữ liệu phong phú về toa thuốc và mô tả chi tiết. |
| **MSD Manuals** | 2.589 file | Hoàn thành | Phiên bản chuyên gia (Professional), kiến thức lâm sàng. |
| **Thuốc Biệt Dược** | 734 file | Đang cập nhật | Dữ liệu dược lý sâu về các loại biệt dược. |

**Tổng cộng Web Data:** Hơn **16.316 bài viết Y khoa**.

---

## 2. Nguồn Dữ Liệu Sách (PDF Images)

Đây là dữ liệu phi cấu trúc chứa nhiều bảng biểu phức tạp, chuẩn bị cho xử lý Vision Embedding (ColPali):

| Nguồn Dữ Liệu | Số lượng ảnh (Trang) | Trạng thái | Ghi chú |
| :--- | :--- | :--- | :--- |
| **Dược Thư Quốc Gia 2022** | 1.828 file | Hoàn thành | Toàn bộ 1.828 trang sách đã được cắt thành ảnh PNG chất lượng cao, giữ nguyên layout bảng biểu. |

---

## 3. Các File Rời Rạc Khác
Ngoài ra còn có **10 file lẻ** nằm ở thư mục gốc data/ (Ví dụ: ocr_results.json lưu trữ metadata của Dược Thư).

> Ghi chú: Tổng dung lượng dữ liệu và sự đa dạng định dạng (JSON, Ảnh PNG) rất phù hợp để chứng minh hiệu quả của kiến trúc Medallion Lakehouse đa phương thức (MRAG).
