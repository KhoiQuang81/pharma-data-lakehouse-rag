import urllib.request
import xml.etree.ElementTree as ET
import json
import os
import re

SITEMAP_INDEX = "https://www.pharmacity.vn/sitemaps/sitemaps.xml"
QUEUE_FILE = "url_queue_pharmacity.json"

def get_xml(url):
    print(f"Đang tải XML từ: {url}")
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    resp = urllib.request.urlopen(req)
    return ET.fromstring(resp.read())

def main():
    print("BƯỚC 1: Lấy sitemap index")
    root = get_xml(SITEMAP_INDEX)
    
    product_sitemaps = []
    for sitemap in root.findall("{http://www.sitemaps.org/schemas/sitemap/0.9}sitemap"):
        loc = sitemap.find("{http://www.sitemaps.org/schemas/sitemap/0.9}loc").text
        if "products" in loc:
            product_sitemaps.append(loc)
    
    print(f"Tìm thấy {len(product_sitemaps)} sitemap chứa sản phẩm.")
    
    # Load queue cũ
    if os.path.exists(QUEUE_FILE):
        with open(QUEUE_FILE, 'r', encoding='utf-8') as f:
            queue = json.load(f)
    else:
        queue = {"pending": {}, "done": {}, "failed": {}}
    
    urls_found = 0
    # Quét từng sitemap con
    for p_sitemap in product_sitemaps:
        p_root = get_xml(p_sitemap)
        for url_node in p_root.findall("{http://www.sitemaps.org/schemas/sitemap/0.9}url"):
            loc = url_node.find("{http://www.sitemaps.org/schemas/sitemap/0.9}loc").text
            
            # Chỉ cào thuốc (có chữ /thuoc/) hoặc tất cả sản phẩm? Đề cương nói tập trung danh mục Thuốc.
            # Tuy nhiên URL Pharmacity thường không có chữ /thuoc/, ví dụ: /panadol-extra-123.html
            # Ta lấy hết tạm thời, hoặc filter sau trong luồng cào
            if loc not in queue["pending"] and loc not in queue["done"] and loc not in queue["failed"]:
                queue["pending"][loc] = {"status": "pending", "added_at": "new"}
                urls_found += 1
                
    print(f"Phát hiện thêm {urls_found} URL sản phẩm mới.")
    print(f"Tổng pending: {len(queue['pending'])}")
    
    with open(QUEUE_FILE, 'w', encoding='utf-8') as f:
        json.dump(queue, f, ensure_ascii=False, indent=2)
    print(f"Đã lưu vào {QUEUE_FILE}")

if __name__ == "__main__":
    main()
