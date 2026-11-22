import json
import os
import time
import random
import urllib.request
import hashlib
from datetime import datetime
from bs4 import BeautifulSoup

QUEUE_FILE = "url_queue_pharmacity.json"
BRONZE_DIR = "bronze/pharmacity"

os.makedirs(BRONZE_DIR, exist_ok=True)

def fetch_html(url):
    req = urllib.request.Request(url, headers={
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/114.0.0.0 Safari/537.36',
        'Accept': 'text/html,application/xhtml+xml',
    })
    try:
        html = urllib.request.urlopen(req).read().decode('utf-8')
        return html
    except Exception as e:
        print(f"Lỗi tải {url}: {e}")
        return None

def process_url(url, queue):
    print(f"Đang cào: {url}")
    
    html = fetch_html(url)
    if not html:
        queue["pending"][url]["status"] = "failed"
        queue["pending"][url]["error"] = "Failed to fetch HTML"
        queue["failed"][url] = queue["pending"].pop(url)
        return False
        
    soup = BeautifulSoup(html, 'html.parser')
    
    try:
        # Bóc tách tên thuốc từ thẻ H1
        h1_tag = soup.find('h1')
        title = h1_tag.text.strip() if h1_tag else "N/A"
        
        # Ở tầng Bronze, ta ưu tiên lưu toàn bộ nội dung HTML sạch
        # Việc bóc tách chi tiết (thành phần, công dụng) sẽ được làm ở script 03_silver_processing.py
    except Exception as e:
        print(f"Lỗi parse HTML: {e}")
        title = "N/A"
        
    sku = hashlib.md5(url.encode()).hexdigest()[:8]
    
    # Đóng gói Bronze Schema
    record = {
        "source_name": "Pharmacity",
        "trust_score": 0.75,
        "source_url": url,
        "ingestion_timestamp": datetime.utcnow().isoformat() + "Z",
        "file_hash": hashlib.sha256(html.encode('utf-8')).hexdigest(),
        "raw_data": {
            "sku": sku,
            "title": title,
            # Xóa bớt script, css thừa để file nhẹ hơn, chỉ lưu thẻ body
            "html_content": str(soup.body) if soup.body else html
        }
    }
    
    # Lưu file
    file_path = os.path.join(BRONZE_DIR, f"product_{sku}.json")
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(record, f, ensure_ascii=False)
        
    # Cập nhật Queue
    queue["pending"][url]["status"] = "done"
    queue["done"][url] = queue["pending"].pop(url)
    
    return True

def main():
    if not os.path.exists(QUEUE_FILE):
        print("Chưa có url_queue_pharmacity.json. Hãy chạy 01_discover_urls.py trước.")
        return
        
    with open(QUEUE_FILE, 'r', encoding='utf-8') as f:
        queue = json.load(f)
        
    pending_urls = list(queue.get("pending", {}).keys())
    print(f"Còn {len(pending_urls)} URL cần cào.")
    
    for url in pending_urls:
        success = process_url(url, queue)
        
        # Lưu queue liên tục để resume an toàn
        with open(QUEUE_FILE, 'w', encoding='utf-8') as f:
            json.dump(queue, f, ensure_ascii=False, indent=2)
            
        # Nghỉ ngẫu nhiên lịch sự (Polite scraping)
        delay = random.uniform(3, 6)
        print(f"Nghỉ {delay:.2f} giây...\n")
        time.sleep(delay)

if __name__ == "__main__":
    main()
