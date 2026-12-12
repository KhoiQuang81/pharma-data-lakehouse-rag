# -*- coding: utf-8 -*-
"""
Thực nghiệm Pilot LlamaParse trên các trang bảng biểu khó của Dược thư Quốc gia Việt Nam 2022.
So sánh trực tiếp Trước (OCR cục bộ cũ) vs. Sau (LlamaParse Markdown giữ cấu trúc bảng).
API Key được đọc từ biến môi trường hoặc tệp .env (không ghi cứng trong mã nguồn).
"""
import io
import json
import os
import re
import sys
import time
from pathlib import Path
from llama_cloud import LlamaCloud

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

BASE_DIR = Path(r"E:\TLCN\RAG")
SURYA_DIR = BASE_DIR / "surya_layout"
CROPS_META = SURYA_DIR / "layout_crops_metadata.jsonl"
OCR_PATH = BASE_DIR / "data" / "ocr_results.json"
OUT_JSON = BASE_DIR / "data" / "llamaparse_pilot_results.json"
ENV_PATH = BASE_DIR / ".env"


def load_api_key() -> str:
    key = os.environ.get("LLAMA_CLOUD_API_KEY", "").strip()
    if key:
        return key
    if ENV_PATH.exists():
        for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("LLAMA_CLOUD_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("Missing LLAMA_CLOUD_API_KEY in environment or .env")


DOSAGE_RE = re.compile(
    r"\b\d+(?:[.,]\d+)?\s*(?:mg|g|mcg|µg|ml|mL|IU|UI|giờ|ngày|tuần|kg|m2|lần|%)\b",
    flags=re.IGNORECASE,
)


def count_md_table_rows(text: str) -> int:
    rows = 0
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("|") and s.endswith("|") and s.count("|") >= 3:
            # skip pure separator line |---|---|
            if not re.fullmatch(r"[\|\s:\-]+", s):
                rows += 1
    return rows


def count_html_table_rows(text: str) -> int:
    return len(re.findall(r"<tr\b", text, flags=re.IGNORECASE))


def analyze_text(text: str) -> dict:
    md_rows = count_md_table_rows(text)
    html_rows = count_html_table_rows(text)
    table_rows = max(md_rows, html_rows)
    dosages = DOSAGE_RE.findall(text)
    return {
        "char_count": len(text.strip()),
        "has_structured_table": table_rows >= 2,
        "table_rows": table_rows,
        "dosage_tokens": len(dosages),
        "dosage_examples": dosages[:8],
    }


def select_hard_table_crops(crops: list, ocr_data: dict, limit: int = 6) -> list:
    candidates = []
    for c in crops:
        if c.get("label") != "Table":
            continue
        img_path = SURYA_DIR / c["crop_path"]
        if not img_path.exists():
            continue
        sp = c["source_page"]
        ocr_txt = ocr_data.get(sp, "")
        dims = c.get("crop_dimensions", [0, 0])
        area = dims[0] * dims[1]
        # Prefer substantial clinical tables containing dosage/drug terms
        dosage_hits = len(DOSAGE_RE.findall(ocr_txt))
        score = area / 1e5 + dosage_hits * 3
        candidates.append((score, c, img_path, ocr_txt))
    candidates.sort(key=lambda x: x[0], reverse=True)
    # Pick diverse pages (unique source_page)
    picked = []
    seen_pages = set()
    for score, c, img_path, ocr_txt in candidates:
        sp = c["source_page"]
        if sp in seen_pages:
            continue
        seen_pages.add(sp)
        picked.append((c, img_path, ocr_txt))
        if len(picked) >= limit:
            break
    return picked


def main():
    api_key = load_api_key()
    crops = [json.loads(l) for l in CROPS_META.read_text(encoding="utf-8").splitlines() if l.strip()]
    ocr_data = json.loads(OCR_PATH.read_text(encoding="utf-8"))

    picked = select_hard_table_crops(crops, ocr_data, limit=6)
    print("=" * 92)
    print(f"PILOT LLAMAPARSE TRÊN {len(picked)} BẢNG KHÓ DƯỢC THƯ QUỐC GIA VIỆT NAM 2022")
    print("=" * 92)

    client = LlamaCloud(api_key=api_key)

    results = []
    for idx, (c, img_path, ocr_txt) in enumerate(picked, 1):
        print(f"\n[{idx}/{len(picked)}] Đang gửi LlamaParse v2 (agentic): {c['crop_filename']} ({c['crop_dimensions']})...")
        old_metrics = analyze_text(ocr_txt)
        t0 = time.time()
        res = client.parsing.parse(
            upload_file=img_path,
            tier="agentic",
            version="latest",
            expand=["markdown"],
        )
        dt = time.time() - t0
        pages = getattr(getattr(res, "markdown", None), "pages", None) or []
        lp_md = "\n\n".join(getattr(p, "markdown", "") or "" for p in pages).strip()
        new_metrics = analyze_text(lp_md)

        print(
            f"   • OCR cũ    : table={old_metrics['has_structured_table']} "
            f"(rows={old_metrics['table_rows']}), dosage_tokens={old_metrics['dosage_tokens']}, chars={old_metrics['char_count']}"
        )
        print(
            f"   • LlamaParse: table={new_metrics['has_structured_table']} "
            f"(rows={new_metrics['table_rows']}), dosage_tokens={new_metrics['dosage_tokens']}, chars={new_metrics['char_count']}, time={dt:.2f}s"
        )
        results.append({
            "index": idx,
            "crop_id": c["crop_id"],
            "source_page": c["source_page"],
            "crop_filename": c["crop_filename"],
            "crop_dimensions": c["crop_dimensions"],
            "latency_sec": round(dt, 2),
            "old_ocr_metrics": old_metrics,
            "llamaparse_metrics": new_metrics,
            "old_ocr_snippet": ocr_txt[:700],
            "llamaparse_markdown": lp_md[:2500],
        })

    n = len(results)
    summary = {
        "total_tables_tested": n,
        "old_ocr_structured_table_rate": round(sum(1 for r in results if r["old_ocr_metrics"]["has_structured_table"]) / n, 4),
        "llamaparse_structured_table_rate": round(sum(1 for r in results if r["llamaparse_metrics"]["has_structured_table"]) / n, 4),
        "old_ocr_total_table_rows": sum(r["old_ocr_metrics"]["table_rows"] for r in results),
        "llamaparse_total_table_rows": sum(r["llamaparse_metrics"]["table_rows"] for r in results),
        "old_ocr_total_dosage_tokens": sum(r["old_ocr_metrics"]["dosage_tokens"] for r in results),
        "llamaparse_total_dosage_tokens": sum(r["llamaparse_metrics"]["dosage_tokens"] for r in results),
        "avg_latency_sec": round(sum(r["latency_sec"] for r in results) / n, 2),
    }

    payload = {"summary": summary, "samples": results}
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 92)
    print("TỔNG KẾT PILOT LLAMAPARSE VS OCR CŨ:")
    print(f"  • Giữ cấu trúc bảng Markdown : OCR cũ = {summary['old_ocr_structured_table_rate']*100:.1f}% ({summary['old_ocr_total_table_rows']} dòng)  →  LlamaParse = {summary['llamaparse_structured_table_rate']*100:.1f}% ({summary['llamaparse_total_table_rows']} dòng)")
    print(f"  • Tổng biểu thức liều/đơn vị : OCR cũ = {summary['old_ocr_total_dosage_tokens']}  →  LlamaParse = {summary['llamaparse_total_dosage_tokens']}")
    print(f"  • Độ trễ trung bình / bảng   : {summary['avg_latency_sec']:.2f} giây")
    print(f"  • Đã lưu log đầy đủ tại      : {OUT_JSON}")
    print("=" * 92)


if __name__ == "__main__":
    main()
