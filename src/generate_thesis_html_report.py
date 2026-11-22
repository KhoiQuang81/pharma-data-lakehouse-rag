# ====================================================================
# BUILDER: CHUYỂN ĐỔI BÁO CÁO ĐỒ ÁN SANG HTML TOÀN DIỆN & CẬP NHẬT KẾT QUẢ MỚI
# Nguồn: Bao_Cao_Khoa_Hoc_MRAG.md & Bao_Cao_Do_An_MRAG.docx
# Đích: Bao_Cao_Do_An_MRAG.html
# ====================================================================

import os
import sys
import io
import re

if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE_DIR = r'e:\TLCN\RAG'
MD_PATH = os.path.join(BASE_DIR, 'Bao_Cao_Khoa_Hoc_MRAG.md')
SVG_PATH = os.path.join(BASE_DIR, 'so_do_kien_truc_2_tang.svg')
OUT_HTML = os.path.join(BASE_DIR, 'Bao_Cao_Do_An_MRAG.html')

def read_file(path):
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()

def parse_markdown_to_html(md_content, svg_content):
    lines = md_content.split('\n')
    html_out = []
    toc_items = []
    
    in_table = False
    table_rows = []
    
    in_code = False
    code_lines = []
    code_lang = ""

    header_counter = 0

    def flush_table():
        nonlocal in_table, table_rows
        if not table_rows:
            in_table = False
            return
        html_table = ['<div class="table-container"><table>']
        # Check if first row is header
        if len(table_rows) >= 2 and set(table_rows[1].replace('|', '').replace('-', '').replace(':', '').strip()) == set():
            headers = [c.strip() for c in table_rows[0].split('|')[1:-1]]
            html_table.append('<thead><tr>')
            for h in headers:
                html_table.append(f'<th>{format_inline(h)}</th>')
            html_table.append('</tr></thead><tbody>')
            body_rows = table_rows[2:]
        else:
            html_table.append('<tbody>')
            body_rows = table_rows

        for r in body_rows:
            cells = [c.strip() for c in r.split('|')[1:-1]]
            if not cells or all(c == '' for c in cells):
                continue
            # check highlight row
            is_highlight = any(k in r for k in ['Hybrid Fusion', 'Đồ án đề xuất', 'Tri-Modal', 'Đồ Án Neo4j', 'Mô hình 2:'])
            row_cls = ' class="highlight-row"' if is_highlight else ''
            html_table.append(f'<tr{row_cls}>')
            for c in cells:
                html_table.append(f'<td>{format_inline(c)}</td>')
            html_table.append('</tr>')

        html_table.append('</tbody></table></div>')
        html_out.append('\n'.join(html_table))
        table_rows = []
        in_table = False

    def flush_code():
        nonlocal in_code, code_lines, code_lang
        raw_code = '\n'.join(code_lines)
        raw_code = raw_code.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
        html_out.append(f'<pre><code class="language-{code_lang}">{raw_code}</code></pre>')
        code_lines = []
        in_code = False
        code_lang = ""

    def format_inline(text):
        # 1. Bao ve cong thuc toan hoc $...$
        math_tokens = []
        def math_repl(m):
            math_tokens.append(m.group(1))
            return f"__MATH_TOKEN_{len(math_tokens)-1}__"
        text = re.sub(r"\$(.*?)\$", math_repl, text)
        # Bold + Italic
        text = re.sub(r"\*\*\*(.*?)\*\*\*", r"<strong><em>\1</em></strong>", text)
        # Bold
        text = re.sub(r"\*\*(.*?)\*\*", r"<strong>\1</strong>", text)
        # Italic
        text = re.sub(r"\*(.*?)\*", r"<em>\1</em>", text)
        # Inline code
        text = re.sub(r"`(.*?)`", r"<code>\1</code>", text)
        # Phuc hoi cong thuc toan hoc KaTeX
        for i, m_content in enumerate(math_tokens):
            text = text.replace(f"__MATH_TOKEN_{i}__", f'<span class="math-tex">\\({m_content}\\)</span>')
        return text

    idx = 0
    while idx < len(lines):
        line = lines[idx]
        stripped = line.strip()

        # Handle Code Block
        if stripped.startswith('```'):
            if in_table:
                flush_table()
            if in_code:
                flush_code()
            else:
                in_code = True
                code_lang = stripped[3:].strip()
                code_lines = []
            idx += 1
            continue

        if in_code:
            code_lines.append(line)
            idx += 1
            continue

        # Handle Markdown Table
        if stripped.startswith('|') and stripped.endswith('|'):
            in_table = True
            table_rows.append(stripped)
            idx += 1
            continue
        elif in_table:
            flush_table()

        # Empty line
        if not stripped:
            idx += 1
            continue

        # Horizontal Rule - Bỏ hoàn toàn nét gạch ngang theo chuẩn Word học thuật
        if stripped in ['---', '***', '___', r'\newpage']:
            idx += 1
            continue

        # Blockquote
        if stripped.startswith('>'):
            b_text = stripped[1:].strip()
            # Check alert type
            alert_class = "callout-info"
            if "LỖ HỔNG" in b_text or "NGUY CƠ" in b_text or "CẢNH BÁO" in b_text:
                alert_class = "callout-danger"
            elif "ĐỘT PHÁ" in b_text or "THÀNH TỰU" in b_text:
                alert_class = "callout-success"
            elif "LƯU Ý" in b_text or "ĐÁNH ĐỔI" in b_text:
                alert_class = "callout-warning"
            
            html_out.append(f'<div class="callout {alert_class}"><p>{format_inline(b_text)}</p></div>')
            idx += 1
            continue

        # Table Captions (Bảng X.Y: ...)
        if stripped.lower().startswith(('#### bảng ', '### bảng ')):
            cap_text = stripped.lstrip('#').strip()
            html_out.append(f'<div class="table-caption">{format_inline(cap_text)}</div>')
            idx += 1
            continue

        # Headings
        if stripped.startswith('#'):
            level = len(re.match(r'^#+', stripped).group(0))
            h_text = stripped[level:].strip()
            header_counter += 1
            h_id = f"heading-{header_counter}"
            
            # Map into clean anchor if standard chapter
            if "CHƯƠNG" in h_text:
                chap_match = re.search(r'CHƯƠNG\s+(\d+)', h_text)
                if chap_match:
                    h_id = f"chuong-{chap_match.group(1)}"
            elif "TÓM TẮT" in h_text:
                h_id = "tom-tat"
            elif "TỪ VIẾT TẮT" in h_text:
                h_id = "tu-viet-tat"
            elif "TÀI LIỆU THAM KHẢO" in h_text:
                h_id = "tai-lieu-tham-khao"

            if level in [1, 2, 3]:
                toc_items.append({
                    'id': h_id,
                    'text': h_text,
                    'level': level
                })

            html_out.append(f'<h{level} id="{h_id}">{format_inline(h_text)}</h{level}>')
            idx += 1
            continue

        # Lists
        if stripped.startswith(('- ', '* ')):
            item_text = stripped[2:].strip()
            html_out.append(f'<ul><li>{format_inline(item_text)}</li></ul>')
            idx += 1
            continue
        elif re.match(r'^\d+\.\s+', stripped):
            m = re.match(r'^\d+\.\s+', stripped)
            item_text = stripped[len(m.group(0)):].strip()
            html_out.append(f'<ol><li>{format_inline(item_text)}</li></ol>')
            idx += 1
            continue

        # Math display block $$...$$ (don dong hoac da dong)
        if stripped.startswith("$$"):
            if stripped.endswith("$$") and len(stripped) > 2:
                tex = stripped[2:-2].strip()
                html_out.append(f'<div class="math-display">\\[{tex}\\]</div>')
                idx += 1
                continue
            else:
                math_lines = [stripped[2:]]
                idx += 1
                while idx < len(lines):
                    cur_line = lines[idx].strip()
                    if cur_line.endswith("$$"):
                        math_lines.append(cur_line[:-2])
                        idx += 1
                        break
                    else:
                        math_lines.append(cur_line)
                        idx += 1
                tex = " ".join(math_lines).strip()
                html_out.append(f'<div class="math-display">\\[{tex}\\]</div>')
                continue

        # Regular Paragraph
        html_out.append(f'<p>{format_inline(stripped)}</p>')
        idx += 1

    if in_table:
        flush_table()
    if in_code:
        flush_code()

    raw_html = '\n'.join(html_out)

    # Clean up consecutive ul / ol
    raw_html = raw_html.replace('</ul>\n<ul>', '')
    raw_html = raw_html.replace('</ol>\n<ol>', '')

    return raw_html, toc_items

def inject_updated_achievements(html_body, svg_content):
    """
    Chèn sơ đồ SVG Kiến trúc Đồ thị Neo4j 2 Tầng vào Mục 3.4
    """
    svg_block = f"""
    <div class="svg-container">
        <h4 style="text-align: center; margin-bottom: 15px; color: #000000;">Hình 3.4: Sơ đồ Kiến trúc Đồ thị Tri thức Y tế 2 Tầng và Cầu nối Provenance Bridge</h4>
        {svg_content}
    </div>
    """
    match = re.search(r'(<h3[^>]*>3\.4\..*?</h3>\s*(?:<div class="callout.*?</div>\s*)?)', html_body, re.DOTALL)
    if match:
        html_body = html_body[:match.end()] + '\n' + svg_block + '\n' + html_body[match.end():]
    return html_body

def build_full_html():
    print(">> Đang nạp tài liệu tổng thể...")
    md_content = read_file(MD_PATH)
    svg_content = read_file(SVG_PATH)

    # Loại bỏ phần trang bìa markdown ban đầu (trước \newpage) vì đã có .cover-border
    if r'\newpage' in md_content:
        body_md = md_content.split(r'\newpage', 1)[1]
    else:
        body_md = md_content

    print(">> Đang phân tích Markdown và cấu trúc thành HTML...")
    html_body, toc_items = parse_markdown_to_html(body_md, svg_content)

    print(">> Đang cập nhật những thành tựu mới nhất (Đồ thị 2 tầng SVG)...")
    html_body = inject_updated_achievements(html_body, svg_content)

    # Build Sidebar TOC
    toc_html = ['<ul class="toc-list">']
    for item in toc_items:
        cls = f"toc-level-{item['level']}"
        item_id = item['id']
        item_txt = item['text']
        toc_html.append(f'<li class="{cls}"><a href="#{item_id}">{item_txt}</a></li>')
    toc_html.append('</ul>')
    toc_string = '\n'.join(toc_html)

    # HTML Shell formatted as Word Document (Times New Roman, 13pt, Black text, A4 paper layout)
    full_html = f"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Đồ án Tốt nghiệp: Multimodal RAG & Data Lakehouse Y Dược</title>
  
  <!-- KaTeX Math Rendering -->
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.8/dist/katex.min.css">
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.8/dist/katex.min.js"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.8/dist/contrib/auto-render.min.js"
    onload="renderMathInElement(document.body, {{delimiters: [
      {{left: '$$', right: '$$', display: true}},
      {{left: '\\\\[', right: '\\\\]', display: true}},
      {{left: '$', right: '$', display: false}},
      {{left: '\\\\(', right: '\\\\)', display: false}}
    ]}});"></script>

  <style>
    /* ====================================================================
       CHUẨN ĐỊNH DẠNG VĂN BẢN WORD LUẬN VĂN TỐT NGHIỆP:
       - Font chữ: Times New Roman
       - Cỡ chữ nội dung: 13pt
       - Màu chữ: Đen hoàn toàn (#000000)
       - Giãn dòng: 1.4 - 1.5 line
       - Lề trang chuẩn A4: Trái 3cm, Phải 2cm, Trên 2cm, Dưới 2cm
       ==================================================================== */
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    html {{ scroll-behavior: smooth; }}
    
    body {{
      font-family: 'Times New Roman', Times, serif;
      font-size: 13pt;
      color: #000000;
      background-color: #d1d5db; /* Nền bàn làm việc xám nhẹ như MS Word */
      line-height: 1.45;
      margin: 0;
      padding: 20px 0;
    }}

    /* Container trang giấy Word A4 */
    .word-page-container {{
      max-width: 860px; /* Kích thước tương đương bề rộng A4 zoom chuẩn */
      margin: 20px auto 40px auto;
      background: #ffffff;
      /* Chuẩn căn lề văn bản tốt nghiệp Việt Nam: Trên 2cm, Dưới 2cm, Trái 3cm, Phải 2cm */
      padding: 75px 75px 75px 95px;
      box-shadow: 0 0 18px rgba(0, 0, 0, 0.2);
      border: 1px solid #cbd5e1;
      border-radius: 2px;
      position: relative;
    }}

    /* Floating Navigation TOC (Nổi bên trái màn hình không ảnh hưởng trang in) */
    .floating-toc-btn {{
      position: fixed;
      top: 20px;
      left: 20px;
      z-index: 1000;
      background: #1e293b;
      color: #ffffff;
      border: 1px solid #475569;
      border-radius: 6px;
      padding: 8px 14px;
      font-family: 'Times New Roman', Times, serif;
      font-size: 11pt;
      cursor: pointer;
      box-shadow: 0 2px 8px rgba(0,0,0,0.2);
    }}
    .floating-sidebar {{
      position: fixed;
      top: 60px;
      left: 20px;
      width: 290px;
      max-height: 80vh;
      background: #ffffff;
      border: 1px solid #94a3b8;
      border-radius: 6px;
      padding: 16px;
      overflow-y: auto;
      z-index: 999;
      box-shadow: 0 4px 20px rgba(0,0,0,0.15);
      font-size: 11pt;
      display: none; /* Mở khi ấn nút */
    }}
    .floating-sidebar h4 {{
      font-size: 12pt;
      font-weight: bold;
      margin-bottom: 10px;
      border-bottom: 1px solid #cbd5e1;
      padding-bottom: 6px;
      text-align: center;
      text-transform: uppercase;
    }}
    .toc-list {{
      list-style: none;
      padding: 0;
      margin: 0;
    }}
    .toc-list li {{
      margin-bottom: 5px;
      line-height: 1.3;
    }}
    .toc-list a {{
      color: #000000;
      text-decoration: none;
      display: block;
      padding: 3px 6px;
      border-radius: 4px;
    }}
    .toc-list a:hover {{
      background: #e2e8f0;
      text-decoration: underline;
    }}
    .toc-level-1 {{ font-weight: bold; margin-top: 10px; }}
    .toc-level-2 {{ padding-left: 12px; font-weight: normal; }}
    .toc-level-3 {{ padding-left: 24px; font-size: 10pt; font-style: italic; }}

    /* Khung Bìa Khóa Luận (Cover Page Double Border) */
    .cover-border {{
      border: 3px double #000000;
      padding: 40px 30px;
      margin-bottom: 45px;
      min-height: 940px;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      text-align: center;
      background: #ffffff;
    }}
    .cover-top .school {{
      font-size: 14pt;
      font-weight: bold;
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }}
    .cover-top .faculty {{
      font-size: 13pt;
      font-weight: bold;
      text-transform: uppercase;
      margin-top: 6px;
      margin-bottom: 25px;
    }}
    .cover-middle .report-type {{
      font-size: 15pt;
      font-weight: bold;
      text-transform: uppercase;
      margin-bottom: 15px;
      letter-spacing: 0.05em;
    }}
    .cover-middle .thesis-title {{
      font-size: 17pt;
      font-weight: bold;
      text-transform: uppercase;
      line-height: 1.4;
      margin-bottom: 12px;
      padding: 0 15px;
    }}
    .cover-middle .thesis-subtitle {{
      font-size: 13pt;
      font-style: italic;
      margin-bottom: 30px;
    }}
    .cover-info-table {{
      width: 80%;
      margin: 0 auto;
      text-align: left;
      font-size: 13pt;
      border: none;
      line-height: 1.6;
    }}
    .cover-info-table td {{
      border: none;
      padding: 4px 6px;
      vertical-align: top;
    }}
    .cover-bottom {{
      font-size: 13pt;
      font-weight: bold;
      text-transform: uppercase;
      margin-top: 30px;
    }}

    /* Tiêu đề các cấp chuẩn Word */
    h1, h2, h3, h4 {{
      font-family: 'Times New Roman', Times, serif;
      color: #000000;
      font-weight: bold;
      scroll-margin-top: 30px;
    }}
    /* Chương (H1): In hoa đậm 15-16pt, căn giữa */
    h1 {{
      font-size: 15pt;
      text-transform: uppercase;
      text-align: center;
      margin-top: 35px;
      margin-bottom: 18px;
      line-height: 1.35;
      page-break-before: always;
    }}
    /* Mục lớn (H2): In hoa đậm 13-14pt, căn trái */
    h2 {{
      font-size: 13.5pt;
      text-transform: uppercase;
      margin-top: 26px;
      margin-bottom: 12px;
      line-height: 1.35;
    }}
    /* Tiểu mục (H3): In thường đậm 13pt */
    h3 {{
      font-size: 13pt;
      margin-top: 20px;
      margin-bottom: 10px;
      line-height: 1.35;
    }}
    /* Tiểu mục con (H4): In thường đậm nghiêng 13pt */
    h4 {{
      font-size: 13pt;
      font-style: italic;
      margin-top: 16px;
      margin-bottom: 8px;
      line-height: 1.35;
    }}

    /* Định dạng Đoạn văn: Canh đều 2 bên, thụt đầu dòng 1.25cm */
    p {{
      margin-bottom: 8px;
      text-align: justify;
      text-indent: 1.25cm;
      font-size: 13pt;
      line-height: 1.45;
    }}
    /* Đoạn văn đứng sau tiêu đề hoặc không thụt lề */
    .no-indent, .table-container + p, h1 + p, h2 + p, h3 + p, h4 + p, .callout p, .svg-container + p {{
      text-indent: 0;
    }}

    ul, ol {{
      margin: 10px 0 12px 2.5cm;
      font-size: 13pt;
      line-height: 1.45;
    }}
    li {{
      margin-bottom: 4px;
      text-align: justify;
    }}

    /* Tiêu đề Bảng Biểu Chuẩn Học Thuật */
    .table-caption {{
      font-family: 'Times New Roman', Times, serif;
      font-size: 12pt;
      font-weight: bold;
      text-align: center;
      margin-top: 24px;
      margin-bottom: 6px;
      color: #000000;
      page-break-after: avoid;
    }}

    /* Bảng biểu chuẩn nghiên cứu / học thuật */
    .table-container {{
      width: 100%;
      margin: 6px 0 20px 0;
      page-break-inside: avoid;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      border-top: 2px solid #000000;
      border-bottom: 2px solid #000000;
      border-left: 1px solid #333333;
      border-right: 1px solid #333333;
      font-family: 'Times New Roman', Times, serif;
      font-size: 11.5pt;
      line-height: 1.35;
      margin: 0 auto;
    }}
    th, td {{
      border: 1px solid #555555;
      padding: 6px 10px;
      color: #000000;
      vertical-align: middle;
    }}
    th {{
      background-color: #f3f4f6;
      font-weight: bold;
      text-align: center;
      border-bottom: 1.5px solid #000000;
    }}
    /* Dòng kết quả nổi bật: Nền xám nhạt thanh lịch chuẩn Word */
    .highlight-row {{
      background-color: #e5e7eb !important;
      font-weight: bold;
    }}
    .highlight-row td {{
      color: #000000;
    }}

    /* Hộp chú thích / Alert kiểu văn bản Word */
    .callout {{
      border: 1px solid #333333;
      border-left: 5px solid #000000;
      background: #fafafa;
      padding: 12px 18px;
      margin: 16px 0;
      font-size: 12.5pt;
      line-height: 1.4;
    }}
    .callout p {{
      text-indent: 0;
      margin: 0;
      color: #000000;
    }}
    .update-badge {{
      display: inline-block;
      border: 1px solid #000000;
      background: #f3f4f6;
      color: #000000;
      font-weight: bold;
      font-size: 11pt;
      padding: 2px 10px;
      text-transform: uppercase;
      margin: 10px 0 6px 0;
    }}

    /* Công thức toán học KaTeX */
    .math-display {{
      text-align: center;
      margin: 14px 0;
      font-size: 13pt;
    }}
    .math-tex {{
      font-size: 13pt;
    }}

    /* Khung mã nguồn / Code */
    pre {{
      background: #f8fafc;
      color: #000000;
      border: 1px solid #94a3b8;
      border-radius: 4px;
      padding: 12px 16px;
      font-family: 'Consolas', 'Courier New', monospace;
      font-size: 11pt;
      overflow-x: auto;
      margin: 14px 0;
      line-height: 1.35;
    }}
    code {{
      font-family: 'Consolas', 'Courier New', monospace;
      background: #f1f5f9;
      color: #000000;
      border: 1px solid #cbd5e1;
      padding: 1px 5px;
      font-size: 11pt;
      border-radius: 3px;
    }}
    pre code {{
      background: transparent;
      border: none;
      padding: 0;
    }}

    /* Khung SVG Sơ đồ 2 tầng */
    .svg-container {{
      border: 1px solid #666666;
      padding: 16px;
      margin: 20px 0;
      background: #ffffff;
      text-align: center;
    }}

    /* Khung Thống kê tóm tắt Grid */
    .grid-2 {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 16px;
      margin: 14px 0;
    }}
    .stat-card {{
      border: 1px solid #333333;
      padding: 12px 16px;
      background: #ffffff;
    }}
    .stat-card h3 {{
      font-size: 12pt;
      margin-bottom: 6px;
    }}
    .stat-card p {{
      text-indent: 0;
      font-size: 12pt;
      margin: 0;
    }}

    hr {{
      display: none !important;
    }}

    /* Định dạng Trang In (Print / Save PDF chuẩn Word A4) */
    @media print {{
      body {{
        background: none;
        padding: 0;
        font-size: 13pt;
      }}
      .word-page-container {{
        box-shadow: none;
        border: none;
        margin: 0;
        padding: 0;
        max-width: 100%;
      }}
      .floating-toc-btn, .floating-sidebar {{
        display: none !important;
      }}
      @page {{
        size: A4;
        margin: 20mm 20mm 20mm 30mm; /* Lề trên 2cm, dưới 2cm, phải 2cm, trái 3cm */
      }}
      h1 {{
        page-break-before: always;
      }}
      .table-container {{
        page-break-inside: avoid;
      }}
    }}
  </style>
</head>
<body>

<!-- Nút mở Mục Lục Nổi -->
<button class="floating-toc-btn" onclick="toggleTOC()">☰ Mục Lục</button>

<!-- Khung Mục Lục Thu Gọn -->
<div class="floating-sidebar" id="floatingSidebar">
  <h4>Mục Lục Đồ Án</h4>
  {toc_string}
</div>

<script>
function toggleTOC() {{
  var sb = document.getElementById('floatingSidebar');
  if (sb.style.display === 'block') {{
    sb.style.display = 'none';
  }} else {{
    sb.style.display = 'block';
  }}
}}
// Đóng mục lục khi click ra ngoài hoặc chọn mục
document.addEventListener('click', function(e) {{
  var sb = document.getElementById('floatingSidebar');
  var btn = document.querySelector('.floating-toc-btn');
  if (sb && btn && !sb.contains(e.target) && !btn.contains(e.target) && sb.style.display === 'block') {{
    sb.style.display = 'none';
  }}
}});
</script>

<!-- KHUNG TRANG GIẤY WORD A4 -->
<div class="word-page-container">
  
  <!-- TRANG BÌA CHUẨN KHÓA LUẬN WORD (Double Border) -->
  <div class="cover-border">
    <div class="cover-top">
      <div style="font-size: 13pt; font-weight: bold; text-transform: uppercase; margin-bottom: 4px;">BỘ GIÁO DỤC VÀ ĐÀO TẠO</div>
      <div class="school">TRƯỜNG ĐẠI HỌC CÔNG NGHỆ KỸ THUẬT TP. HỒ CHÍ MINH</div>
      <div class="faculty">KHOA CÔNG NGHỆ THÔNG TIN</div>
      <div style="width: 140px; height: 1.5px; background: #000; margin: 12px auto;"></div>
    </div>

    <div class="cover-middle">
      <div class="report-type">BÁO CÁO ĐỒ ÁN TỐT NGHIỆP</div>
      <div style="font-size: 16pt; font-weight: bold; text-transform: uppercase; margin: 18px 0 10px 0; letter-spacing: 0.05em;">ĐỀ TÀI</div>
      <div class="thesis-title">XÂY DỰNG DATA LAKEHOUSE CHO HỆ THỐNG MULTIMODAL RAG PHỤC VỤ TRUY VẤN THÔNG TIN DƯỢC PHẨM</div>
      <div class="thesis-subtitle">(Building a Data Lakehouse for Multimodal RAG System in Pharmaceutical Information Retrieval)</div>

      <table class="cover-info-table">
        <tr>
          <td style="width: 42%; font-weight: bold; white-space: nowrap;">Sinh viên thực hiện:</td>
          <td>Nguyễn Phước Khang – 23110236</td>
        </tr>
        <tr>
          <td></td>
          <td>Đoàn Quang Khôi – 23110244</td>
        </tr>
        <tr>
          <td style="font-weight: bold; padding-top: 10px;">Giảng viên hướng dẫn:</td>
          <td style="padding-top: 10px;">ThS. Trần Trọng Bình</td>
        </tr>
      </table>
    </div>

    <div class="cover-bottom">
      THÀNH PHỐ HỒ CHÍ MINH, NĂM 2026
    </div>
  </div>

  <!-- NỘI DUNG TOÀN VĂN LUẬN VĂN -->
  {html_body}

  <div style="text-align: center; font-size: 11pt; font-style: italic; margin-top: 30px;">
    -- HẾT TOÀN VĂN BÁO CÁO KHÓA LUẬN TỐT NGHIỆP --
  </div>

</div>

</body>
</html>
"""

    print(f">> Đang xuất file HTML ra: {OUT_HTML}...")
    with open(OUT_HTML, 'w', encoding='utf-8') as f:
        f.write(full_html)

    print(f"✅ HOÀN TẤT! Đã tạo thành công Báo cáo HTML toàn diện tại: {OUT_HTML}")
    print(f"   Dung lượng file: {os.path.getsize(OUT_HTML):,} bytes.")

if __name__ == "__main__":
    build_full_html()
