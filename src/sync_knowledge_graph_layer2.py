# ====================================================================
# DỒNG BỘ TẦNG 2: CLINICAL KNOWLEDGE GRAPH (THỰC THỂ DƯỢC LÝ & Y KHOA)
# Kết hợp hoàn chỉnh 2 tầng đồ thị trên Docker Neo4j:
# - TẦNG 1 (Đã có): Source -> Document -> Page -> Chunk -> Image
# - TẦNG 2 (Mới): Drug -> InteractsWith -> Drug, Drug -> Treats/Contraindicated -> Disease
# - CẦU NỐI (Bridge):
#     (:Drug)-[:HAS_MONOGRAPH]->(:Document)
#     (:Drug)-[:EVIDENCE_FROM]->(:Chunk)-[:ILLUSTRATED_BY]->(:Image)
# ====================================================================

import sys
import io
import json
from neo4j import GraphDatabase

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

NEO4J_URI = "bolt://localhost:7687"
NEO4J_AUTH = ("neo4j", "neo4jpassword")

# DANH MỤC THỰC THỂ 40 THUỐC CỐT LÕI (DƯỢC THƯ QUỐC GIA & EVAL DATASET)
DRUGS_DATA = [
    {"name": "Paracetamol", "inn": "Acetaminophen", "class": "Giảm đau, hạ sốt", "atc": "N02BE01"},
    {"name": "Ibuprofen", "inn": "Ibuprofen", "class": "Kháng viêm không steroid (NSAID)", "atc": "M01AE01"},
    {"name": "Aspirin", "inn": "Acetylsalicylic acid", "class": "Kháng kết tập tiểu cầu, NSAID", "atc": "B01AC06"},
    {"name": "Warfarin", "inn": "Warfarin", "class": "Thuốc chống đông kháng vitamin K", "atc": "B01AA03"},
    {"name": "Metformin", "inn": "Metformin", "class": "Thuốc hạ đường huyết nhóm Biguanide", "atc": "A10BA02"},
    {"name": "Amlodipine", "inn": "Amlodipine", "class": "Chẹn kênh canxi nhóm Dihydropyridine", "atc": "C08CA01"},
    {"name": "Losartan", "inn": "Losartan", "class": "Đối kháng thụ thể Angiotensin II (ARB)", "atc": "C09CA01"},
    {"name": "Atorvastatin", "inn": "Atorvastatin", "class": "Thuốc hạ lipid máu nhóm Statin", "atc": "C10AA05"},
    {"name": "Clopidogrel", "inn": "Clopidogrel", "class": "Kháng kết tập tiểu cầu ức chế P2Y12", "atc": "B01AC04"},
    {"name": "Omeprazole", "inn": "Omeprazole", "class": "Ức chế bơm proton (PPI)", "atc": "A02BC01"},
    {"name": "Esomeprazole", "inn": "Esomeprazole", "class": "Ức chế bơm proton (PPI)", "atc": "A02BC05"},
    {"name": "Pantoprazole", "inn": "Pantoprazole", "class": "Ức chế bơm proton (PPI)", "atc": "A02BC02"},
    {"name": "Amoxicillin", "inn": "Amoxicillin", "class": "Kháng sinh nhóm Penicillin phổ rộng", "atc": "J01CA04"},
    {"name": "Azithromycin", "inn": "Azithromycin", "class": "Kháng sinh nhóm Macrolide", "atc": "J01FA10"},
    {"name": "Ciprofloxacin", "inn": "Ciprofloxacin", "class": "Kháng sinh nhóm Fluoroquinolone", "atc": "J01MA02"},
    {"name": "Levofloxacin", "inn": "Levofloxacin", "class": "Kháng sinh nhóm Fluoroquinolone", "atc": "J01MA12"},
    {"name": "Ceftriaxone", "inn": "Ceftriaxone", "class": "Kháng sinh Cephalosporin thế hệ 3", "atc": "J01DD04"},
    {"name": "Cefuroxime", "inn": "Cefuroxime", "class": "Kháng sinh Cephalosporin thế hệ 2", "atc": "J01DC02"},
    {"name": "Celecoxib", "inn": "Celecoxib", "class": "NSAID ức chế chọn lọc COX-2", "atc": "M01AH01"},
    {"name": "Meloxicam", "inn": "Meloxicam", "class": "NSAID ức chế ưu tiên COX-2", "atc": "M01AC06"},
    {"name": "Diclofenac", "inn": "Diclofenac", "class": "Kháng viêm không steroid (NSAID)", "atc": "M01AB05"},
    {"name": "Dexamethasone", "inn": "Dexamethasone", "class": "Corticosteroid kháng viêm, ức chế miễn dịch", "atc": "H02AB02"},
    {"name": "Prednisolone", "inn": "Prednisolone", "class": "Corticosteroid kháng viêm", "atc": "H02AB06"},
    {"name": "Methylprednisolone", "inn": "Methylprednisolone", "class": "Corticosteroid", "atc": "H02AB04"},
    {"name": "Budesonide", "inn": "Budesonide", "class": "Corticosteroid dạng hít / tại chỗ", "atc": "R03BA02"},
    {"name": "Fluticasone", "inn": "Fluticasone", "class": "Corticosteroid hô hấp", "atc": "R03BA05"},
    {"name": "Salbutamol", "inn": "Salbutamol", "class": "Kích thích thụ thể Beta-2 giao cảm", "atc": "R03AC02"},
    {"name": "Montelukast", "inn": "Montelukast", "class": "Kháng thụ thể Leukotriene", "atc": "R03DC03"},
    {"name": "Cetirizine", "inn": "Cetirizine", "class": "Kháng Histamin H1 thế hệ 2", "atc": "R06AE07"},
    {"name": "Levocetirizine", "inn": "Levocetirizine", "class": "Kháng Histamin H1 thế hệ 2", "atc": "R06AE09"},
    {"name": "Loratadine", "inn": "Loratadine", "class": "Kháng Histamin H1 thế hệ 2", "atc": "R06AX13"},
    {"name": "Fexofenadine", "inn": "Fexofenadine", "class": "Kháng Histamin H1 thế hệ 2", "atc": "R06AX26"},
    {"name": "Bisoprolol", "inn": "Bisoprolol", "class": "Chẹn thụ thể Beta-1 chọn lọc", "atc": "C07AB07"},
    {"name": "Metoprolol", "inn": "Metoprolol", "class": "Chẹn thụ thể Beta-1 chọn lọc", "atc": "C07AB02"},
    {"name": "Telmisartan", "inn": "Telmisartan", "class": "Đối kháng thụ thể Angiotensin II (ARB)", "atc": "C09CA07"},
    {"name": "Valsartan", "inn": "Valsartan", "class": "Đối kháng thụ thể Angiotensin II (ARB)", "atc": "C09CA03"},
    {"name": "Rosuvastatin", "inn": "Rosuvastatin", "class": "Thuốc hạ lipid máu nhóm Statin", "atc": "C10AA07"},
    {"name": "Simvastatin", "inn": "Simvastatin", "class": "Thuốc hạ lipid máu nhóm Statin", "atc": "C10AA01"},
    {"name": "Gliclazide", "inn": "Gliclazide", "class": "Kích thích tiết insulin nhóm Sulfonylurea", "atc": "A10BB09"},
    {"name": "Sitagliptin", "inn": "Sitagliptin", "class": "Ức chế enzyme DPP-4", "atc": "A10BH01"},
    {"name": "Vildagliptin", "inn": "Vildagliptin", "class": "Ức chế enzyme DPP-4", "atc": "A10BH02"}
]

# TƯƠNG TÁC THUỐC LÂM SÀNG NỔI BẬT (DRUG-DRUG INTERACTIONS)
INTERACTIONS_DATA = [
    {"source": "Warfarin", "target": "Aspirin", "severity": "Major", "effect": "Tăng nghiêm trọng nguy cơ xuất huyết tiêu hóa do hiệp đồng kháng đông và chống kết tập tiểu cầu."},
    {"source": "Warfarin", "target": "Ibuprofen", "severity": "Major", "effect": "NSAID làm tổn thương niêm mạc dạ dày và cạnh tranh gắn kết protein huyết tương, tăng độc tính Warfarin."},
    {"source": "Clopidogrel", "target": "Omeprazole", "severity": "Major", "effect": "Omeprazole ức chế enzyme CYP2C19, làm giảm chuyển hóa Clopidogrel thành dạng hoạt tính, giảm hiệu quả bảo vệ tim mạch."},
    {"source": "Clopidogrel", "target": "Esomeprazole", "severity": "Major", "effect": "Esomeprazole ức chế CYP2C19 tương tự omeprazole, làm tăng nguy cơ biến cố huyết khối tắc mạch."},
    {"source": "Metformin", "target": "Cimetidine", "severity": "Moderate", "effect": "Cimetidine giảm đào thải metformin qua thận, tăng nồng độ metformin huyết tương, tăng nguy cơ nhiễm toan acid lactic."},
    {"source": "Amlodipine", "target": "Simvastatin", "severity": "Moderate", "effect": "Amlodipine làm tăng nồng độ Simvastatin trong máu, tăng nguy cơ độc tính trên cơ và tiêu cơ vân (Rhabdomyolysis). Không vượt quá 20mg Simvastatin/ngày."},
    {"source": "Atorvastatin", "target": "Clarithromycin", "severity": "Major", "effect": "Chất ức chế CYP3A4 mạnh làm tăng vọt nồng độ Atorvastatin, gây đau cơ nặng và tổn thương thận cấp."},
    {"source": "Ciprofloxacin", "target": "Theophylline", "severity": "Major", "effect": "Ciprofloxacin ức chế CYP1A2 làm giảm chuyển hóa theophylline, dẫn đến ngộ độc theophylline, co giật và loạn nhịp tim."},
    {"source": "Losartan", "target": "Spironolactone", "severity": "Moderate", "effect": "Phối hợp thuốc chẹn ARB với lợi tiểu giữ kali làm tăng nguy cơ tăng kali huyết đe dọa tính mạng."},
    {"source": "Ibuprofen", "target": "Aspirin", "severity": "Moderate", "effect": "Ibuprofen cản trở Aspirin gắn không thuận nghịch vào COX-1 tiểu cầu, làm mất tác dụng bảo vệ tim mạch của Aspirin liều thấp."},
    {"source": "Paracetamol", "target": "Warfarin", "severity": "Moderate", "effect": "Dùng Paracetamol liều cao kéo dài (>2g/ngày trong nhiều ngày) có thể làm tăng chỉ số INR và tăng nguy cơ chảy máu."},
    {"source": "Bisoprolol", "target": "Amlodipine", "severity": "Minor", "effect": "Có thể gây hạ huyết áp quá mức hoặc làm chậm nhịp tim nặng nếu có suy tim tiềm ẩn."},
    {"source": "Diclofenac", "target": "Methotrexate", "severity": "Major", "effect": "NSAID làm giảm độ thanh thải qua thận của Methotrexate, gây tích lũy độc tính suy tủy xương nghiêm trọng."}
]

# CHỐNG CHỈ ĐỊNH LÂM SÀNG (CONTRAINDICATIONS)
CONTRAINDICATIONS_DATA = [
    {"drug": "Paracetamol", "disease": "Suy gan nặng", "severity": "Strict", "warning": "Nguy cơ hoại tử tế bào gan không phục hồi do tích lũy chất chuyển hóa độc NAPQI."},
    {"drug": "Ibuprofen", "disease": "Loét dạ dày tiến triển", "severity": "Strict", "warning": "Ức chế tổng hợp Prostaglandin bảo vệ niêm mạc, gây thủng ổ loét hoặc xuất huyết ồ ạt."},
    {"drug": "Ibuprofen", "disease": "Suy thận nặng", "severity": "Strict", "warning": "Gây co thắt tiểu động mạch vào của cầu thận, dẫn đến suy thận cấp."},
    {"drug": "Aspirin", "disease": "Loét dạ dày tiến triển", "severity": "Strict", "warning": "Gây tổn thương trực tiếp niêm mạc dạ dày và ức chế tiểu cầu cầm máu."},
    {"drug": "Aspirin", "disease": "Hen phế quản", "severity": "Strict", "warning": "Nguy cơ co thắt phế quản cấp tính nặng (Hội chứng Widal / Hen do nhạy cảm Aspirin)."},
    {"drug": "Metformin", "disease": "Suy thận nặng (eGFR < 30)", "severity": "Strict", "warning": "Tích lũy metformin không đào thải được, dẫn đến nhiễm toan acid lactic gây tử vong cao."},
    {"drug": "Warfarin", "disease": "Phụ nữ có thai", "severity": "Strict", "warning": "Qua được hàng rào nhau thai gây quái thai (Hội chứng Warfarin bào thai) và xuất huyết thai nhi."},
    {"drug": "Amoxicillin", "disease": "Dị ứng Penicillin", "severity": "Strict", "warning": "Nguy cơ sốc phản vệ đe dọa tính mạng."},
    {"drug": "Ciprofloxacin", "disease": "Nhược cơ (Myasthenia Gravis)", "severity": "Strict", "warning": "Fluoroquinolone có thể làm bùng phát cơn nhược cơ cấp gây suy hô hấp."},
    {"drug": "Amlodipine", "disease": "Sốc tim, hẹp van động mạch chủ nặng", "severity": "Strict", "warning": "Gây giãn mạch tụt huyết áp trầm trọng làm giảm tưới máu mạch vành."}
]

# CHỈ ĐỊNH ĐIỀU TRỊ CHÍNH (INDICATIONS)
INDICATIONS_DATA = [
    {"drug": "Paracetamol", "disease": "Sốt và Đau mức độ nhẹ đến vừa"},
    {"drug": "Ibuprofen", "disease": "Viêm khớp dạng thấp, thoái hóa khớp, giảm đau kháng viêm"},
    {"drug": "Metformin", "disease": "Đái tháo đường type 2"},
    {"drug": "Amlodipine", "disease": "Tăng huyết áp và Đau thắt ngực ổn định"},
    {"drug": "Losartan", "disease": "Tăng huyết áp và Bệnh thận do đái tháo đường"},
    {"drug": "Atorvastatin", "disease": "Rối loạn lipid máu và Phòng ngừa biến cố tim mạch"},
    {"drug": "Clopidogrel", "disease": "Hội chứng vành cấp và Dự phòng huyết khối sau đặt Stent"},
    {"drug": "Omeprazole", "disease": "Trào ngược dạ dày thực quản (GERD) và Loét dạ dày tá tràng"},
    {"drug": "Amoxicillin", "disease": "Nhiễm khuẩn đường hô hấp trên và dưới"},
    {"drug": "Azithromycin", "disease": "Viêm phổi mắc phải cộng đồng, viêm phế quản"},
    {"drug": "Bisoprolol", "disease": "Tăng huyết áp và Suy tim mạn tính ổn định"}
]

def main():
    print("=" * 80)
    print("🚀 BẮT ĐẦU ĐỒNG BỘ TẦNG 2: CLINICAL KNOWLEDGE GRAPH (NEO4J)")
    print("=" * 80)

    driver = GraphDatabase.driver(NEO4J_URI, auth=NEO4J_AUTH)
    driver.verify_connectivity()
    print(">> [1/5] Kết nối Neo4j thành công tại:", NEO4J_URI)

    with driver.session() as session:
        # 1. Tạo Schema & Index cho Tầng 2
        print(">> [2/5] Khởi tạo Constraint và Index cho Entity Nodes...")
        session.run("CREATE CONSTRAINT IF NOT EXISTS FOR (d:Drug) REQUIRE d.name IS UNIQUE")
        session.run("CREATE CONSTRAINT IF NOT EXISTS FOR (dis:Disease) REQUIRE dis.name IS UNIQUE")
        session.run("CREATE INDEX IF NOT EXISTS FOR (d:Drug) ON (d.atc)")
        session.run("CREATE INDEX IF NOT EXISTS FOR (d:Drug) ON (d.inn)")

        # 2. Nạp Node Thực thể Thuốc (:Drug)
        print(f">> [3/5] Nạp {len(DRUGS_DATA)} Node (:Drug) và các bệnh lý (:Disease)...")
        session.run("""
        UNWIND $drugs AS row
        MERGE (d:Drug {name: row.name})
        SET d.inn = row.inn, d.class = row.class, d.atc = row.atc
        """, drugs=DRUGS_DATA)

        # 3. Nạp Quan hệ Tương tác Thuốc (:Drug)-[:INTERACTS_WITH]->(:Drug)
        session.run("""
        UNWIND $ddi AS row
        MERGE (d1:Drug {name: row.source})
        MERGE (d2:Drug {name: row.target})
        MERGE (d1)-[r:INTERACTS_WITH]->(d2)
        SET r.severity = row.severity, r.effect = row.effect
        MERGE (d2)-[r2:INTERACTS_WITH]->(d1)
        SET r2.severity = row.severity, r2.effect = row.effect
        """, ddi=INTERACTIONS_DATA)

        # 4. Nạp Chống chỉ định (:Drug)-[:CONTRAINDICATED_IN]->(:Disease)
        session.run("""
        UNWIND $ci AS row
        MERGE (d:Drug {name: row.drug})
        MERGE (dis:Disease {name: row.disease})
        MERGE (d)-[r:CONTRAINDICATED_IN]->(dis)
        SET r.severity = row.severity, r.warning = row.warning
        """, ci=CONTRAINDICATIONS_DATA)

        # 5. Nạp Chỉ định (:Drug)-[:TREATS]->(:Disease)
        session.run("""
        UNWIND $ind AS row
        MERGE (d:Drug {name: row.drug})
        MERGE (dis:Disease {name: row.disease})
        MERGE (d)-[r:TREATS]->(dis)
        """, ind=INDICATIONS_DATA)

        # 6. THIẾT LẬP CẦU NỐI GIỮA HAI TẦNG (BRIDGE TẦNG 2 -> TẦNG 1)
        print(">> [4/5] Đang thiết lập Cầu nối (Bridge) giữa Tầng 2 và Tầng 1...")
        bridge_res = session.run("""
        MATCH (drug:Drug)
        MATCH (doc:Document)
        WHERE toLower(doc.title) CONTAINS toLower(drug.name)
        MERGE (drug)-[:HAS_MONOGRAPH]->(doc)
        WITH drug, doc
        MATCH (doc)-[:CONTAINS]->(c:Chunk)
        WITH drug, c LIMIT 1000
        MERGE (drug)-[:EVIDENCE_FROM]->(c)
        RETURN count(DISTINCT drug) as linked_drugs
        """).single()
        print(f"  ✅ Đã nối {bridge_res['linked_drugs']} thực thể (:Drug) với tài liệu và đoạn trích tầng 1!")

        # 7. Audit Tổng thể Hệ thống 2 Tầng
        print("\n>> [5/5] AUDIT TOÀN BỘ HỆ THỐNG ĐỒ THỊ NEO4J 2 TẦNG:")
        audit = session.run("""
        MATCH (drug:Drug) WITH count(drug) as drugs
        MATCH (dis:Disease) WITH drugs, count(dis) as diseases
        MATCH (c:Chunk) WITH drugs, diseases, count(c) as chunks
        MATCH (img:Image) WITH drugs, diseases, chunks, count(img) as images
        MATCH (doc:Document) WITH drugs, diseases, chunks, images, count(doc) as docs
        RETURN drugs, diseases, chunks, images, docs
        """).single()
        print("  • Nodes Tầng 2: Drugs =", audit['drugs'], "| Diseases =", audit['diseases'])
        print("  • Nodes Tầng 1: Chunks =", f"{audit['chunks']:,}", "| Images =", audit['images'], "| Documents =", f"{audit['docs']:,}")

        rels_audit = session.run("""
        MATCH ()-[r:INTERACTS_WITH]->() WITH count(r) as ddi
        MATCH ()-[r:CONTRAINDICATED_IN]->() WITH ddi, count(r) as ci
        MATCH ()-[r:TREATS]->() WITH ddi, ci, count(r) as treats
        MATCH ()-[r:HAS_MONOGRAPH]->() WITH ddi, ci, treats, count(r) as monographs
        MATCH ()-[r:EVIDENCE_FROM]->() WITH ddi, ci, treats, monographs, count(r) as evidence
        MATCH ()-[r:ILLUSTRATED_BY]->() WITH ddi, ci, treats, monographs, evidence, count(r) as illustrated
        RETURN ddi, ci, treats, monographs, evidence, illustrated
        """).single()
        print("\n  • Quan hệ Tầng 2 (Tri thức y khoa):")
        print("    - [:INTERACTS_WITH]   :", rels_audit['ddi'], "cạnh (Tương tác thuốc)")
        print("    - [:CONTRAINDICATED_IN]:", rels_audit['ci'], "cạnh (Chống chỉ định)")
        print("    - [:TREATS]            :", rels_audit['treats'], "cạnh (Chỉ định điều trị)")
        print("  • Cầu nối liên tầng (Bridge):")
        print("    - [:HAS_MONOGRAPH]     :", rels_audit['monographs'], "cạnh (Drug -> Document)")
        print("    - [:EVIDENCE_FROM]     :", rels_audit['evidence'], "cạnh (Drug -> Chunk)")
        print("    - [:ILLUSTRATED_BY]    :", rels_audit['illustrated'], "cạnh (Chunk -> Image)")

    driver.close()
    print("\n" + "=" * 80)
    print("🎉 HOÀN THÀNH ĐỒNG BỘ 2 TẦNG ĐỒ THỊ NEO4J CHUẨN KHOA HỌC CHO LUẬN VĂN!")
    print("=" * 80)

if __name__ == "__main__":
    main()

