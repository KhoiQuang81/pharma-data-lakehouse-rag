from neo4j import GraphDatabase

driver = GraphDatabase.driver("bolt://localhost:7687", auth=("neo4j", "neo4jpassword"))
with driver.session() as s:
    eff = (
        "Ibuprofen ức chế kết tập tiểu cầu kéo dài thời gian chảy máu và làm tổn thương niêm mạc dạ dày, "
        "hiệp đồng tác dụng với warfarin làm tăng cao nguy cơ xuất huyết tiêu hóa và toàn thân. "
        "Dược thư khuyến cáo tránh phối hợp; nếu bắt buộc phải dùng cần theo dõi chặt chẽ chỉ số INR."
    )
    s.run(
        """
        MATCH (d1:Drug)-[r:INTERACTS_WITH]-(d2:Drug)
        WHERE (toLower(d1.name) = 'ibuprofen' AND toLower(d2.name) = 'warfarin')
        SET r.effect = $eff
        """,
        eff=eff
    )
    print("✅ Successfully updated Neo4j Ibuprofen-Warfarin interaction effect!")
