import sys, json
sys.stdout.reconfigure(encoding='utf-8')
from neo4j import GraphDatabase

driver = GraphDatabase.driver('bolt://localhost:7687', auth=('neo4j', 'neo4jpassword'))
session = driver.session()

query = """
MATCH (a)-[r]->(b)
RETURN DISTINCT labels(a) AS from_node, type(r) AS edge, labels(b) AS to_node, count(r) AS count
ORDER BY count DESC
"""

records = session.run(query).data()
print(json.dumps(records, indent=2, ensure_ascii=False))
driver.close()

