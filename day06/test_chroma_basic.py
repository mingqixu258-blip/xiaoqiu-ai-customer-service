"""Day06 练习一。只清空独立练习集合，不操作正式知识库。"""
from day06.vector_store import VectorStore
from day04.config import ROOT


def practice():
    vs = VectorStore("practice_kb", ROOT/"chroma_db_test")
    print("重启后保留", vs.count())
    vs.clear()
    docs = ["退货政策：7天内可无理由退货。","换货政策：15天内可换货。","发货时间：24小时内发货。"]
    ids = vs.add_documents(docs)
    assert vs.count() == 3
    print("写入后", vs.count())
    rows = vs.search("怎么退货？", 2)
    assert len(rows)==2 and rows[0]["text"] == docs[0]
    print("前两条", [r["text"] for r in rows])
    vs.delete(ids[-1:])
    assert vs.count() == 2
    print("删除后", vs.count())


if __name__=="__main__":
    practice()
