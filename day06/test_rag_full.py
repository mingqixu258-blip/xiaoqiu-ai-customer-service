"""Day06 练习二、三。对照快照重建与增量更新。"""
from pathlib import Path
from tempfile import TemporaryDirectory
from shutil import copytree
from day04.config import ROOT
from day05.knowledge_base import KnowledgeBase
from day06.vector_store import VectorStore


def practice():
    vs = VectorStore("metadata_demo", ROOT/"chroma_db_test")
    vs.clear()
    vs.add_documents(["退货政策：7天内可无理由退货。","换货期限为15天。"],
                     [{"source":"knowledge_base","type":"faq"} for _ in range(2)])
    rows = vs.search("怎么退货？",2)
    assert len(rows)==2 and all(r["metadata"]=={"source":"knowledge_base","type":"faq"} for r in rows)
    print("检索元数据",rows[0]["metadata"])
    other = VectorStore("sync_demo", ROOT/"chroma_db_test")
    other.clear()
    with TemporaryDirectory() as t:
        path = Path(t)/"知识库"
        copytree(ROOT/"知识库",path)
        faq = path/"faq.txt"
        before,extra = faq.read_text("utf8").split("【Day06 新增问答】")
        faq.write_text(before,"utf8")
        kb = KnowledgeBase(path)
        kb.load_from_directory()
        vs.clear()
        vs.add_documents(kb.get_all(),kb.metadatas)
        other.sync(kb)
        print("初始条数",vs.count())
        assert vs.count()==87
        with faq.open("a",encoding="utf8") as f:
            f.write(extra)
        kb.load_from_directory()
        vs.clear()
        vs.add_documents(kb.get_all(),kb.metadatas)
        print("全量重建后",vs.count())
        delta=other.sync(kb)
        print("增量同步",delta)
        assert vs.count()==89 and delta=={"count":89,"written":2,"removed":0}
        assert other.sync(kb)["written"]==0
        for q in ("如何开启电子保修卡？","如何预约旧机回收？","如何查询订单？"):
            top=vs.search(q,2)[0]
            assert q in top["text"] and top["metadata"]["source"]=="faq.txt"
            print("命中",q,top["metadata"])


if __name__=="__main__":
    practice()
