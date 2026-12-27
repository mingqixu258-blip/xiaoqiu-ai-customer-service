"""Day06 练习二、三。对照向量接口和 FAQ 更新前后的实际检索结果。"""
import argparse
from contextlib import contextmanager
from uuid import uuid4
import json
from pathlib import Path
from shutil import copytree
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from day05.knowledge_base import KnowledgeBase
from day06.vector_store import VectorStore

DB = ROOT / "chroma_db_test"
EXPECTED = {"source": "knowledge_base", "type": "faq"}


class LegacySearch(VectorStore):
    """复现讲义的旧接口，只请求文档和距离，作为不带元数据的对照组。"""
    def search(self, query, top_k=3):
        res = self.collection.query(
            query_embeddings=self.model.encode(query, is_query=True),
            n_results=min(top_k, self.count()), include=["documents", "distances"])
        return [{"text": txt, "distance": round(dist, 5), "id": uid}
                for txt, dist, uid in zip(res["documents"][0], res["distances"][0], res["ids"][0])]


def show_rows(rows):
    for pos, row in enumerate(rows, 1):
        print(f"{pos}. id = {row['id']}    distance = {row['distance']:.5f}    text = {row['text']}")
        if "metadata" in row:
            print("   metadata = " + json.dumps(row["metadata"], ensure_ascii=False, sort_keys=True))


def metadata_test():
    query = "怎么退货？"
    docs = ["退货政策：7天内可无理由退货。", "换货政策：15天内可换货。"]
    ids = ["faq_01", "faq_02"]
    # 同一个集合、相同文档和 ID，独立运行旧接口和正式接口。
    old = LegacySearch("day06_faq_fields", DB)
    old.clear()
    old.add_documents(docs, ids=ids)
    before = old.search(query, 2)
    print("=== BEFORE ===")
    print('原接口    search("怎么退货？", 2)    返回字段 text / distance / id')
    show_rows(before)
    assert len(before) == 2 and all(set(row) == {"text", "distance", "id"} for row in before)
    vs = VectorStore("day06_faq_fields", DB)
    assert all(row["metadata"] == {} for row in vs.search(query, 2))
    vs.add_documents(docs, metadatas=[EXPECTED.copy() for _ in docs], ids=ids)
    after = vs.search(query, 2)
    print("=== AFTER ===")
    print('VectorStore.search("怎么退货？", 2)    返回字段 text / distance / id / metadata')
    show_rows(after)
    assert len(after) == 2
    for a, b in zip(before, after):
        assert b["metadata"] == EXPECTED
        assert a["text"] == b["text"] and a["id"] == b["id"]
        assert abs(a["distance"] - b["distance"]) < 0.001
    print("PASS    两条结果都包含 source 和 type，原始字段保留，无元数据时返回空字典。")


def check_hit(store, question, text):
    row = store.search(question, 2)[0]
    assert row["text"] == text and row["metadata"]["source"] == "faq.txt", (question, row)
    return row


@contextmanager
def isolated_store():
    # 反复清空同一个集合会留下历史索引状态，影响对照。每次用新集合并在结束后释放。
    name = "day06_trial_" + uuid4().hex
    store = VectorStore(name, DB)
    try:
        yield store
    finally:
        store.client.delete_collection(name)


def update_test():
    with isolated_store() as vs, isolated_store() as delta_store:
        compare_updates(vs, delta_store)


def compare_updates(vs, delta_store):
    old_q = "如何查询订单？"
    # 只修改临时副本。正式 FAQ 已有两条新问答，不会因重复运行而重复追加。
    with TemporaryDirectory() as t:
        path = Path(t) / "knowledge_base"
        copytree(ROOT / "知识库", path)
        faq = path / "faq.txt"
        before, extra = faq.read_text("utf-8").split("【Day06 新增问答】")
        additions = [line for line in extra.splitlines() if line.strip()]
        assert len(additions) == 2
        original = next(line for line in before.splitlines() if line.startswith(old_q))
        faq.write_text(before, encoding="utf-8")
        kb = KnowledgeBase(path)
        vs.clear()
        kb.load_from_directory()
        vs.add_documents(kb.get_all(), kb.metadatas, ids=[f"doc_{i}" for i in range(kb.size())])
        delta_store.clear()
        delta_store.sync(kb)
        print("=== BEFORE ===")
        print(f"文件 knowledge_base/faq.txt    更新前 count = {vs.count()}")
        assert vs.count() == delta_store.count() == 87
        for text in additions:
            q = text.split("？")[0] + "？"
            hits = vs.search(q, 2)
            assert text not in kb.get_all() and all(r["text"] != text for r in hits)
            print(f"未命中新文档    {q}    前两条均不含目标问答")
        print("原问题命中      " + check_hit(vs, old_q, original)["text"])
        with faq.open("a", encoding="utf-8") as f:
            f.write(extra)
        # 讲义要求的全量重建，以及对照集合的真正增量同步。
        vs.clear()
        kb.load_from_directory()
        vs.add_documents(kb.get_all(), kb.metadatas, ids=[f"doc_{i}" for i in range(kb.size())])
        result = delta_store.sync(kb)
        assert vs.count() == 89 and result == {"count":89, "written":2, "removed":0}
        assert delta_store.sync(kb)["written"] == 0
        print("=== AFTER ===")
        print(f"clear() + load_from_directory() + add_documents()    更新后 count = {vs.count()}")
        for label, text in zip(["新增 1", "新增 2", "原问题"], additions + [original]):
            q = text.split("？")[0] + "？"
            row = check_hit(vs, q, text)
            check_hit(delta_store, q, text)
            print(f"{label}    第 1 条命中    {row['text']}")
        print(f"增量对照    写入 {result['written']} 条，移除 {result['removed']} 条，再次同步写入 0 条")
        print("PASS    知识库从 87 条增至 89 条。两条新问答均可查到，原问答仍然有效。")


def practice(case="all"):
    if not __debug__:
        raise RuntimeError("请勿使用 -O 运行验收。")
    if case in ("metadata", "all"):
        metadata_test()
    if case in ("update", "all"):
        update_test()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=["metadata", "update", "all"], default="all")
    practice(parser.parse_args().case)
