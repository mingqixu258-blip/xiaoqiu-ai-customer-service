"""练习一。用两个前后独立的 Python 进程验证 Chroma 的持久化。"""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

DOCS = [
    "退货政策：7天内可无理由退货。",
    "换货政策：15天内可换货。",
    "发货时间：24小时内发货。",
]
IDS = ["return_01", "exchange_02", "shipping_03"]
QUESTION = "怎么退货？"


def open_practice():
    from day06.vector_store import VectorStore
    return VectorStore("practice_kb", ROOT / "chroma_db_test")


def write_and_delete():
    vs = open_practice()
    if not set(vs.get_all()).issubset(DOCS):
        raise RuntimeError("practice_kb 含非示例文档，已保留原数据并停止。")
    print("=== BEFORE ===")
    print(f"写入进程 PID {os.getpid()}    集合 {vs.collection.name}    模型 {vs.model.name}")
    vs.clear()
    assert vs.count() == 0
    print(f"清空后 count = {vs.count()}")
    vs.add_documents(DOCS, ids=IDS)
    print(f"写入后 count = {vs.count()}    查询「{QUESTION}」    top_k = 2")
    assert vs.count() == 3
    hits = vs.search(QUESTION, 2)
    assert len(hits) == 2 and hits[0]["text"] == DOCS[0]
    for rank, row in enumerate(hits, 1):
        print(f"第 {rank} 条    {row['text']}    distance = {row['distance']:.5f}")
    print("=== AFTER ===")
    vs.delete([IDS[-1]])
    print(f"删除「{DOCS[-1]}」    删除后 count = {vs.count()}")
    assert vs.count() == 2
    assert set(vs.get_all()) == set(DOCS[:2])


def check_reopen():
    # 此处没有写入操作，唯一数据来源是上一个进程留下的持久化文件。
    vs = open_practice()
    print(f"重启进程 PID {os.getpid()}    重新打开 ./chroma_db_test    集合 {vs.collection.name}")
    remaining = vs.collection.get(include=["documents"])
    by_id = dict(zip(remaining["ids"], remaining["documents"]))
    assert vs.count() == 2 and by_id == dict(zip(IDS[:2], DOCS[:2]))
    print(f"重启后 count = {vs.count()}    保留 ID = {', '.join(sorted(by_id))}")
    hits = vs.search(QUESTION, 2)
    assert len(hits) == 2 and hits[0]["text"] == DOCS[0]
    print(f"再次查询第 1 条    {hits[0]['text']}")
    print("PASS    删除前 3 条，删除后 2 条，重启后仍为 2 条，首条命中退货政策。")


def practice():
    if not __debug__:
        raise RuntimeError("请勿使用 -O 运行验收。")
    for option in ("--write", "--reopen"):
        subprocess.run([sys.executable, "-B", "-u", "-m", "app.test_chroma_basic", option],
                       cwd=ROOT, check=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--write"]:
        write_and_delete()
    elif sys.argv[1:] == ["--reopen"]:
        check_reopen()
    else:
        practice()
