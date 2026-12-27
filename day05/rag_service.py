"""Day05 RAG。先结合上文补全检索词，Day06 在持久化集合中检索。"""
import re
from day04.config import config
from day05.knowledge_base import KnowledgeBase
from day06.vector_store import VectorStore


def refine(question, history):
    prior = " ".join(m["content"] for m in history[-4:] if m["role"]=="user")
    text = question.strip()
    if "会员" in text and (re.search("退[货换]|运费",text) or
            (re.search("会员呢|有优惠",text) and "退货" in prior)):
        return "会员免费退换货 运费", "会员权益.txt"
    if re.search("退款|退钱|到账",text) or ("退货" in prior and re.search("要多久|多长时间",text)):
        if re.search("多久|几天|时间|何时|什么时候",text):
            return ("退货 " if "退货" in prior else "") + "退款到账时间 审核通过后多久", "售后政策.txt"
    if re.search("怎么退货|如何退货|退货政策|无理由|可以退货|退货流程",text):
        return "退货政策 申请售后 无理由退货", "售后政策.txt"
    if re.search("会员|积分|银卡|金卡",text):
        return text,"会员权益.txt"
    if re.search("多久发货|发货时间",text):
        return "发货时间 现货付款", "faq.txt"
    if re.search("^(那|它|这款|还有)",text) and prior:
        text = prior[-60:] + " " + text
    return text,None


class RAGService:
    def __init__(self):
        self.vs = VectorStore()
        kb = KnowledgeBase()
        kb.load_from_directory()
        self.stats = self.vs.sync(kb)

    def retrieve(self, question, history):
        query, source = refine(question, history)
        rows = self.vs.search(query, max(config.RAG_TOP_K, 6), source)
        # 保留相似结果，在相近分数下优先选择标题与问题匹配的文档。
        def rank(r):
            heading = re.split(r"[：？]",r["text"])[0]
            return r["distance"] - (0.12 if heading in query else 0)
        ranked = sorted(rows,key=rank)
        return [r for r in ranked if r["distance"] < 0.48][:config.RAG_TOP_K]
