"""Day05 使用内存矩阵，与 Day06 持久化检索对照。"""
import numpy as np
from day05.knowledge_base import KnowledgeBase
from day05.embeddings import local_encoder


class Retriever:
    def __init__(self, kb):
        self.kb = kb
        self.model = local_encoder()
        self.index = np.asarray(self.model.encode(kb.get_all()))

    def search(self, text, top_k=3):
        scores = self.index @ self.model.encode(text, is_query=True)[0]
        return [(self.kb.documents[i], float(scores[i])) for i in (-scores).argsort()[:top_k]]


if __name__ == "__main__":
    kb = KnowledgeBase()
    kb.load_from_directory()
    for doc, score in Retriever(kb).search("退款到账时间"):
        print(round(score, 3), doc)
