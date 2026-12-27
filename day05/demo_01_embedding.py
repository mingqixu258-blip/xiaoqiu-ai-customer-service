"""运行 python -m day05.demo_01_embedding，比较三个问题的余弦相似度。"""
from day05.embeddings import local_encoder
import numpy as np

if __name__ == "__main__":
    docs = ["如何办理退货？", "怎么申请退货？", "你们有什么耳机？"]
    vectors = np.asarray(local_encoder().encode(docs))
    print(docs, vectors.shape)
    print((vectors @ vectors.T).round(3))
