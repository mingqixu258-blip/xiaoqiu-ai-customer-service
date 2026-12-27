"""单轮 RAG 问答，配置了密钥时使用 DeepSeek。"""
from fastapi.testclient import TestClient
from day04.main import app


def ask(questions):
    with TestClient(app) as client:
        sid = None
        for q in questions:
            result = client.post("/api/chat", json={"message":q, "session_id":sid}).raise_for_status().json()["data"]
            sid = result["session_id"]
            print("用户", q, "\n客服", result["reply"])
            print(result["mode"], [r["metadata"] for r in result["sources"]])


if __name__ == "__main__":
    ask(["怎么退货？"])
