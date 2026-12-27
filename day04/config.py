"""Day04 初期项目整合。所有路径以项目根目录为准，密钥只供后端使用。"""
import os
from pathlib import Path
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
def config_value(key, default):
    return os.environ.get(key, _values.get(key) or default)


_values = dotenv_values(ROOT/".env", encoding="utf-8-sig", interpolate=False)


class Config:
    HOST = "127.0.0.1"
    PORT = int(config_value("PORT", 8000))
    WEB_PORT = int(config_value("STREAMLIT_PORT", 8501))
    MAX_HISTORY = int(config_value("MAX_HISTORY", 10))
    DEFAULT_TEMPERATURE = float(config_value("DEFAULT_TEMPERATURE", 0.3))
    RAG_TOP_K = int(config_value("RAG_TOP_K", 3))
    DEEPSEEK_MODEL = config_value("DEEPSEEK_MODEL", "deepseek-flash")
    BASE_URL = config_value("BASE_URL", "https://api.deepseek.com/v1")
    KNOWLEDGE_BASE_DIR = ROOT / config_value("KNOWLEDGE_BASE_DIR", "知识库")
    CHROMA_DB_DIR = ROOT / config_value("CHROMA_DB_DIR", "chroma_db")
    EMBEDDING_MODEL = "BGE-small-zh-v1.5"

    @classmethod
    def validate(cls):
        if cls.BASE_URL.rstrip("/") not in ("https://api.deepseek.com/v1","https://api.deepseek.com"):
            raise ValueError("请使用 DeepSeek 官方地址")
        if cls.PORT == cls.WEB_PORT or not all(1024 <= i <= 65535 for i in (cls.PORT,cls.WEB_PORT)):
            raise ValueError("请设置不同的有效端口")
        if not (1 <= cls.RAG_TOP_K <= 10 and 1 <= cls.MAX_HISTORY <= 50 and 0 <= cls.DEFAULT_TEMPERATURE <= 2):
            raise ValueError("请检查检索条数、记忆轮数和温度")
        return True


config = Config()
config.validate()
API = f"http://{config.HOST}:{config.PORT}"
WEB = f"http://{config.HOST}:{config.WEB_PORT}"


def model_key():
    if os.getenv("OFFLINE") == "1":
        return ""
    return config_value("DEEPSEEK_API_KEY","").strip()
