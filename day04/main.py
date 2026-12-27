"""Day04 汇合 Day01 至 Day06 的统一 FastAPI 入口。"""
from contextlib import asynccontextmanager
import json
import logging
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from day01.main import register_routes, success_response
from day03.langchain_service import LangChainChatService
from day04.config import config
from day05.rag_service import RAGService


@asynccontextmanager
async def lifespan(server):
    try:
        rag = RAGService()
        print("知识库同步", rag.stats, flush=True)
    except Exception as exc:
        logging.warning("知识库未能初始化 (%s)，请检查模型与知识库目录。",type(exc).__name__)
        rag = None
    server.state.service = LangChainChatService(rag)
    yield


app = FastAPI(title="小秋秋智能客服系统",version="1.0",lifespan=lifespan)
register_routes(app)


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True,extra="forbid")
    message: str = Field(min_length=1,max_length=500)
    session_id: str | None = Field(None,min_length=1,max_length=100)
    temperature: float = Field(config.DEFAULT_TEMPERATURE,ge=0,le=2)
    use_model: bool = True
    use_rag: bool = True


@app.get("/health")
def health():
    s = app.state.service
    return success_response({"service":"xiaoqiu","status":"healthy","online":s.chain is not None,
          "model":config.DEEPSEEK_MODEL,"embedding":config.EMBEDDING_MODEL,
          "documents":s.rag.vs.count() if s.rag else 0,"memory":config.MAX_HISTORY})


@app.post("/api/chat")
def chat(req: ChatRequest):
    result = app.state.service.chat(req)
    if "error" in result:
        raise HTTPException(409,result["error"])
    return success_response(result["data"])


@app.post("/api/chat/stream")
def stream(req: ChatRequest):
    def generate():
        for event in app.state.service.events(req):
            yield "data: "+json.dumps(event,ensure_ascii=False)+"\n\n"
    return StreamingResponse(generate(),media_type="text/event-stream",
                headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no"})


@app.post("/api/chat/reset")
def reset(session_id: str = "default"):
    s = app.state.service
    with s.lock:
        if session_id in s.active:
            raise HTTPException(409,"请等回答结束再重置")
        s.memory.delete_session(session_id)
    return success_response({"session_id":session_id},"会话历史已重置")


@app.get("/api/chat/stats")
def stats(session_id: str):
    mem = app.state.service.memory
    return success_response({"history_length":mem.get_history_length(session_id),
                             "session_count":mem.get_session_count()})


@app.get("/api/knowledge/search")
def search(q: str = Query(min_length=1,max_length=500),top_k: int = Query(3,ge=1,le=10)):
    rag = app.state.service.rag
    if not rag:
        raise HTTPException(503,"知识库尚未就绪")
    return success_response(rag.vs.search(q,top_k))


@app.get("/api/knowledge/metadata")
def metadata(page: int = Query(1,ge=1), key: str = Query("",max_length=60)):
    rag = app.state.service.rag
    if not rag:
        raise HTTPException(503,"知识库尚未就绪")
    return success_response(rag.vs.metadata_page(page,key,size=10))
