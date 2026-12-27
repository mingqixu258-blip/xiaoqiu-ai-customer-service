"""Day03 LangChain 对话服务、工具路由和流式输出。"""
import re
from threading import RLock
from time import sleep
from uuid import uuid4

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from day02.conversation import ConversationManager
from day02.system_prompts import SYSTEM_PROMPT, WELCOME_MESSAGE
from day04.config import config, model_key

PROMPT = ChatPromptTemplate.from_messages([
    ("system",SYSTEM_PROMPT),
    MessagesPlaceholder("history"),
    ("human","本轮检索资料：\n{context}\n用户提问：{question}"),
])


@tool
def query_order(order_id: str) -> str:
    """按课程模拟订单号查询订单，不访问真实个人数据。"""
    orders = {"ORD001":"iPhone 15 Pro 已发货，物流状态为运输中。",
              "ORD002":"华为 Mate 80 已付款，正在备货。"}
    return f"模拟订单 {order_id}，"+orders.get(order_id,"未找到该订单，请核对订单号。")


@tool
def query_product(product: str) -> str:
    """查询课程模拟商品价格和库存。"""
    catalog = {"iphone15pro":"iPhone 15 Pro 售价 7999 元起，有 128GB、256GB、512GB 三种规格。",
               "华为mate80":"华为 Mate 80 目前有货，售价 4999 元起。"}
    return catalog[product]


def local_action(text, history):
    order = re.search(r"\bORD\d+\b",text,re.I) or re.search("ORD[0-9]+",text,re.I)
    if order:
        return "订单工具", query_order.invoke({"order_id":order.group().upper()})
    for product in ("iphone15pro","华为mate80"):
        if product in text.replace(" ","").lower() and re.search("多少钱|价格|售价|有货|库存",text):
            return "商品工具", query_product.invoke({"product":product})
    if re.search("我叫什|我的名字|记得我是谁",text):
        for m in reversed(history):
            match = re.search(r"(?:我叫|叫我|我的名字是)([\w]{1,12})", m["content"])
            if m["role"]=="user" and match and not match[1].startswith("什么"):
                return "会话记忆", f"您之前说您叫{match[1]}。"
        return "会话记忆","这段对话里您还没有告诉我名字。"
    name = re.fullmatch(r"(?:你好[，, ]*)?(?:我叫|叫我|我的名字是)(\w{1,12})[。！!]*",text)
    if name:
        return "会话记忆",f"{name[1]}，您好！有什么需要我帮忙的？"
    if "转人工" in text:
        return "服务说明","请在商城的帮助中心选择人工客服。本系统仅供教学演示，不会实际转接。"
    return "", ""


class LangChainChatService:
    def __init__(self, rag=None):
        self.rag = rag
        self.memory = ConversationManager(max_history=config.MAX_HISTORY)
        self.lock = RLock()
        self.active = set()
        self.chain = None
        if model_key():
            model = ChatOpenAI(model=config.DEEPSEEK_MODEL, api_key=model_key(),
                    base_url=config.BASE_URL, timeout=35, max_retries=0,
                    max_tokens=240, use_responses_api=False,
                    extra_body={"thinking":{"type":"disabled"}})
            self.chain = model

    def events(self, req):
        sid = req.session_id or uuid4().hex
        with self.lock:
            if sid in self.active:
                yield {"done":True,"error":"本轮回复尚未结束","session_id":sid}
                return
            self.active.add(sid)
            history = self.memory.get_history(sid)
        try:
            mode, answer = local_action(req.message, history)
            evidence, notice = [], ""
            if not mode:
                if self.rag and req.use_rag:
                    try:
                        evidence = self.rag.retrieve(req.message,history)
                    except Exception:
                        notice = "知识库检索失败，已切换普通对话。"
                elif req.use_rag:
                    notice = "向量库未就绪，已切换普通对话。"
                top = evidence[:1]
                context = "\n".join(r["text"] for r in top)
                if self.chain and req.use_model:
                    try:
                        payload = {"history": history, "question":req.message,
                                   "context":context or "无资料，仅可闲聊或请求补充信息。"}
                        pipeline = PROMPT | self.chain.bind(temperature=req.temperature) | StrOutputParser()
                        for part in pipeline.stream(payload):
                            if part:
                                answer += part
                                yield {"content":part,"done":False}
                        if not answer.strip():
                            raise ValueError("响应为空")
                        mode = "DeepSeek + RAG" if top else "DeepSeek"
                    except Exception:
                        if answer:
                            yield {"replace":True,"done":False}
                        answer = ""
                        notice = "在线模型暂时不可用，已切换本地回复。"
                if not mode:
                    if top:
                        mode, answer = "本地 RAG 摘录", context
                    else:
                        mode = "本地客服"
                        answer = WELCOME_MESSAGE if re.search("你好|您好|在吗|hello",req.message,re.I) else "暂时没有找到依据，请补充商品名、订单编号或售后问题。"
                evidence = top
            if not mode.startswith("DeepSeek"):
                for i in range(0,len(answer),4):
                    yield {"content":answer[i:i+4],"done":False}
                    sleep(0.012)
            with self.lock:
                self.memory.add_message(sid,"user",req.message)
                self.memory.add_message(sid,"assistant",answer)
                length = self.memory.get_history_length(sid)
        finally:
            with self.lock:
                self.active.discard(sid)
        yield {"done":True,"content":"[DONE]","session_id":sid,
               "data":{"session_id":sid,"reply":answer,"mode":mode,"sources":evidence,
                       "notice":notice,"history_length":length}}

    def chat(self, req):
        for event in self.events(req):
            if event["done"]:
                return event
