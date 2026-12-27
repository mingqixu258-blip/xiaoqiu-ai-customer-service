"""Day03 Streamlit 界面。通过同一个 FastAPI 后端读写会话、展示 Chroma 原表。"""
from html import escape
import json
import math
import sys
from pathlib import Path
from uuid import uuid4
import httpx
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from day04.config import API, ROOT

st.set_page_config(page_title="小秋秋 · 智能客服系统",page_icon="💬",layout="wide")
st.markdown("<style>"+(ROOT/"day03/style.css").read_text("utf8")+"</style>",unsafe_allow_html=True)
state=st.session_state
state.setdefault("sid",uuid4().hex)
state.setdefault("messages",[])
state.setdefault("page","客服对话")


def html(value):
    st.markdown(value,unsafe_allow_html=True)


def get(path, **params):
    r=httpx.get(API+path,params=params,trust_env=False,timeout=12)
    return r.raise_for_status().json()["data"]


try:
    health=get("/health")
except httpx.HTTPError:
    st.error("连接不到客服后端，请运行项目根目录的 main.py。")
    st.stop()

with st.sidebar:
    html('<div class="brand"><b>Q</b><div>小秋秋<small>智能客服系统</small></div></div>')
    html('<div class="slabel">工作区</div>')
    for name,ico in [("客服对话","forum"),("向量知识库","database")]:
        if st.button(name,icon=f":material/{ico}:",width="stretch",
                     type="primary" if state.page==name else "secondary"):
            state.page=name
            st.rerun()
    html('<div class="slabel">对话设置</div>')
    use_rag=st.toggle("RAG 知识库检索",value=True,key="rag_on")
    use_model=st.toggle("DeepSeek 在线回答",value=False,disabled=not health["online"],key="llm_on")
    if use_model:
        html('<div class="sideinfo">按量计费，仅使用模拟提问。</div>')
    else:
        html('<div class="sideinfo">本地模式，不调用付费模型。</div>')
    if st.button("重置对话",icon=":material/restart_alt:",width="stretch"):
        try:
            httpx.post(API+"/api/chat/reset",params={"session_id":state.sid},trust_env=False).raise_for_status()
            state.sid=uuid4().hex
            state.messages=[]
            state.page="客服对话"
            st.rerun()
        except httpx.HTTPError:
            st.error("重置失败，请稍后再试。")
    count=health["documents"]
    html(f"""<div class="system"><div class="slabel">运行状态</div>
    <p><i></i> FastAPI 已连接</p><p><i class="{'off' if not count else ''}"></i> Chroma　{count} 条知识</p>
    <div class="sideinfo">{health['embedding']}<br>本次会话已完成 {len(state.messages)} 轮</div></div>""")

def metadata():
    html('<div class="crumb">向量知识库　 /　 Chroma 数据浏览</div>')
    html('<div class="big">embedding_metadata</div><div class="muted">chroma_db / chroma.sqlite3　　·　　持久化集合的文档原文与元数据</div>')
    if not count:
        st.warning("知识库尚未就绪，请运行准备语义模型.py 后重新启动。")
        return
    left,right=st.columns([3,1],vertical_alignment="center")
    with left:
        key=st.selectbox("字段筛选",["全部字段","chroma:document","source","type","line","part"],label_visibility="collapsed")
    with right:
        page=st.number_input("页码",min_value=1,value=1,step=1,key="p"+key,label_visibility="collapsed")
    data=get("/api/knowledge/metadata",page=page,key="" if key=="全部字段" else key)
    pages=max(1,math.ceil(data["total"]/data["size"]))
    html(f"""<div class="tablebar"><strong>集合　{escape(data['collection'])}</strong>
    <span>{data['count']} 条文档　 /　 {data['dimension']} 维向量　 /　 {data['total']} 行记录</span>
    <span>第 {page} / {pages} 页</span></div>""")
    if not data["rows"]:
        st.info("当前页没有结果，请减小页码。")
        return
    table="<div class='grid'><table><thead><tr>"+"".join(
        f"<th>{escape(k)}</th>" for k in data["rows"][0])+"</tr></thead><tbody>"
    for row in data["rows"]:
        table+="<tr>"
        for k,v in row.items():
            val=escape(str(v)) if v is not None else "<em>NULL</em>"
            table+=f"<td>{val}</td>"
        table+="</tr>"
    html(table+"</tbody></table></div>")
    html('<div class="foot">只读查询　　相同 id 的记录属于同一条文档，source 和 line 可定位原始资料。</div>')


def turn(q,data):
    html(f'<div class="question"><span>{escape(q)}</span></div>')
    sources=data.get("sources",[])
    ref=""
    if sources:
        doc=sources[0]
        m=doc["metadata"]
        unit={".pdf":"页",".docx":"段"}.get(Path(m["source"]).suffix.lower(),"行")
        ref=f'<div class="cite">来源　{escape(m["source"])}　·　第 {m["line"]} {unit}　　 余弦相似度　{1-doc["distance"]:.3f}</div>'
    html(f"""<div class="response"><b>Q</b><div><div class="author">小秋秋<span>{escape(data['mode'])}</span></div>
    <div class="copy">{escape(data['reply'])}</div>{ref}</div></div>""")
    if data.get("notice"):
        st.caption(data["notice"])


def ask(q):
    with st.spinner("正在核对资料…"):
        html(f'<div class="question"><span>{escape(q)}</span></div>')
        slot=st.empty()
        msg=""
        payload={"session_id":state.sid,"message":q,"use_model":use_model,"use_rag":use_rag}
        try:
            with httpx.stream("POST",API+"/api/chat/stream",json=payload,timeout=55,trust_env=False) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if not line.startswith("data: "):
                        continue
                    event=json.loads(line[6:])
                    if event.get("error"):
                        st.warning(event["error"])
                        return
                    if event["done"]:
                        state.messages.append((q,event["data"]))
                        state.messages=state.messages[-30:]
                        st.rerun()
                    msg="" if event.get("replace") else msg+event.get("content","")
                    slot.text(msg+" ▍")
        except (httpx.HTTPError,ValueError):
            st.error("本轮请求失败，请确认后端已启动。")
            return
        st.warning("回复中断，请重试。")


def chat():
    label="已开启知识库检索" if use_rag and count else "普通对话"
    html(f'<div class="crumb">数码商城　 /　 客服对话<span class="live"><i></i>{label}</span></div>')
    if not count:
        st.warning("向量检索暂不可用，请检查模型或知识库目录。")
    if not state.messages:
        html("""<div class="welcome"><div class="greeting">您好，我是小秋秋</div>
        <h1>今天想了解什么？</h1><p>从挑选数码产品到办理退换货，我可以帮您查找相关资料。</p></div>""")
        html('<div class="heading">常见问题</div>')
        examples=[("包裹怎么查？","帮我查一下订单ORD001","local_shipping"),
                  ("商品咨询","iPhone 15 Pro多少钱？","smartphone"),
                  ("退货与退款","怎么退货？","assignment_return"),
                  ("会员服务","会员退货有优惠吗？","loyalty")]
        with st.container(key="choices"):
            for i in [0,2]:
                for col,(short,q,icon) in zip(st.columns(2),examples[i:i+2]):
                    if col.button(f"**{short}**　　{q}",icon=f":material/{icon}:",key=icon,width="stretch"):
                        state.pending=q
        html('<div class="foot">本系统使用课程模拟数据，请勿输入真实订单或个人敏感信息。</div>')
    else:
        html('<div class="chathead">客服对话</div>')
        for q,data in state.messages:
            turn(q,data)
    q=st.chat_input("输入商品、订单或售后问题…",max_chars=500)
    q=q or state.pop("pending",None)
    if q and q.strip():
        ask(q.strip())


if state.page=="向量知识库":
    metadata()
else:
    chat()
