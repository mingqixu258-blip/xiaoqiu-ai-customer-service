"""运行 python -m streamlit run app/checks.py --server.port 8526 查看练习的实际标准输出。"""
from datetime import datetime
from html import escape
import os
from pathlib import Path
import subprocess
import sys
from threading import Lock
from time import perf_counter

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
CASES = [
    ("Chroma 基础增删查", "app.test_chroma_basic",
     "删除前的查询结果", "删除后与重启后的查询结果"),
    ("VectorStore 返回 metadata", "app.test_rag_full --case metadata",
     "原接口只返回三个字段", "新接口同时返回来源与类型"),
    ("知识库增量更新", "app.test_rag_full --case update",
     "追加问答前的检索结果", "追加两条问答并同步后的检索结果"),
]


@st.cache_resource
def exercise_lock():
    return Lock()


def run(command):
    env = os.environ.copy()
    env.pop("DEEPSEEK_API_KEY", None)
    env.update(OFFLINE="1", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", ANONYMIZED_TELEMETRY="False")
    with exercise_lock():
        start = perf_counter()
        result = subprocess.run(
            [sys.executable, "-m", *command.split()], cwd=ROOT, env=env,
            capture_output=True, text=True, encoding="utf-8", timeout=240,
        )
        elapsed = perf_counter() - start
    if result.returncode:
        raise RuntimeError((result.stdout + result.stderr)[-2000:])
    _, found, body = result.stdout.partition("=== BEFORE ===")
    before, sep, tail = body.partition("=== AFTER ===")
    after, passed, conclusion = tail.partition("PASS    ")
    if not (found and sep and passed and before.strip() and after.strip() and conclusion.strip()):
        raise RuntimeError("输出不完整，请在终端运行测试。")
    return (before.strip(), after.strip(), conclusion.strip(),
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"), elapsed, result.returncode)


def html(source):
    st.markdown(source, unsafe_allow_html=True)


def block(label, title, output, css):
    lines = "".join(f'<div class="out-line">{escape(line)}</div>' for line in output.splitlines())
    html(f'<section class="result {css}"><header><strong>{label}</strong>'
         f'{escape(title)}</header><div class="out-log">{lines}</div></section>')


st.set_page_config(page_title="小秋秋 | Chroma 练习验收", page_icon="🔍", layout="wide")
html("""<style>
header[data-testid="stHeader"],#MainMenu,footer {display:none}
.stApp {background:#f4f7fc;color:#132847;font-family:"Microsoft YaHei UI","Microsoft YaHei",sans-serif}
.stMainBlockContainer {max-width:1280px;padding:30px 44px 35px}
.top {display:flex;align-items:center;gap:13px;color:#3056c6;font-size:16px;font-weight:650;line-height:34px;margin-bottom:15px}
.top b {background:#355ce4;color:white;font:700 22px/34px Arial;text-align:center;width:34px;border-radius:10px}
.top span {color:#516584;margin-left:auto;font-weight:400;font-size:15px}
.headline {font-size:32px;line-height:1.35;font-weight:bold;letter-spacing:.3px}
.stApp button[kind] {min-height:43px;border-radius:9px;font-weight:600}
.stApp button[kind] p {font-size:16px}
.command {display:flex;gap:22px;align-items:center;flex-wrap:wrap;padding:14px 20px;
background:#172944;color:#e9f3ff;border-radius:10px;font:17px/1.5 Consolas,"Microsoft YaHei",monospace}
.command time {margin-left:auto;color:#c4d4ed;font-size:15px}
.command b {color:#83e6d0}
.result {background:white;overflow:hidden;border:1px solid #dae2ef;border-radius:12px;margin-bottom:14px}
.result header {display:flex;gap:21px;align-items:center;line-height:44px;font-size:17px;
font-weight:600;border-bottom:1px solid #e4eaf4;color:#344764;background:#fbfcff}
.result strong {color:#345acd;padding-left:21px}
.end strong {color:#06765f}
.out-log {padding:12px 22px 14px;background:white}
.out-log .out-line {white-space:pre-wrap;overflow-wrap:anywhere;margin:0;color:#142945;
font:18px/1.8 Consolas,"Microsoft YaHei UI",monospace}
.pass {background:#e2f6ee;color:#086048;line-height:1.6;padding:15px 20px;border-radius:10px;font-size:17px}
.pass b {margin-right:20px}
.pass span {float:right;font:16px/1.7 Consolas,monospace}
</style>""")
html('<div class="top"><b>Q</b>小秋秋智能客服系统　 /　 Day06 练习验收'
     '<span>Chroma　 /　 BGE-small-zh-v1.5　 /　 ./chroma_db_test</span></div>')

idx = st.session_state.setdefault("exercise", 0)
buttons = st.columns(3)
for i, name in enumerate(["练习一　增删查", "练习二　元数据", "练习三　增量更新"]):
    if buttons[i].button(name, width="stretch", type="primary" if i == idx else "secondary"):
        st.session_state.exercise = i
        st.rerun()
title, command, before_label, after_label = CASES[idx]
heading, action = st.columns([5, 1], vertical_alignment="center")
with heading:
    html(f'<div class="headline">{escape(title)}</div>')
key = f"result_{idx}"
if action.button("重新运行" if key in st.session_state else "运行测试", icon=":material/play_arrow:",
                 width="stretch", key=f"run_{idx}"):
    st.session_state.pop(key, None)
    try:
        with st.spinner("正在运行独立的 Python 测试进程…"):
            st.session_state[key] = run(command)
        st.rerun()
    except (RuntimeError, subprocess.TimeoutExpired, OSError) as exc:
        st.error("测试失败，请检查依赖与本地模型。")
        st.code(str(exc))
        st.stop()
if key not in st.session_state:
    st.info("点击“运行测试”查看实际输出。测试使用独立练习集合，不调用付费模型。")
    st.stop()

before, after, summary, stamp, seconds, exitcode = st.session_state[key]
html(f'<div class="command"><b>运行命令</b>python -m {escape(command)}'
     f'<time>{stamp}　 {seconds:.2f} s</time></div>')
mode = st.radio("查看范围", ["前后对照", "仅测试前", "仅测试后"], horizontal=True,
                label_visibility="collapsed", key=f"mode_{idx}")
if mode != "仅测试后":
    block("测试前", before_label, before, "start")
if mode != "仅测试前":
    block("测试后", after_label, after, "end")
    html(f'<div class="pass"><span>exit code {exitcode}</span><b>PASS</b>{escape(summary)}</div>')
