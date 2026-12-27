"""PyCharm 运行这个文件即可同时启动后端和前端。"""
import argparse
from pathlib import Path
import os
import socket
import subprocess
import sys
import time
import webbrowser
import urllib.request

ROOT = Path(__file__).resolve().parent


def run():
    parser = argparse.ArgumentParser(description="小秋秋智能客服系统")
    parser.add_argument("--offline",action="store_true")
    parser.add_argument("--headless",action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    tmp = ROOT/".runtime/tmp"
    tmp.mkdir(exist_ok=True,parents=True)
    os.environ.update(TEMP=str(tmp),TMP=str(tmp),PYTHONUTF8="1",PYTHONDONTWRITEBYTECODE="1",
                      ANONYMIZED_TELEMETRY="False",LANGSMITH_TRACING="false",LANGCHAIN_TRACING_V2="false",
                      STREAMLIT_BROWSER_GATHER_USAGE_STATS="false")
    local = ROOT/".venv"/("Scripts/python.exe" if os.name=="nt" else "bin/python")
    if local.exists() and Path(sys.executable).absolute()!=local.absolute():
        return subprocess.call([str(local),"-B",__file__,*sys.argv[1:]])
    if args.offline:
        os.environ["OFFLINE"]="1"
    from day04.config import API, WEB, config
    for port in (config.PORT,config.WEB_PORT):
        with socket.socket() as sock:
            try:
                sock.bind((config.HOST,port))
            except OSError:
                raise SystemExit(f"端口 {port} 已占用，请检查已启动的服务或在 .env 中更换端口。")
    proc = []
    def launch(cmd, url, front=False):
        env = os.environ.copy()
        if front:
            env.pop("DEEPSEEK_API_KEY", None)
        child = subprocess.Popen([sys.executable,"-B","-m",*cmd],env=env,cwd=ROOT)
        proc.append(child)
        client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        for _ in range(180):
            if child.poll() is not None:
                raise SystemExit("服务启动失败，请检查依赖")
            try:
                with client.open(url,timeout=2) as r:
                    if r.status==200:
                        return
            except OSError:
                time.sleep(.5)
        raise SystemExit("等待服务超时")
    try:
        launch(["uvicorn","day04.main:app","--host",config.HOST,"--port",str(config.PORT),
                "--no-access-log"],API+"/health")
        launch(["streamlit","run","day03/streamlit_app.py","--server.address",config.HOST,
                "--server.port",str(config.WEB_PORT),"--server.headless=true"],WEB+"/_stcore/health",True)
        print("智能客服",WEB," 接口文档",API+"/docs",flush=True)
        if not args.headless:
            webbrowser.open(WEB)
        while all(p.poll() is None for p in proc):
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        for child in reversed(proc):
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=12)


if __name__=="__main__":
    sys.exit(run())
