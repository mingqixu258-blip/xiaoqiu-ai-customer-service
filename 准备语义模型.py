"""在 PyCharm 单独运行本文件即可下载或校验可选的本地中文语义模型。"""
from pathlib import Path
import hashlib
import sys
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parent / "day05"))
from embeddings import ARTIFACTS, MODEL_DIR, REPO, REVISION


def install():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for path, digest in ARTIFACTS.items():
        dest = MODEL_DIR / Path(path).name
        if dest.is_file() and hashlib.sha256(dest.read_bytes()).hexdigest() == digest:
            print("校验通过", dest.name)
            continue
        print("正在下载", dest.name, flush=True)
        with urlopen(f"https://huggingface.co/{REPO}/resolve/{REVISION}/{path}", timeout=90) as r:
            data = r.read(26_000_000)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("文件校验失败")
        with NamedTemporaryFile(dir=MODEL_DIR, delete=False) as temp:
            temp.write(data)
        Path(temp.name).replace(dest)
    print("检索模型已就绪，请重新启动智能客服。")


if __name__ == "__main__":
    try:
        install()
    except (OSError, ValueError) as exc:
        raise SystemExit("下载或校验失败，请检查网络后重试。") from exc
