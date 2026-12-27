"""本地中文向量。模型与分词器固定版本，启动服务不会访问模型站点。"""
from functools import lru_cache
import hashlib
from pathlib import Path


MODEL_DIR = Path(__file__).resolve().parents[1] / ".runtime" / "models" / "bge-small-zh-v1.5"
REPO = "Xenova/bge-small-zh-v1.5"
REVISION = "75c43b069aac4d136ba6bc1122f995fedcfd2781"
ARTIFACTS = {
    "tokenizer.json": "48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26",
    "onnx/model_quantized.onnx": "15b717c382bcb518ba457b93ea6850ede7f4f1cd8937454aa06972366cd19bcc",
}


class BGE:
    name = "BGE-small-zh-v1.5"
    tag = "bge-q8-cls-1-" + REVISION[:8]
    instruction = "为这个句子生成表示以用于检索相关文章："

    def __init__(self, folder=MODEL_DIR):
        # Miniconda 附带的旧 VC++ 库会令 ONNX Runtime 在导入时退出。
        # 只为当前进程预载 Windows 系统库，不修改 PATH 或系统安装。
        import sys
        if sys.platform == "win32":
            import ctypes
            system = ctypes.create_unicode_buffer(32768)
            if not ctypes.windll.kernel32.GetSystemDirectoryW(system, len(system)):
                raise OSError("无法定位系统运行库")
            self._runtime = [ctypes.WinDLL(str(Path(system.value) / name)) for name in
                             ("msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll", "vcruntime140_1.dll")]
        import onnxruntime as ort
        from tokenizers import Tokenizer
        for path, digest in ARTIFACTS.items():
            if hashlib.sha256((folder / Path(path).name).read_bytes()).hexdigest() != digest:
                raise ValueError("本地检索模型文件不完整")
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json")).compile()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(folder / "model_quantized.onnx"),
                                            sess_options=options, providers=["CPUExecutionProvider"])
        self.inputs = [i.name for i in self.session.get_inputs()]

    def encode(self, texts, *, is_query=False):
        import numpy as np
        texts = [texts] if isinstance(texts, str) else texts
        prefix = self.instruction if is_query else ""
        vectors = []
        for start in range(0, len(texts), 8):
            batch = self.tokenizer.encode_batch([prefix + t for t in texts[start:start+8]])
            width = min(512, max(len(e.ids) for e in batch))
            ids = np.zeros((len(batch),width), dtype=np.int64)
            mask = np.zeros_like(ids)
            for idx, entry in enumerate(batch):
                row = entry.ids
                if len(row) > width:
                    row = row[:width-1] + [row[-1]]  # 末尾保留 SEP
                ids[idx, :len(row)] = row
                mask[idx, :len(row)] = 1
            fields = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
            feed = {k: fields[k] for k in self.inputs}
            hidden = self.session.run(None, feed)[0]
            cls = hidden[:, 0, :]
            norm = np.linalg.norm(cls, axis=1, keepdims=True)
            if not np.all(np.isfinite(norm)) or np.any(norm <= 0):
                raise ValueError("无效检索向量")
            vectors.extend((cls / norm).tolist())
        return vectors


@lru_cache(maxsize=1)
def local_encoder():
    return BGE()
