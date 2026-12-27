"""Day05 文件知识库。文本逐行切分，Word 按段落，PDF 按页记录出处。"""
from pathlib import Path
from day04.config import config


def sections(p):
    if p.suffix.lower() in {".txt", ".md"}:
        yield from enumerate(p.read_text("utf-8-sig").splitlines(), 1)
    elif p.suffix.lower()==".docx":
        from docx import Document
        yield from enumerate((a.text for a in Document(p).paragraphs), 1)
    elif p.suffix.lower()==".pdf":
        from pypdf import PdfReader
        for page, item in enumerate(PdfReader(str(p)).pages, 1):
            yield page, item.extract_text() or ""


class KnowledgeBase:
    def __init__(self, kb_dir=None):
        self.kb_dir = Path(kb_dir or config.KNOWLEDGE_BASE_DIR)
        self.documents, self.metadatas = [], []

    def load_from_directory(self):
        docs, meta = [], []
        for p in sorted(self.kb_dir.iterdir()):
            if not p.is_file() or p.is_symlink() or p.name.startswith((".", "~$")):
                continue
            for line, text in sections(p):
                text = text.strip()
                if not text or text.startswith("#") or (text.startswith("【") and text.endswith("】")):
                    continue
                for start in range(0, len(text), 350):
                    docs.append(text[start:start+350])
                    meta.append({"source":p.name, "type":p.stem, "line":line, "part":1+start//350})
        if not docs:
            raise ValueError("知识库为空，请先加入文档。")
        self.documents, self.metadatas = docs, meta
        return len(docs)

    def size(self):
        return len(self.documents)

    def get_all(self):
        return list(self.documents)
