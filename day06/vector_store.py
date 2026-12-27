"""Day06 Chroma 持久化集合、增量同步与 SQLite 原表只读查询。"""
from hashlib import sha256
from pathlib import Path
import sqlite3
from contextlib import closing
from uuid import uuid4

import chromadb
from chromadb.config import Settings

from day05.embeddings import local_encoder
from day04.config import config


class VectorStore:
    def __init__(self, collection_name="knowledge", path=None):
        self.model = local_encoder()
        self.path = Path(path or config.CHROMA_DB_DIR).resolve()
        self.client = chromadb.PersistentClient(path=str(self.path),
            settings=Settings(anonymized_telemetry=False, chroma_api_impl="chromadb.api.segment.SegmentAPI"))
        self.collection = self.client.get_or_create_collection(
            name=collection_name, embedding_function=None,
            metadata={"hnsw:space":"cosine", "hnsw:num_threads":1})

    def add_documents(self, documents, metadatas=None, ids=None):
        if not documents:
            return []
        ids = ids or [uuid4().hex for _ in documents]
        for start in range(0, len(documents), 32):
            sl = slice(start,start+32)
            self.collection.upsert(ids=ids[sl], documents=documents[sl],
                metadatas=metadatas[sl] if metadatas else None,
                embeddings=self.model.encode(documents[sl]))
        return ids

    def sync(self, kb):
        """同一来源、位置和分片使用稳定 ID，内容变化时只重算有变化的向量。"""
        old = self.collection.get(include=["documents","metadatas"])
        rows = dict(zip(old["ids"],zip(old["documents"],old["metadatas"])))
        pending, seen = [], set()
        for text,m in zip(kb.documents,kb.metadatas):
            ref = f"{m['source']}|{m['line']}|{m['part']}"
            uid = "kb_" + sha256(ref.encode()).hexdigest()[:16]
            seen.add(uid)
            if rows.get(uid)!=(text,m):
                pending.append((uid,text,m))
        if pending:
            ids,docs,metas = zip(*pending)
            self.add_documents(list(docs),list(metas),list(ids))
        stale = list(rows.keys()-seen)
        if stale:
            self.delete(stale)
        return {"count":self.count(),"written":len(pending),"removed":len(stale)}

    def search(self, query, top_k=3, source=None):
        if not self.count():
            return []
        r = self.collection.query(query_embeddings=self.model.encode(query, is_query=True),
             n_results=min(top_k,self.count()), where={"source":source} if source else None,
             include=["documents","distances","metadatas"])
        return [{"id":uid,"text":t,"distance":round(d,5),"metadata":m or {}}
                for uid,t,d,m in zip(*(r[key][0] for key in ("ids","documents","distances","metadatas")))]

    def count(self):
        return self.collection.count()

    def delete(self, ids):
        if ids:
            self.collection.delete(ids=ids)

    def clear(self):
        self.delete(self.collection.get(include=[])["ids"])

    def get_all(self):
        return self.collection.get(include=["documents"])["documents"]

    def metadata_page(self, page=1, key="", size=12):
        # 只允许参数化、只读查询，范围限定为正在使用的 Chroma 集合。
        url = (self.path/"chroma.sqlite3").as_uri() + "?mode=ro"
        join = """ FROM embedding_metadata m JOIN embeddings e ON m.id=e.id
                   JOIN segments s ON e.segment_id=s.id JOIN collections c ON s.collection=c.id
                   WHERE c.id=? """
        args = (str(self.collection.id),)
        if key:
            join += " AND m.key=?"
            args += (key,)
        with closing(sqlite3.connect(url,uri=True)) as db:
            db.row_factory = sqlite3.Row
            total = db.execute("SELECT COUNT(*)"+join,args).fetchone()[0]
            sql = "SELECT m.*"+join+" ORDER BY m.id, m.key LIMIT ? OFFSET ?"
            rows = [dict(r) for r in db.execute(sql, args+(size,(page-1)*size))]
            dimension = db.execute("SELECT dimension FROM collections WHERE id=?",args[:1]).fetchone()[0]
        return dict(rows=rows,total=total,dimension=dimension,page=page,size=size,
                    collection=self.collection.name,count=self.count())
