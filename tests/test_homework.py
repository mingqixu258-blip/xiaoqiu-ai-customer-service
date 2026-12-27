"""按六份讲义验收。使用隔离的模拟用户，不发起付费请求。"""
import json
import os
import sqlite3
from contextlib import closing
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from day04.config import config
from day04.main import app
from day02.conversation import ConversationManager
from day05.knowledge_base import KnowledgeBase


class Course(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict(os.environ,OFFLINE="1"):
            cls.c=TestClient(app).__enter__()
        cls.addClassCleanup(cls.c.__exit__,None,None,None)

    def ask(self,message,sid="test",**options):
        r=self.c.post("/api/chat",json={"session_id":sid,"message":message,"use_model":False,**options})
        self.assertEqual(r.status_code,200)
        return r.json()["data"]

    def test_routes(self):
        self.assertEqual(self.c.get("/").json()["data"]["message"],"智能客服系统运行中")
        self.assertEqual(self.c.get("/user/123").json()["data"]["name"],"用户123")
        self.assertEqual(self.c.get("/user/abc").status_code,422)
        self.assertEqual(self.c.get("/products?category=手机&page=2").json()["data"]["page"],2)
        self.assertEqual(self.c.get("/docs").status_code,200)

    def test_say_echo(self):
        self.assertEqual(self.c.post("/api/say",json={"content":"你好"}).json()["data"]["reply"],"匿名说：你好")
        self.assertEqual(self.c.post("/api/echo",json={"message":"你好"}).json()["data"]["echo"],"你说了：你好")

    def test_users(self):
        body={"username":"tester","email":"student@example.com","password":"sample123"}
        r=self.c.post("/api/register",json=body)
        self.assertEqual(r.status_code,200)
        self.assertNotIn(body["password"],r.text)
        uid=r.json()["data"]["user_id"]
        self.assertEqual(self.c.get(f"/api/user/{uid}").json()["data"]["email"],body["email"])
        for changes in ({"username":"ab"},{"password":"12345"},{"email":"bad"}):
            res=self.c.post("/api/register",json=body|changes)
            self.assertEqual(res.status_code,400)
            self.assertNotIn(body["password"],res.text)
        self.assertEqual(self.c.get("/api/user/0").json()["code"],400)

    def test_validation(self):
        for q,t in (("",1),("    ",1),("字"*501,0.2),("你好",2.5),("你好",-1)):
            r=self.c.post("/api/chat",json={"message":q,"temperature":t})
            self.assertEqual(r.status_code,400)
            self.assertEqual(set(r.json()),{"code","msg","data"})

    def test_history_capacity(self):
        m=ConversationManager(1)
        for role in ["user","assistant"]*2:
            m.add_message("a",role,"测试")
        self.assertEqual(m.get_history_length("a"),2)
        self.assertEqual(m.get_session_count(),1)
        m.clear_session("a")
        self.assertEqual(m.get_history_length("a"),0)

    def test_memory_reset(self):
        self.ask("我叫小林","aa")
        self.assertIn("小林",self.ask("我叫什么","aa")["reply"])
        self.assertNotIn("小林",self.ask("我叫什么","bb")["reply"])
        self.assertEqual(self.c.get("/api/chat/stats?session_id=aa").json()["data"]["history_length"],4)
        self.c.post("/api/chat/reset?session_id=aa")
        self.assertNotIn("小林",self.ask("我叫什么","aa")["reply"])

    def test_tools(self):
        self.assertIn("已发货", self.ask("查订单ORD001")["reply"])
        self.assertIn("7999", self.ask("iPhone 15 Pro多少钱")["reply"])
        self.assertIn("有货", self.ask("华为Mate80有货吗")["reply"])

    def test_sse(self):
        r=self.c.post("/api/chat/stream",json={"message":"如何申请发票","use_model":False})
        self.assertIn("text/event-stream",r.headers["content-type"])
        events=[json.loads(x[6:]) for x in r.iter_lines() if x.startswith("data: ")]
        self.assertEqual(events[-1]["content"],"[DONE]")
        self.assertEqual("".join(e["content"] for e in events[:-1]),events[-1]["data"]["reply"])
        self.assertIn("发票",events[-1]["data"]["reply"])

    def test_rag(self):
        for q,term,file in [("怎么退货？","7天","售后政策.txt"),("那退款要多久？","3至5个工作日","售后政策.txt"),
                            ("会员退货有优惠吗？","免费退换","会员权益.txt")]:
            d=self.ask(q,"rag")
            self.assertIn(term,d["reply"])
            self.assertEqual(d["sources"][0]["metadata"]["source"],file)

    def test_metadata_matches_sqlite(self):
        data=self.c.get("/api/knowledge/metadata").json()["data"]
        kb=KnowledgeBase()
        self.assertEqual(data["count"],kb.load_from_directory())
        self.assertEqual(data["dimension"],512)
        self.assertGreaterEqual(data["total"],data["count"])
        with closing(sqlite3.connect((config.CHROMA_DB_DIR/"chroma.sqlite3").as_uri()+"?mode=ro",uri=True)) as db:
            db.row_factory=sqlite3.Row
            first=db.execute("SELECT * FROM embedding_metadata ORDER BY id,key LIMIT 1").fetchone()
            self.assertEqual(dict(first),data["rows"][0])

    def test_new_faq(self):
        for text in ("如何开启电子保修卡？","如何预约旧机回收？"):
            rows=self.c.get("/api/knowledge/search",params={"q":text,"top_k":2}).json()["data"]
            self.assertIn(text,rows[0]["text"])
            self.assertEqual(rows[0]["metadata"]["type"],"faq")

    def test_no_result(self):
        with patch.object(app.state.service.rag,"retrieve",side_effect=RuntimeError):
            response=self.ask("想咨询商品","broken")
            self.assertFalse(response["sources"])
            self.assertIn("检索失败",response["notice"])
