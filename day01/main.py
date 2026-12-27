"""Day01 FastAPI 入门与课后作业。运行 python -m day01.main 可单独检查模型。"""
from itertools import count
from fastapi import FastAPI, HTTPException, Query
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, EmailStr, Field, SecretStr
from starlette.exceptions import HTTPException as StarletteHTTPException

from day01.services.llm import DeepSeekAdapter
from day04.config import model_key


class UserRegister(BaseModel):
    username: str = Field(min_length=3, max_length=20)
    password: SecretStr = Field(min_length=6, max_length=20)
    email: EmailStr


class UserMessage(BaseModel):
    content: str = Field(min_length=1, max_length=500)
    user_name: str = "匿名"


class EchoMessage(BaseModel):
    message: str = Field(min_length=1, max_length=500)


def success_response(data=None, msg="success"):
    return {"code":0, "msg":msg, "data":data}


def error_response(code, msg, data=None):
    return {"code":code, "msg":msg, "data":data}


def register_routes(app: FastAPI):
    users, ids = {}, count(1)

    @app.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        err = exc.errors()[0]
        field = err["loc"][-1]
        msg = "请求参数校验失败"
        if field == "temperature":
            msg = "temperature参数必须在0-2之间"
        if field == "message":
            msg = "消息长度不能超过500字" if err["type"] == "string_too_long" else "消息内容不能为空"
        if field == "email":
            msg = "邮箱格式不正确"
        status = 422 if err["loc"][0] == "path" else 400
        return JSONResponse(error_response(status, msg), status_code=status)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request, exc):
        return JSONResponse(error_response(exc.status_code, str(exc.detail)), status_code=exc.status_code)

    @app.exception_handler(Exception)
    async def failure(request, exc):
        return JSONResponse(error_response(500,"服务异常，请检查运行状态"), status_code=500)

    @app.get("/")
    def home():
        return success_response({"message":"智能客服系统运行中","status":"running"})

    @app.get("/user/{user_id}")
    def user(user_id: int):
        return success_response({"user_id":user_id,"name":f"用户{user_id}"})

    @app.get("/products")
    def products(category: str, page: int = Query(1,ge=1)):
        return success_response({"category":category, "page":page, "items":[]})

    @app.post("/api/say")
    def say(body: UserMessage):
        return success_response({"reply":f"{body.user_name}说：{body.content}"})

    @app.post("/api/echo")
    def echo(body: EchoMessage):
        return success_response({"echo":f"你说了：{body.message}"})

    @app.post("/api/register")
    def register(body: UserRegister):
        # 只演示注册格式，不保存密码。请只使用虚构资料。
        uid = next(ids)
        users[uid] = {"id":uid, "name":body.username, "email":body.email}
        return success_response({"user_id":uid,"username":body.username})

    @app.get("/api/user/{user_id}")
    def profile(user_id: int):
        if user_id < 1:
            raise HTTPException(400,"用户ID无效")
        return success_response(users.get(user_id,{"id":user_id,"name":f"用户{user_id}","email":f"user{user_id}@test.com"}))


def test_deepseek():
    if not model_key():
        print("未设置密钥，跳过在线请求。")
        return
    print(DeepSeekAdapter().chat([{"role":"user","content":"请仅回复：智能客服连接成功"}]))


if __name__ == "__main__":
    test_deepseek()
