# 小秋秋智能客服系统

一套按六天实训内容组织的数码商城客服。前端用 Streamlit，后端用 FastAPI。LangChain 组织历史消息和检索结果，Chroma 保存 BGE 中文向量。商品、订单、价格和售后政策都是课堂模拟数据。

## 作业截图

| Streamlit 前端主页面 | RAG 知识库对话 | Chroma 元数据 |
| --- | --- | --- |
| [![客服首页](提交材料/01_Streamlit前端主页面.png)](提交材料/01_Streamlit前端主页面.png) | [![三轮追问](提交材料/02_RAG知识库对话记录.png)](提交材料/02_RAG知识库对话记录.png) | [![元数据表](提交材料/03_embedding_metadata数据.png)](提交材料/03_embedding_metadata数据.png) |

第二张图使用同一会话依次询问“怎么退货？”“那退款要多久？”“会员退货有优惠吗？”。回答下方的文件和行号对应本项目的售后政策与会员权益。

第三张图来自实际运行的 Chroma 数据库。系统以只读模式查询 `chroma_db/chroma.sqlite3` 中的 `embedding_metadata` 表。默认资料共 89 条，每条对应原文、来源、行号、片段号和类别 5 行元数据，合计 445 行。向量维度为 512。

## 安装与运行

本项目在 Windows x64、Python 3.12 下验证。PyCharm 打开项目根目录，选择项目下的 `.venv\Scripts\python.exe`。若已装好依赖和语义模型，直接运行根目录的 `main.py`。

首次从仓库下载后，在项目根目录用 PowerShell 执行以下命令。安装依赖和准备模型需要联网。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-cache-dir -r requirements.txt
.\.venv\Scripts\python.exe 准备语义模型.py
.\.venv\Scripts\python.exe main.py
```

启动器仅监听本机。访问 [Streamlit 首页](http://127.0.0.1:8501) 或 [FastAPI 接口文档](http://127.0.0.1:8000/docs)。终端按 Ctrl+C 结束运行。端口占用时先确认是否已经启动。

- 离线运行可用 `python main.py --offline`。本地 BGE 模型和 Chroma 支持检索原文，无需 DeepSeek Key。模型缺失时仍可运行普通对话与模拟工具，知识库功能需补齐模型。
- 在线功能可选。复制 `.env.example` 为 `.env`，在本机填写自己的 `DEEPSEEK_API_KEY` 后重启。前端需手动开启 DeepSeek。联网时会发送问题、近期消息和命中片段，可能计费。调试接口或命令行演示时，如有密钥则默认尝试在线回答。
- 只使用虚构订单和个人资料。请勿在公开仓库中加入密钥、真实客户数据、运行日志、虚拟环境或数据库。语义模型由脚本下载并核验摘要，见 [BGE 模型来源](BGE-LICENSE.txt)。

## 课程代码导航

| 天数 | 讲义主题 | 主要文件和作业 |
| --- | --- | --- |
| Day01 | FastAPI 入门 | [main.py](day01/main.py) 实现路径、查询、消息、回显、用户注册及查询、统一响应与异常处理。[模型适配器](day01/services/llm/deepseek_adapter.py) 实现抽象模型接口。 |
| Day02 | 多轮对话 | [conversation.py](day02/conversation.py) 提供会话隔离、长度统计、清空和删除。[system_prompts.py](day02/system_prompts.py) 给出角色、退换货规则和两个示例。 |
| Day03 | LangChain | [langchain_service.py](day03/langchain_service.py) 处理提示词、历史消息、订单和商品工具以及流式回复。[streamlit_app.py](day03/streamlit_app.py) 提供对话、重置和知识库浏览。 |
| Day04 | 初期项目整合 | [config.py](day04/config.py) 集中读取配置，[main.py](day04/main.py) 挂载统一服务和校验，根目录启动器同时运行前后端。 |
| Day05 | RAG 检索增强 | [文件加载](day05/knowledge_base.py) 支持 TXT、Markdown、DOCX、文字版 PDF。[向量化](day05/embeddings.py) 采用 BGE-small-zh-v1.5 的 ONNX 量化版。[检索服务](day05/rag_service.py) 结合前文补全追问，按来源过滤，重排候选并引用首条。 |
| Day06 | Chroma 向量数据库 | [vector_store.py](day06/vector_store.py) 提供持久化、相似度检索、元数据返回、增量同步和原表只读查询。练习在单独的 `chroma_db_test` 目录运行。 |

六天内容合并成一个应用。不同天的同名路由使用整合后的版本，直接在根目录启动即可。知识库默认包括 25 条商品信息、20 条售后政策、20 条会员权益和 24 条 FAQ。新增文档放入 [知识库](知识库)，然后重启程序同步。改动位置和内容都未变化的片段会复用原向量。

## 课堂演示与验收

1. 在首页询问“查订单ORD001”“iPhone 15 Pro多少钱？”，分别观察订单工具、商品工具的回复。
2. 先说“我叫小林”，再问“我叫什么？”。重置后再次询问，确认上一段记忆已清空。
3. 开启 RAG，按截图中的三个问题连续追问。点击“向量知识库”可按字段或页码查询源数据。
4. 接口文档中试用 `POST /api/register`、`GET /api/user/{user_id}`、`POST /api/chat` 和 `POST /api/chat/stream`。消息长度限 1 到 500 字，温度范围 0 到 2。追问使用上轮返回的 `session_id`。用 `GET /api/chat/stats` 查统计，`POST /api/chat/reset` 重置会话。

已激活虚拟环境后，可在项目根目录独立执行以下命令。第一个命令仅在配置密钥时实际访问 DeepSeek。之后用离线模式运行练习和自动化测试。

```powershell
python -m day01.main
$env:OFFLINE = "1"
python -m day05.demo_01_embedding
python -m day05.demo_02_search
python -m day05.demo_03_rag_qa
python -m day05.demo_04_rag_chat
python -m day06.test_chroma_basic
python -m day06.test_rag_full
python -m unittest discover -s tests -v
```

基础练习会自动启动两个独立进程，可观察写入 3 条、删除后剩 2 条、重新启动时仍保留 2 条。完整练习用原始资料的临时副本对照全量重建和增量更新，检验从 87 到 89 条、再次同步新增 0 条，并检查两个新问题与原有问题。若自行改动了默认知识库数量，请同步调整演示中的基准断言。

## Day06 三个练习的前后测试截图

| 练习 | 运行结果 | 测试入口 |
| --- | --- | --- |
| [1. Chroma 基础增删查](提交材料/Day06_练习截图/01_Chroma基础增删查.png) | 写入 3 条，查询前两条时退货政策排第一。删除一条后剩 2 条，新进程读取的 ID 和原文均一致。 | [test_chroma_basic.py](app/test_chroma_basic.py) |
| [2. VectorStore 返回 metadata](提交材料/Day06_练习截图/02_VectorStore返回metadata.png) | 同一问题检索两次，比较讲义旧接口与当前接口。两条结果都带有 `source=knowledge_base` 和 `type=faq`，缺少元数据时返回空字典。 | [test_rag_full.py](app/test_rag_full.py) |
| [3. 知识库增量更新](提交材料/Day06_练习截图/03_知识库增量更新.png) | 87 条增加到 89 条。电子保修卡、旧机回收和原来的查询订单问题都在第 1 条命中。再次同步未修改的文档时写入 0 条。 | [test_rag_full.py](app/test_rag_full.py) |

准备好 Python 环境和本地 BGE 模型后，在根目录运行以下命令。前三行可以独立执行，最后一行打开可交互的测试页。

```powershell
python -m app.test_chroma_basic
python -m app.test_rag_full --case metadata
python -m app.test_rag_full --case update
python -m streamlit run app/checks.py --server.port 8526
```

在 [本地练习页](http://127.0.0.1:8526) 选择练习并点“运行测试”。页面显示本次子进程的标准输出，可切换前后对照或单独查看一个阶段。测试会重置 `chroma_db_test` 下的指定练习集合。请勿在这些集合中保存其他数据。

第三项在临时目录 `knowledge_base/faq.txt` 中复现新增前后的文件。它先按讲义清空练习集合、重新读入文件并写入全部文档，再用独立集合测试只写入变动的 2 条。原始 [FAQ](知识库/faq.txt) 保留两条新增问答，正式客服库 `chroma_db` 不参与练习。
