# RAG Demo

一个基于 `FastAPI + LangChain + ChromaDB` 的本地知识库问答项目，支持多格式文档上传、父子分块索引、混合检索、多轮会话记忆与上下文压缩，适合作为 RAG 入门和项目展示示例。

## 项目特性

- 支持 `txt`、`md`、`pdf`、`docx` 文档上传与解析
- 基于父块和子块的两级分块索引
- 支持 `Query Expansion`
- 支持向量检索与 `BM25` 混合召回
- 支持 `MMR` 去重和父块聚合重排
- 支持回答前上下文压缩与证据片段筛选
- 支持会话级短期记忆
- 提供可直接演示的 Web 页面与 REST API

## 检索架构

项目采用多阶段 RAG 检索流程，而不是简单的单路向量检索：

1. 文档上传后进行解析与文本清洗
2. 先切分父块，再切分子块
3. 子块写入 `ChromaDB`，父子块元数据保存到本地注册表
4. 用户提问后先执行 `Query Expansion`
5. 并行进行向量检索和 `BM25` 检索
6. 合并召回结果并计算混合分数
7. 使用 `MMR` 进行去重和多样性筛选
8. 将命中的子块回溯聚合到父块
9. 对父块执行重排
10. 对最终上下文进行压缩后送入 LLM 生成答案

对应能力可以概括为：

`Parent-Child Chunking + Hybrid Retrieval + MMR + Parent Rerank + Context Compression`

## 技术栈

- 后端：`Python`、`FastAPI`、`Uvicorn`
- LLM 应用：`LangChain`、`langchain-openai`
- 向量数据库：`ChromaDB`
- 检索增强：`BM25`、`MMR`
- 文档解析：`PyPDF`、`python-docx`
- 文本切分：`RecursiveCharacterTextSplitter`
- 前端展示：`Jinja2`、原生 `HTML/CSS/JavaScript`
- 配置管理：`python-dotenv`
- 模型接入：`OpenAI-compatible API`，默认兼容 `DashScope`

## 目录结构

```text
.
├─app
│  ├─api                # 路由与接口定义
│  ├─services           # 文档处理、检索、向量库、会话、问答服务
│  ├─static             # 静态资源
│  ├─templates          # 页面模板
│  ├─config.py          # 配置项
│  └─main.py            # 应用入口
├─data
│  ├─uploads            # 上传文件
│  ├─chroma             # Chroma 持久化数据
│  └─knowledge_registry.json
├─requirements.txt
└─README.md
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

参考 `.env.example` 新建 `.env`：

```env
PROVIDER_API_KEY=your_api_key
PROVIDER_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
GENERATOR_MODEL=qwen3-vl-32b-thinking
EMBEDDING_MODEL=text-embedding-v3
```

兼容旧命名：

```env
DASHSCOPE_API_KEY=your_dashscope_key
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
DASHSCOPE_CHAT_MODEL=qwen3-vl-32b-thinking
DASHSCOPE_EMBEDDING_MODEL=text-embedding-v3
```

说明：

- `GENERATOR_MODEL` 用于回答生成
- `EMBEDDING_MODEL` 用于向量化与检索
- 配置名是 provider-neutral 的，也兼容部分旧环境变量名

### 3. 启动服务

```bash
uvicorn app.main:app --reload
```

浏览器访问：

```text
http://127.0.0.1:8000
```

## API 概览

- `GET /api/health`：健康检查
- `GET /api/system/status`：系统状态、模型配置、文档数量
- `GET /api/documents`：已上传文档列表
- `POST /api/documents/upload`：上传文档并构建索引
- `POST /api/sessions`：创建会话
- `GET /api/sessions/{session_id}/history`：获取会话历史
- `POST /api/chat`：发起问答

## 当前实现说明

- 会话记忆为进程内短期记忆，不是持久化会话存储
- 向量库使用本地 `ChromaDB` 持久化目录
- 文档元数据与父子块映射保存在本地 JSON 注册表
- 前端支持请求超时与错误提示，便于本地调试和演示

## 适用场景

- 本地知识库问答 Demo
- RAG 检索链路学习与面试展示
- FastAPI + LangChain 项目练手
- 多阶段检索与上下文压缩实验
