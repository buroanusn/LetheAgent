# LetheAgent

**为AI Agent打造的类脑记忆操作系统**
*——记忆不是存储一切，而是知道该忘记什么。*

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org)
[![License](https://img.shields.io/badge/license-Apache%202.0-green.svg)](https://www.apache.org/licenses/LICENSE-2.0)
[![Status](https://img.shields.io/badge/status-v0.1.0-orange)]()

> 在希腊神话中，勒忒河是冥界的遗忘之河。饮下河水的灵魂会忘记前生的痛苦与牵绊，获得安宁与新生。然而，勒忒河从不夺走智慧——它只冲走噪音，留下真正重要的东西。

LetheAgent 是一套**具备主动识记、智能遗忘、混合检索能力**的 Agent 记忆中枢。它模仿人类记忆的多系统协作机制，将海马体编码、突触稳态、测试效应的核心原理工程化为可插拔的软件模块。

---

## 核心特性

| 特性 | 实现 |
|------|------|
| **幂律衰减** | `strength = importance / (1 + λt)^α` — 比指数衰减更符合 Ebbinghaus 遗忘曲线 |
| **测试效应** | 每次检索成功后记忆强度自动增强，模拟"提取练习增强记忆" |
| **三次采样 MIPS** | LLM 重要性评分取三次采样的中位数，降低评分方差 |
| **混合检索** | 向量语义搜索 + FTS5 关键词搜索，向量为主、关键词补充 |
| **双存储架构** | SQLite（元数据+FTS5）+ ChromaDB（向量），零配置本地运行 |
| **DeepSeek 兼容** | 通过 LiteLLM 适配，支持 OpenAI / DeepSeek / Anthropic 等 100+ 模型 |

---

## 快速开始

### 安装

```bash
git clone https://github.com/your-org/lethe-agent.git
cd lethe-agent
pip install -e .
```

### 配置

```bash
cp .env.example .env
```

编辑 `.env`：

```bash
LETHE_LLM_PROVIDER=deepseek
LETHE_LLM_API_KEY=sk-your-key
LETHE_LLM_BASE_URL=https://api.deepseek.com
```

### 启动 CLI

```bash
python -m lethe_agent
```

```
╭───────────── 🌊 LetheAgent ──────────────╮
│  记忆不是存储一切，而是知道该忘记什么。    │
│                                           │
│  Commands:                                │
│    .memory <query>  检索记忆              │
│    .dream           梦境巩固              │
│    .forget <query>  慈悲遗忘              │
│    .stats           记忆统计              │
│    .quit            退出                  │
╰───────────────────────────────────────────╯

✦: 我是律师张三，专业领域是跨境并购。
LetheAgent: 已记录您的专业背景...

✦: .memory 张三
找到 1 条记忆:
  [记忆卡片 | 强度:0.70 | 内容: 我是律师张三，专业领域是跨境并购。]
```

---

## 架构

```
┌──────────────────────────────────────────────┐
│              Agent 应用层                      │
│         (CLI / WebUI / API Server)            │
└─────────────────────┬────────────────────────┘
                      │
┌─────────────────────▼────────────────────────┐
│              LetheAgent 核心                   │
│                                               │
│  ┌──────────┐  ┌──────────┐  ┌────────────┐ │
│  │  Mneme   │  │Anamnesis │  │   Lethe    │ │
│  │ 编码器   │  │ 检索引擎  │  │ 遗忘管理器 │ │
│  └────┬─────┘  └────┬─────┘  └─────┬──────┘ │
│       │             │               │        │
│  ┌────▼─────────────▼───────────────▼──────┐ │
│  │          Memory Bus (记忆总线)            │ │
│  └────┬──────────────────────────────┬─────┘ │
│       │                              │       │
│  ┌────▼──────────┐  ┌───────────────▼────┐  │
│  │ ChromaDB      │  │ SQLite + FTS5      │  │
│  │ 向量语义检索   │  │ 元数据/关键词/BM25  │  │
│  └───────────────┘  └────────────────────┘  │
└─────────────────────┬───────────────────────┘
                      │
┌─────────────────────▼───────────────────────┐
│           LLM 适配层 (LiteLLM)                │
│     DeepSeek / OpenAI / Anthropic / ...      │
└──────────────────────────────────────────────┘
```

---

## 嵌入模型

默认使用 `BAAI/bge-small-zh-v1.5`（通过 ModelScope 下载，dim=512，支持中文）。

首次运行会自动下载模型到 `models_cache/` 目录。如需使用其他模型：

```python
from lethe_agent.core.facade import LetheAgent

agent = LetheAgent(
    user_id="my_user",
    embedder=YourCustomEmbedder(),  # 需实现 .embed(text) -> list[float]
)
```

---

## 基准测试

```bash
python -m benchmark.run
```

对比 5 种记忆系统，100+ 查询：

| 系统 | Recall@5 | MRR | 漂移准确率 |
|------|----------|-----|-----------|
| NoMemory | 0.000 | 0.000 | 0.000 |
| VectorOnly | 0.869 | 0.781 | 0.550 |
| FTS5Only | 0.219 | 0.300 | 0.200 |
| **LetheAgent** | 0.809 | **0.811** | 0.500 |

**LetheAgent MRR 最高（0.811）** — 混合检索把最相关的记忆排在最前面。

---

## 项目结构

```
lethe_agent/
├── __init__.py          # 包入口
├── models.py            # Pydantic 数据模型
├── cli.py               # CLI 交互界面
├── core/
│   ├── facade.py        # LetheAgent 统一门面
│   ├── mneme.py         # Mneme 编码器
│   ├── anamnesis.py     # Anamnesis 混合检索
│   └── lethe.py         # Lethe 遗忘管理器
├── store/
│   ├── sqlite_store.py  # SQLite + FTS5
│   └── chroma_store.py  # ChromaDB
└── llm/
    └── adapter.py       # LiteLLM 适配器

benchmark/
├── test_cases.py        # 测试用例
├── systems.py           # 对比系统实现
├── metrics.py           # 评估指标
└── run.py               # 基准测试运行器
```

---

## 开发

```bash
pip install -e ".[dev]"
python -m pytest tests/ -v
```

---

## 路线图

- **v0.1.0** ✅ 核心引擎 — 编码、检索、遗忘、CLI、Benchmark
- **v0.2.0** 梦境巩固器 — 离线知识压缩、创意联想
- **v0.3.0** MCP 协议集成 — 连接 Obsidian、飞书等工具
- **v1.0.0** 多人共管 — 加密共享 AI 记忆

---

## 许可证

Apache 2.0

---

*愿你的 Agent，在勒忒河的轻波里，找到自己的智慧。*
