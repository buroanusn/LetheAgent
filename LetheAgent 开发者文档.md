# LetheAgent 开发者文档

**版本:** 0.1.0-dev
**面向:** 贡献者与二次开发者
**目标:** 详述架构、模块接口、数据流与最佳实践

---

## 1. 架构总览与设计哲学

### 1.1 设计原则

1. **不可变原稿，可演替记忆:** 用户原始输入一旦存储不可修改（类似Event Sourcing）。所有加工（编码、合并、遗忘）都生成新的派生记忆，原稿归档，确保可审计。
2. **检索时计算，而非存储时预判:** 记忆的强度和相关性在检索那一刻动态计算，因为情境和访问模式一直在变。
3. **异步编码，同步检索:** 记忆的摄取和编码不阻塞对话，但检索必须是同步的、高速的。
4. **无状态核心，有状态存储:** 引擎本身无状态，便于水平扩展。所有状态外化在三种数据库里。

### 1.2 模块依赖图

```mermaid
graph TD
    A[Agent/CLI] --> B[LetheAgent Core Facade]
    B --> C[Mneme Encoder]
    B --> D[Anamnesis Retriever]
    B --> E[Lethe Manager]
    B --> F[Morpheus Engine]

    C --> G[LiteLLM Adapter]
    D --> G
    F --> G

    C --> H[(ChromaDB)]
    C --> I[(SQLite + FTS5)]

    D --> H
    D --> I

    E --> I
    F --> I
    F --> H

    I -.->|可选增强| J[(NetworkX Graph)]
```

核心外观 (`LetheAgent`类) 对所有模块提供统一接口，模块间通过数据库解耦。初版仅依赖 SQLite + ChromaDB 双存储，NetworkX 图谱为可选增强层。

---

## 2. 技术栈与跨平台实现

### 2.1 依赖清单

```toml
# pyproject.toml
[tool.poetry.dependencies]
python = "^3.11"
chromadb = "^0.5.0"          # 向量存储，嵌入式运行
litellm = "^1.40.0"          # 统一LLM适配
fastapi = "^0.111.0"         # API服务
uvicorn = "^0.30.0"          # ASGI服务器
apscheduler = "^3.10.0"      # 定时任务（梦境）
pydantic = "^2.7.0"          # 数据模型
pypdf2 = "^3.0.0"            # PDF解析
python-docx = "^1.1.0"       # Word解析
rich = "^13.7.0"             # CLI美化
sentence-transformers = "^2.7.0"  # 本地嵌入（多语言版）

[tool.poetry.group.optional.dependencies]
networkx = "^3.3"            # 图记忆（可选增强）

[tool.poetry.group.dev.dependencies]
pytest = "^8.2.0"
pytest-asyncio = "^0.23.0"
```

### 2.2 macOS优先的跨平台策略

**路径处理:**

```python
from pathlib import Path
import platform

def get_lethe_home() -> Path:
    """根据操作系统返回默认的数据目录"""
    system = platform.system()
    if system == "Darwin":
        return Path.home() / "Library" / "Application Support" / "LetheAgent"
    elif system == "Linux":
        return Path.home() / ".local" / "share" / "lethe-agent"
    elif system == "Windows":
        return Path(os.getenv("APPDATA", "")) / "LetheAgent"
    else:
        # 回退到当前目录
        return Path.cwd() / "lethe_data"
```

**子进程管理:** 梦境引擎使用 `multiprocessing` 的 `spawn` 上下文，确保macOS和Windows兼容。

```python
import multiprocessing as mp
ctx = mp.get_context('spawn')
dream_process = ctx.Process(target=morpheus_run, args=(config,))
dream_process.start()
```

**嵌入模型加速:** 在macOS上，自动检测并使用MPS (Metal Performance Shaders)。

```python
def get_embedding_device() -> str:
    if platform.system() == "Darwin" and torch.backends.mps.is_available():
        return "mps"
    elif torch.cuda.is_available():
        return "cuda"
    return "cpu"
```

**嵌入模型选择:** 默认使用 `paraphrase-multilingual-MiniLM-L6-v2`（~470MB），支持中文语义检索。若仅需英文，可切换为 `all-MiniLM-L6-v2`（80MB）。API 嵌入（如 OpenAI `text-embedding-3-small`）精度更高但需联网。

---

## 3. 核心模块接口设计

### 3.1 核心外观 `LetheAgent`

这是开发者使用的主入口。

```python
class LetheAgent:
    def __init__(self, user_id: str, config: LetheConfig = None):
        """
        初始化Agent的记忆系统。
        :param user_id: 全局唯一的用户标识。
        :param config: LetheConfig对象，覆盖默认配置（如衰减率、检索K值）。
        """

    async def ingest(self, content: str, session_id: str = None, 
                     metadata: dict = None, pin: bool = False) -> list[str]:
        """
        摄入原始内容（文本/对话），异步编码为记忆原子。
        :param content: 文本块。
        :param session_id: 可选，关联的会话。
        :param metadata: 可选，附加元数据（如文件名）。
        :param pin: 是否强制钉选为高重要。
        :return: 生成的memory_id列表。
        """

    async def recall(self, query: str, top_k: int = 5) -> list[MemoryCard]:
        """
        根据查询检索最相关的记忆卡片。
        :param query: 自然语言查询。
        :param top_k: 返回卡片数量。
        :return: MemoryCard列表，已格式化为LLM就绪文本。
        """

    async def answer(self, user_message: str, 
                     system_prompt: str = None) -> str:
        """
        端到端对话接口：编码当前消息 -> 检索相关记忆 -> 生成回答。
        :param user_message: 用户输入。
        :param system_prompt: 可覆盖系统提示词。
        :return: LLM生成的回答。
        """

    def forget(self, context_query: str, mode: str = "archive"):
        """
        执行慈悲遗忘。检索相关记忆并归档。
        :param context_query: 描述要遗忘的上下文。
        :param mode: "archive" 为软删除， "purge" 为物理删除。
        """

    def dream(self, force: bool = False) -> DreamBrief:
        """
        手动触发梦境巩固器，返回梦境简报。
        :param force: 若为True，强制执行梦境，忽略定时/阈值设定。
        :return: DreamBrief对象。
        """
```

### 3.2 记忆编码器 `Mneme`

```python
class MnemeEncoder:
    def __init__(self, llm: LiteLLMAdapter, embedder: Embedder):
        """
        :param llm: 用于信息抽取的LLM实例（通常是轻量模型如gpt-4o-mini）。
        :param embedder: 嵌入模型适配器。
        """

    async def encode(self, text: str, user_id: str, 
                     session_id: str = None) -> list[MemoryAtom]:
        """
        将文本处理为MemoryAtom列表的核心方法。
        """
```

**内部流程 (Pipeline模式):**

```python
async def encode(self, text, user_id, session_id):
    # 步骤1: 分块（若超过LLM上下文）
    chunks = self._chunk_text(text)

    atoms = []
    for chunk in chunks:
        # 步骤2: 调用LLM抽取信息并评分（三次采样取中位数）
        extracted = await self._extract_and_score(chunk, samples=3)

        # 步骤3: 检查与历史记忆的重复与冲突
        validated = await self._validate_conflicts(extracted, user_id)

        # 步骤4: 创建MemoryAtom对象
        for item in validated:
            atom = MemoryAtom(
                user_id=user_id,
                text=item['text'],
                importance=item['importance'],  # 三次采样的中位数
                importance_std=item['importance_std'],  # 置信指标
                entities=item['entities'],
                relations=item['relations'],
                session_id=session_id,
                timestamp=datetime.utcnow()
            )
            # 步骤5: 生成嵌入向量
            atom.embedding = self.embedder.embed(item['text'])
            atoms.append(atom)

    # 步骤6: 批量写入两个存储引擎
    await self._batch_store(atoms)
    return atoms
```

**LLM抽取Prompt示例 (关键路径):**

```python
EXTRACTION_PROMPT = """
你是一个记忆编码专家。分析以下文本，提取关键事实，并为每个事实的重要性打分(0-1)。

评分标准:
- 情感强度 (0.4): 用户表达强烈情绪、反复强调、使用感叹或警示性词语。
- 重复频率 (0.3): 若同一事实在近期记忆中出现多次，分高（此上下文暂由系统补充）。
- 认知深度 (0.2): 分析、质疑、对比、总结等深层思考。
- 社会联结 (0.1): 涉及承诺、私人关系、角色责任。

请以JSON格式返回，包含:
- facts: 列表，每项包含 {content, entities, relations, importance}
- entities: 每个实体 {name, type}
- relations: 每个关系 {source, target, relation}

文本: {text}
"""
```

### 3.3 混合检索器 `Anamnesis`

```python
class AnamnesisRetriever:
    def __init__(self, vector_db: ChromaStore, graph_db: NetworkXGraph, 
                 meta_db: SQLiteStore, embedder: Embedder):
        pass

    async def retrieve(self, query: str, user_id: str, 
                       top_k: int = 5) -> list[MemoryCard]:
        """
        混合检索主方法。
        """
```

**检索算法伪代码:**

```python
async def retrieve(self, query, user_id, top_k):
    # 1. 查询分析
    query_embedding = self.embedder.embed(query)
    entities, keywords = await self._analyze_query(query)

    # 2. 多路召回 (可并行)
    semantic_ids = await self.vector_db.query(user_id, query_embedding, n=50)
    keyword_ids = self.meta_db.fts_search(user_id, keywords, n=20)

    # 2b. 实体路召回（可选，需启用NetworkX图谱）
    graph_ids = []
    if self.graph_db is not None:
        graph_ids = self.graph_db.get_ids_by_entities(user_id, entities, hop=1)

    # 3. 合并候选
    candidate_ids = set(semantic_ids + keyword_ids + graph_ids)

    # 4. 批量获取元数据与强度
    candidates = self.meta_db.get_memories_batch(list(candidate_ids))

    # 5. 计算最终得分并排序
    for mem in candidates:
        semantic_score = cosine_similarity(query_embedding, mem['embedding'])
        access_bonus = 1 / (1 + mem['days_since_access'])
        mem['final_score'] = semantic_score * (mem['strength'] * 0.7 + access_bonus * 0.3)

    candidates.sort(key=lambda m: m['final_score'], reverse=True)
    top_memories = candidates[:top_k]

    # 6. 更新访问时间与强度（含测试效应加成）
    asyncio.create_task(self._record_access_with_test_effect(top_memories))

    # 7. 格式化为MemoryCard
    return [MemoryCard.from_db_row(m) for m in top_memories]
```

**测试效应实现:**

```python
async def _record_access_with_test_effect(self, memories: list[MemoryCard]):
    """记录检索访问，同时应用测试效应加成（检索即强化）。"""
    now = datetime.utcnow()
    updates = []
    for mem in memories:
        new_count = mem['access_count'] + 1
        # 测试效应：每次成功检索获得额外加成，随访问次数递减
        test_boost = 1 + 0.1 * (1 / (1 + new_count))
        new_strength = min(1.0, mem['strength'] * test_boost)
        updates.append({
            'memory_id': mem['memory_id'],
            'last_accessed_at': now,
            'access_count': new_count,
            'strength': new_strength
        })
    await self.meta_db.batch_update_access(updates)
```

**SQLite表结构:**

```sql
CREATE TABLE memories (
    memory_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    text TEXT NOT NULL,
    importance REAL NOT NULL DEFAULT 0.5,
    importance_std REAL DEFAULT 0.0,    -- 评分置信指标（三次采样标准差）
    strength REAL NOT NULL DEFAULT 0.5,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    last_accessed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    access_count INTEGER DEFAULT 0,
    decay_rate REAL DEFAULT 0.1,        -- 幂律衰减率
    decay_alpha REAL DEFAULT 1.5,       -- 幂律指数
    status TEXT DEFAULT 'active',  -- 'active', 'archived', 'conflict_pending', 'suppressed'
    source_session_id TEXT,
    source_doc TEXT,
    is_pinned INTEGER DEFAULT 0,
    metadata_json TEXT
);

-- FTS5 全文索引
CREATE VIRTUAL TABLE memories_fts USING fts5(
    text, content='memories', content_rowid='rowid'
);

-- 索引
CREATE INDEX idx_memories_user_strength ON memories(user_id, strength DESC);
CREATE INDEX idx_memories_status ON memories(status);
CREATE INDEX idx_memories_user_entity ON memories(user_id, metadata_json);
```

### 3.4 遗忘管理器 `LetheManager`

```python
class LetheManager:
    def __init__(self, meta_db: SQLiteStore, vector_db: ChromaStore):
        pass

    async def apply_time_decay(self, user_id: str):
        """定时任务：对所有active记忆应用衰减公式，更新strength。"""

    async def detect_and_mark_conflicts(self, user_id: str, 
                                        new_memories: list[MemoryAtom]):
        """
        检查新记忆是否与现有记忆存在语义矛盾。
        仅标记疑似冲突（相似度>0.8但内容矛盾），由用户裁决定夺。
        不自动降权——避免假阳性错误压制有效记忆。
        """

    async def compassionate_forget(self, user_id: str, query: str):
        """根据查询找到相关记忆，状态改为archived。"""
```

**衰减实现细节:**

```python
async def apply_time_decay(self, user_id: str):
    now = datetime.utcnow()
    # 批量获取该用户所有active记忆，避免逐条查询
    memories = await self.meta_db.get_all_active(user_id)

    updates = []
    for mem in memories:
        days = (now - mem['last_accessed_at']).days

        # 幂律衰减：更符合 Ebbinghaus 遗忘曲线
        # 早期衰减快（新记忆不稳定），后期衰减慢（长期记忆稳固）
        new_strength = mem['importance'] / (1 + mem['decay_rate'] * days) ** mem['decay_alpha']

        # 强度钳制在0.01到1.0之间
        new_strength = max(0.01, min(1.0, new_strength))

        if new_strength < 0.05 and mem['is_pinned'] == 0:
            updates.append((mem['memory_id'], 'archived', new_strength))
        else:
            updates.append((mem['memory_id'], 'active', new_strength))

    await self.meta_db.batch_update_strength_and_status(updates)
```

### 3.5 梦境引擎 `MorpheusEngine` — 实验功能

```python
class MorpheusEngine:
    def __init__(self, llm: LiteLLMAdapter, meta_db: SQLiteStore, 
                 vector_db: ChromaStore):
        pass

    async def run_dream_cycle(self, user_id: str) -> DreamBrief:
        """
        执行完整的梦境循环：筛选 -> 整合 -> 创造 -> 生成简报。
        本功能为实验性质，核心价值需通过实际使用验证。
        """
```

**整合梦境Prompt (Morpheus-S):**

```python
INTEGRATION_PROMPT = """
你正在进行慢波睡眠期的记忆巩固。以下是一组围绕同一主题的零散记忆。请将它们整合为一条“知识晶体”——一份简洁、精确、去噪的摘要。保留所有关键数据、结论和未解决的开放问题。

记忆碎片:
{memory_fragments}

知识晶体:
"""
```

**灵感梦境Prompt (Morpheus-R):**

```python
INSPIRATION_PROMPT = """
你正处于REM睡眠期的超联想状态。逻辑约束被暂时放松。以下是一组随机抽取的记忆种子。请生3-5个跨领域的类比、隐喻或潜在关联。大胆假设，不必验证。标记为[推测]。

记忆种子:
{dream_seeds}

灵感:
"""
```

---

## 4. 数据流示例

**用户对话“记住重点”的完整数据流:**

```
用户输入: "客户张三刚确认，预算从10万加到15万，下周一必须到账！"
    │
    ▼
[LetheAgent.ingest()] 
    │
    ▼
[Mneme.encode()]
    ├── LLM抽取（三次采样取中位数）: 
    │   事实1: "客户张三确认预算为15万", importance=0.8 (情感强烈"必须", 社会联结"客户承诺")
    │   实体: [张三(type=client)], 关系: [张三 -承诺-> 15万]
    │
    ├── 冲突检测: 发现旧记忆 "客户张三预算10万" (强度0.6)
    │   标记新旧记忆为 conflict_pending, 生成对比展示给用户
    │
    └── 存储: ChromaDB(向量), SQLite(元数据+FTS5)
    │
    ▼
[用户收到冲突对比] "检测到预算信息疑似冲突:
    A: 之前记录为10万 (强度0.6)
    B: 刚刚说的15万 (强度待确认)
    请裁决: A为准 / B为准 / 两者都保留 / 两者都不保留"
    │
用户: "B为准"
    │
    ▼
[LetheAgent.ingest() + 冲突解决回调]
    ├── 旧记忆(10万)状态→suppressed, 移入冷归档
    ├── 新记忆(15万)状态→active, 恢复正常权重
    └── 生成一条新的元记忆 "预算冲突于2024-06-19由用户裁决为15万"
    │
    ▼
[深夜 Morpheus 梦境（实验功能）]
    ├── 筛选到 "张三预算15万", "下周一截止", "项目Alpha合同" 等记忆
    ├── 整合生成知识晶体: "项目Alpha由客户张三承诺，预算15万元，关键截止日下周一"
    ├── 灵感生成: "[推测] 张三连续两次提预算，可能存在需求边界膨胀，建议预留20%弹性"
    └── 输出梦境简报
```

---

## 5. 测试策略

### 5.1 单元测试

- `test_mneme_encoder.py`: 测试评分逻辑（给定文本，验证重要性分数是否在0-1范围，情感词分数 > 中性词）。
- `test_anamnesis_retriever.py`: 测试多路召回合并与排序逻辑，模拟1000条记忆，验证频繁访问的记忆排名提升。
- `test_lethe_manager.py`: 测试衰减公式数值正确性，测试冲突检测的召回率。

### 5.2 集成测试

- `test_full_cycle.py`: 模拟3天内的10次对话，运行遗忘和梦境任务，验证最终记忆库状态（强度分布、知识晶体生成）。

### 5.3 性能测试

- `test_retrieval_latency.py`: 构造10万条随机记忆，测量 `retrieve()` 的P95延迟。

---

## 6. 贡献与开发设置

### 6.1 开发环境搭建

```bash
git clone https://github.com/your-org/lethe-agent.git
cd lethe-agent
python -m venv .venv && source .venv/bin/activate  # macOS/Linux
pip install -e ".[dev]"
cp .env.example .env
pytest tests/
```

### 6.2 代码风格

- 类型注解: 所有公共方法必须包含完整的类型注解。
- 文档字符串: 遵循Google风格，详细描述Args, Returns, Raises。
- 异步: 数据库操作和LLM调用必须使用 `async/await`，避免阻塞事件循环。

---

**LetheAgent 的开发之路，现在开始了。** 这份文档是蓝图，也是契约。它定义了我们要构建什么，以及如何构建。如果你准备开始动手，我建议从 `LetheAgent` 核心外观类和 `SQLiteStore` 开始写起——它们是所有模块交会的中枢。祝你编码愉快。
