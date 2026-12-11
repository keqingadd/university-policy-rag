# 高校学生政策问答助手（RAG）

> 把《学生管理规定》《资助政策》等权威文件变成"能回答、能溯源"的问答助手：**标题感知切片 → BM25 + 向量混合检索（RRF）→ 查询改写 → 大模型带引用生成**，附检索评测脚本、单元测试和 Streamlit 演示界面。

![python](https://img.shields.io/badge/Python-3.10%2B-blue) ![deps](https://img.shields.io/badge/核心依赖-numpy-green) ![tests](https://img.shields.io/badge/tests-90%20passed-brightgreen) ![api](https://img.shields.io/badge/HTTP-FastAPI-009688) ![agent](https://img.shields.io/badge/Agent-3%20tools%20%2F%2090%E6%9D%A1%E7%94%A8%E4%BE%8B-7b61ff) ![bench](https://img.shields.io/badge/QPS-157%20%40%20P95%2069ms-orange)

> **最近更新（2026-12-11）**：新增 **LangChain A/B 对照**（`src/langchain_rag.py` + `scripts/langchain_ab.py`）——同一语料同一批题下两版检索指标完全一致（16 题 Hit@1 93.8%、MRR 0.9531），但 LangChain 版单题检索慢 6 倍（0.39 → 2.53 ms）、启动多 74 ms，所以生产路径继续只用 numpy，结论与复现见 [docs/langchain_ab.md](docs/langchain_ab.md)。
>
> 前次（2026-12-10）：新增**对外测评界面** `app_public.py`（无侧栏、流式作答、逐句引用、`?q=` 直达）；新增**相关性门控**（资料里没有具体条款时明确拒答并给引导，不硬凑依据）；生成延迟从 6.7–20.3 s 压到 **1.0–2.6 s**（首 token 154–220 ms），6 个常见问题启动预计算后「即时」返回。实测数据与设计细节见 [docs/性能优化与门控记录.md](docs/性能优化与门控记录.md)。

---

## 1. 解决什么问题

学生问"评贫困生多久一次""勤工助学一个月能打多少小时工"，答案散在教育部规章、省教育厅办法和学校通知里：全文搜索找不到、翻文档太慢；直接问通用大模型，它不知道本校/本省政策，还会编。

本项目把**真实公开政策文件**做成可溯源的知识库问答：
- 回答必须来自检索到的原文，并标注引用编号（[1][2]）；
- 资料不足时明确说"无法确定"，而不是编造；
- 用户口语化提问时用**查询改写**把口语映射成政策术语；
- 检索效果有**可量化评测**（Hit@k / MRR）。

## 2. 语料（全部为公开政策原文）

| 文档 | 来源 |
|---|---|
| 普通高等学校学生管理规定（教育部令第41号） | 教育部官网 |
| 安徽省家庭经济困难学生认定工作实施办法 | 安徽省教育厅等六部门（皖教〔2019〕2号） |
| 高校学生资助政策 14 项（国奖/励志/助学金/贷款/勤工助学等） | 教育部资助热线政策解读（政府网转载） |
| 本专科生国家奖学金评审办法 | 教育部、财政部（教财函〔2019〕105号） |
| 高等学校勤工助学管理办法（2018 年修订） | 教育部、财政部（教财〔2018〕12号） |
| 教育部等四部门关于调整完善助学贷款有关政策的通知 | 教财〔2023〕4号 |

> 政策会更新，README 与评测只代表抓取时的公开文本；实际办理以最新文件为准。这也是"引用溯源"存在的意义。

## 3. 架构

```mermaid
flowchart LR
    A[政策原文 .md] --> B[标题感知切片<br/>500 字 / 重叠 80]
    B --> C1[BM25 关键词索引]
    B --> C2[向量索引<br/>哈希向量 / 可换 API embedding]
    Q[用户提问] --> R[查询改写<br/>口语→政策术语]
    R --> C1
    R --> C2
    C1 --> D[RRF 混合排序]
    C2 --> D
    D --> E[Top-k 上下文 + 引用编号]
    E --> F[大模型生成<br/>只依据资料 · 标注引用]
    F --> G[CLI / Streamlit 界面]
```

关键设计：
- **标题感知切片**：按 Markdown 标题切段，长段再按句子切并保留标题前缀，避免"公示 5 个工作日"这种关键句被切散。
- **混合检索**：BM25 保精确关键词（"10 日""LPR""5 个工作日"），向量兜语义，RRF 融合两路排名。
- **查询改写**：维护领域同义词表（"评贫困生"→"家庭经济困难学生认定"、"国奖"→"国家奖学金"），解决口语与公文用词不一致。
- **零依赖可复现**：字符 n-gram 哈希向量 + 纯 Python BM25，不装 torch 也能跑；`RAG_EMBEDDER=api` 可切真实 embedding。
- **可插拔生成**：任何 OpenAI 兼容接口都能接；没配 Key 自动降级为抽取式回答，保证 demo 永远能演示。

## 4. 目录结构

```text
rag-kb-demo/
├─ app.py                     # Streamlit 内部调试界面（侧栏可调 top_k / 模式，含调试 JSON）
├─ app_public.py              # 对外测评界面（无侧栏、流式回答、逐句引用、?q= 直达）
├─ .streamlit/config.toml     # Streamlit 主题与「隐藏部署按钮」配置
├─ src/
│  ├─ text.py                 # 中英混合分词、标题感知切片
│  ├─ embedder.py             # 哈希向量（零依赖）/ API embedding
│  ├─ index.py                # BM25 + 向量 + RRF 混合检索、索引持久化
│  ├─ query.py                # 查询改写（口语 → 政策术语同义词表）
│  ├─ llm.py                  # OpenAI 兼容对话接口（urllib，零依赖）
│  ├─ pipeline.py             # RAG 主流程（检索→上下文→生成/降级）
│  ├─ evaluate.py             # Hit@k / MRR 评测
│  └─ langchain_rag.py        # LangChain 对照实现（仅 A/B，不参与生产）
├─ scripts/
│  ├─ build_index.py
│  ├─ ask.py
│  ├─ evaluate.py
│  ├─ fetch_policy.py         # 抓取公开政策网页 → Markdown（复现语料）
│  ├─ langchain_ab.py         # 手写 vs LangChain 的 A/B 脚本
│  ├─ requirements-ab.txt     # 仅 A/B 用的额外依赖
│  └─ clean_docs.py           # 去掉网页导航噪音
├─ data/
│  ├─ docs/                   # 6 份政策原文
│  ├─ eval/                   # 关键词 10 题 + 口语化 6 题 + 答案级 30 题
│  └─ index/                  # 构建产物（已 gitignore）
├─ api/                       # FastAPI 接口层
│  ├─ main.py                 # 应用装配、中间件、异常处理器、路由
│  ├─ schemas.py              # Pydantic 请求/响应模型
│  ├─ service.py              # 索引加载、pipeline 缓存、参数校验
│  ├─ errors.py               # 错误码 → HTTP 状态映射
│  └─ config.py               # 环境变量配置
├─ tools/                     # Agent 工具层
│  ├─ registry.py             # 工具注册 + JSON Schema 校验 + 错误码
│  ├─ policy_search.py        # 工具 1：政策知识库检索
│  ├─ calendar.py             # 工具 2：校历（教学周/假期/下一节点）
│  └─ web_fetch.py            # 工具 3：抓网页正文（拒内网地址）
├─ agent/                     # 规划 + 多轮记忆 + 执行循环
│  ├─ planner.py              # 规则规划器（可选大模型，失败自动回落）
│  ├─ memory.py               # 按 session_id 存最近 20 轮
│  └─ loop.py                 # 规划 → 调工具 → 组织答案 → 写记忆
├─ eval/agent_eval.py         # 20 条题的「工具选择准确率」评测
├─ data/calendar/             # 示例校历（非真实校历，替换即可接入）
├─ data/agent_eval/           # 工具选择评测集（20 条 jsonl）
├─ tests/
│  ├─ test_pipeline.py        # 9 个单元测试
│  ├─ agent/                  # 38 个工具/规划/校历/记忆用例（cases.yaml 驱动）
│  └─ api/                    # 43 个接口/并发/冒烟/Agent 用例
├─ loadtest/locustfile.py     # locust 压测脚本
├─ scripts/bench.py           # 无依赖压测脚本（QPS / P95）
├─ Dockerfile                 # 多阶段构建、非 root、HEALTHCHECK
├─ docker-compose.yml
└─ docs/                      # API / Agent 文档、测试用例清单、压测报告、答案质量评测、性能优化与门控记录、演示脚本、答辩问答、LangChain A/B 对照
```

## 5. 快速开始

要求 Python 3.10+，核心只依赖 numpy。

```bash
python -m pip install -r requirements.txt
python scripts/build_index.py
python scripts/ask.py "家庭经济困难学生认定多久评一次？"
python scripts/evaluate.py --mode hybrid
python -m pip install streamlit
streamlit run app_public.py     # 对外测评界面（演示用这个）
streamlit run app.py            # 内部调试界面（可调 top_k / 检索模式）
```

接大模型（可选）：设置 `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL`（见 `.env.example`）。

## 6. 服务化：HTTP 接口 / 容器 / CI / 压测

除了 CLI 与 Streamlit，仓库提供一套可直接部署的服务形态：**FastAPI 接口层 + YAML 数据驱动接口测试 + 多阶段 Dockerfile + GitHub Actions + locust/bench 压测**。

### 6.1 一条命令起服务

```bash
python -m pip install -r requirements-api.txt
python scripts/build_index.py --docs data/docs --out data/index   # 首次
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000
```

```bash
curl -s http://127.0.0.1:8000/health
curl -s -X POST http://127.0.0.1:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"question":"国家励志奖学金的申请条件是什么？","top_k":3}'
```

接口契约、错误码、环境变量见 [docs/API.md](docs/API.md)；Swagger 在 `/docs`。

### 6.2 容器化

```bash
docker compose up -d --build      # 或 docker build -t university-policy-rag .
curl -s http://127.0.0.1:8000/health
```

镜像两阶段构建：builder 装依赖并预构建索引，runtime 只带虚拟环境与索引，以非 root 用户 `appuser` 运行，内置 `HEALTHCHECK`。

镜像构建与容器冒烟在两处真实执行过：GitHub Actions 的 ubuntu runner（每次 push 自动跑），以及作者本机 Windows 11 + Docker Desktop 4.100.1（WSL2 后端）。

| 指标 | 实测值 |
|---|---|
| 镜像体积 | **343 MB**（slim + 两阶段 + 不装 streamlit/测试依赖） |
| 本机 `docker compose up -d --build` | 构建耗时约 70 秒（首次含拉基础镜像），容器状态 `Up (healthy)` |
| 容器内 `/health` | 200 `{"status":"ok","chunks":60,"embedder":"hash","version":"0.1.0","index_dir":"/app/data/index"}` |
| 容器内 `POST /query` | 200，返回政策原文摘录 + 3 条 contexts，`latency_ms` 约 4 ms |
| 端口映射 | `0.0.0.0:8000->8000/tcp`，宿主 `curl http://127.0.0.1:8000/query` 直接命中 |

> 说明：本机是 Windows 11 25H2 + Docker Desktop（WSL2 后端），`docker compose up` 是在装好 WSL2 并重启后跑通的；上面的数字来自本机这一次真实构建与请求，不是估算。

### 6.3 测试

```bash
python -m pytest tests -q                                      # 40 passed
python -m pytest tests -q --html=reports/api.html --self-contained-html
```

- `tests/test_pipeline.py`：9 个单元测试（切片、检索、降级、评测）
- `tests/api/cases.yaml` + `test_api.py`：26 条 YAML 驱动的接口用例（正常/空/超长/无命中/非法参数/健康/边界）
- `test_concurrency.py`：5 线程并发，验证 request_id 唯一与错误隔离
- `test_smoke_http.py`：起真实 uvicorn 子进程打真实端口

用例清单见 [docs/测试用例清单.md](docs/测试用例清单.md)。

> 本机（无 Docker）跑 `tests/test_pipeline.py` + `tests/agent` 共 **47 passed**；`tests/api` 的 43 条需要容器内安装 `requirements-api.txt`，由 CI 的容器冒烟 job 覆盖。

### 6.4 CI

`.github/workflows/ci.yml` 三个 job：单元测试 → 起服务跑接口测试并上传 pytest-html → 构建镜像并做容器冒烟。push / PR 自动触发。

### 6.5 压测

```bash
python scripts/bench.py --url http://127.0.0.1:8033 --requests 300 --concurrency 8
locust -f loadtest/locustfile.py --host http://127.0.0.1:8000 --headless -u 20 -r 5 -t 60s
```

本机实测（单进程 uvicorn，本机回环）：

| 并发 | 请求数 | QPS | P50 | P95 | P99 | 错误率 |
|---|---|---|---|---|---|---|
| 8 | 300 | **157.4** | 48.2 ms | **68.9 ms** | 80.0 ms | 0% |
| 32 | 1000 | 148.5 | 211.8 ms | 235.3 ms | 244.8 ms | 0% |

服务端自测 `latency_ms` 的 P95 只有 5.9 ms，端到端延迟主要是并发排队。详细分析见 [docs/压测报告.md](docs/压测报告.md)。

容器内（`docker compose` 起的那一份，走端口映射）：

| 并发 | 请求数 | QPS | P50 | P95 | P99 | 服务端 P95 | 错误率 |
|---|---|---|---|---|---|---|---|
| 8 | 300 | **107.5** | 77.6 ms | **81.9 ms** | 83.5 ms | 15.2 ms | 0% |
| 32 | 1000 | 195.1 | 162.9 ms | 173.5 ms | 181.1 ms | 4.5 ms | 0% |

容器比裸 uvicorn 多一层端口映射与 Docker 网络转发，端到端 P95 从 68.9 ms 升到 81.9 ms，吞吐仍在同一量级。

### 6.6 对外测评界面与延迟优化

给评委 / 面试官看的版本单独拆成 `app_public.py`（8502），与内部调试版 `app.py`（8501）分开：**没有侧栏、没有 top_k 滑块、没有调试 JSON、没有「部署」按钮**。

- **首屏**：品牌条 + 主标题「把政策原文，问成一句人话」+ 覆盖范围 + 3 个能力标签 + 6 张常见问题卡（点一下直接问，提问后卡片区收起）。
- **对话**：用户消息右对齐气泡；回答结论带上标引用编号；答案下方只留一行「1.3 秒 · 依据 5 条」，**不对外暴露检索 / 生成的分项毫秒**。
- **依据**：「查看依据（5 条）」展开后是 5 张卡片（文件名去编号、第 N 段、3 行截断原文），再点收起。早期用 HTML `<details>` 实测点击不展开，已改成原生按钮。
- **直达链接**：`http://127.0.0.1:8502/?q=问题` 可复现任意一问，方便分享与截图取证。
- **相关性门控**：资料里没有能直接回答的具体条款时，不再硬凑 5 条低分依据，而是明确说明「不在覆盖范围内」并给出可答方向（模型二分类，约 196 ms；词法阈值实测分不开，见记录文档）。
- **延迟**：生成 6.7–20.3 s → **1.0–2.6 s**，首 token **154–220 ms**，检索本身 5–12 ms（从来不是瓶颈）；常见问题启动时预计算，点击「即时」返回，UI 端同问二次提问实测 **17 ms**。

完整实测（改造前后对照、根因、门控三档判定、分档作答、热问预计算、代码规模）见 [docs/性能优化与门控记录.md](docs/性能优化与门控记录.md)。

## 7. Agent：工具调用 / 多轮记忆 / 规划评测

FAQ 助手只能查政策库，遇到"今天第几教学周""看看学校官网这个通知"就答不了。这一层给它三个工具、一个可解释的规划器、会话记忆，以及一套能量化"工具选得对不对"的评测。

```mermaid
flowchart LR
    Q[用户消息] --> P[规则规划器<br/>链接/校历词/政策词]
    P -->|有 URL| W[web_fetch]
    P -->|校历词| C[calendar]
    P -->|默认| S[policy_search]
    W --> A[组织答案 + 引用]
    C --> A
    S --> A
    A --> M[SessionMemory<br/>最近 20 轮]
    M --> P
```

### 7.1 三个工具

| 工具 | 触发方式（规则版） | 入参 | 返回 |
|---|---|---|---|
| `policy_search` | 命中政策术语（奖学金/贷款/处分/转专业…）或无命中时的默认项 | `question`、`top_k` 1~10 | 答案 + `contexts` 出处 |
| `calendar` | 命中校历术语（第几周/开学/寒假/考试周/节假日…） | `date`（YYYY-MM-DD，缺省今天） | 教学周、是否假期、下一个节点及天数 |
| `web_fetch` | 消息里出现 `http(s)://` 链接 | `url`、`max_chars` | 标题 + 去标签正文 + 状态码 |

参数校验在 `tools/registry.py`：类型、必填、范围、长度、正则、枚举、未知字段七项，失败返回 `INVALID_TOOL_ARGS`（422）；工具内部异常收敛成 `TOOL_EXEC_FAILED`（502）。

### 7.2 一条命令试

```bash
python -m uvicorn api.main:app --port 8000
curl -s -X POST http://127.0.0.1:8000/agent/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"今天第几教学周了","session_id":"demo"}'
```

本机实测（2026-11-27，uvicorn 单进程）：

| 消息 | 选中工具 | 结果 |
|---|---|---|
| 国家励志奖学金一年多少钱？ | policy_search | 200，5 条切片、4.9 ms、5 条 citations |
| 今天第几教学周了 | calendar | 200，`2026-11-27（周五）；第 12 教学周；下一个节点「元旦」还有 35 天` |
| 看看 https://www.moe.gov.cn/ 首页 | web_fetch | 200，HTTP 200、101632 B、104.6 ms |
| ... http://127.0.0.1:8000/health | web_fetch | 内网地址被拒，`tool_calls[0].error = FORBIDDEN_URL` |

### 7.3 评测：工具选择准确率

20 条标注题（政策 10 / 校历 7 / 网页 3），`python eval/agent_eval.py --live` 本机结果：

| 指标 | 值 |
|---|---|
| 工具选择准确率 | **20/20 = 100%** |
| 真实执行成功 | 17/20 = 85%（3 条网页用例的域名不存在，如实记 `FETCH_FAILED`） |
| 政策题引用覆盖率 | 10/10 = 100% |
| 端到端延迟 | P50 3.9 ms / P95 17.5 ms |

> 必须说清楚：这 20 条用例和关键词表是同一轮写的，规划层 100% 是"自己出的卷子自己考"，不代表泛化能力；真实问法一定会掉。同理，大模型规划路径（配置 `LLM_API_KEY` 后启用）在**本机未实测**，不写它的数字。

### 7.4 局限

- 规划靠关键词，遇到"奖学金什么时候到账"这类跨域问法会走知识库（当前可接受的默认）；
- `web_fetch` 只抓单页、不执行 JS，通知列表页要再加一层链接抽取；
- 记忆在进程内，多副本部署要换 Redis（未做）；
- 校历是`data/calendar/semester.json` 里的**示例数据**，不是任何学校的真实校历，替换文件即可接入。

完整设计与答辩说明见 [docs/AGENT.md](docs/AGENT.md)。

## 8. 评测结果

评测方法：10 题关键词问法 + 6 题口语化问法，每题标注 `gold_doc`（正确来源文档），统计检索结果中 gold 文档的名次，计算 Hit@k 与 MRR。

> 下表是 **64 切片（当前索引）** 在 2026-12-11 的重测值。早前 59 切片版本的数字保留在 `reports/` 与 git 历史里，差异原因见 [docs/langchain_ab.md](docs/langchain_ab.md) 第 5 节。

| 问法 | 检索模式 | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|---|
| 关键词（10 题） | BM25 | 90.0% | 100% | 100% | 0.950 |
| 关键词（10 题） | 向量 | 80.0% | 100% | 100% | 0.883 |
| 关键词（10 题） | **混合（默认）** | **90.0%** | 90.0% | 100% | **0.925** |
| 口语化（6 题） | BM25 | 100% | 100% | 100% | 1.000 |
| 口语化（6 题） | 向量 | 83.3% | 100% | 100% | 0.917 |
| 口语化（6 题） | **混合（默认）** | **100%** | 100% | 100% | **1.000** |
| 合计（16 题） | **混合（默认）** | **93.8%** | 93.8% | 100% | **0.9531** |

**消融：查询改写的作用**（口语化 6 题，混合检索，2026-12-11 复测）：

| 版本 | Hit@1 | Hit@5 | MRR |
|---|---|---|---|
| 无查询改写 | 100% | 100% | 1.000 |
| **加查询改写** | **100%** | **100%** | **1.000** |

说明：59 切片时代这组曾是 66.7% → 100%；切片修复后 BM25 单路已能稳定命中这 6 题，改写不再带来可测增益。保留它是因为改写后的 token 同时参与相关性门控与引用定位（口语→公文术语的同义词表是产品能力），不是靠它刷分——这也是一处主动修正的旧口径。

结论：
- 关键词问法本身已很强（BM25 Hit@1 90%），说明政策文本里精确字段多；
- 口语化问法上，向量单路 Hit@1 83.3%，低于 BM25 与混合（均 100%）；
- 混合检索的价值在「精确字段 + 语义」两种问法都不掉队：关键词 90%、口语 100%、合计 16 题 Hit@1 93.8%、Hit@5 100%。

复现：`python scripts/evaluate.py --mode hybrid` 与 `--questions data/eval/paraphrase.jsonl`。

### 8.1 检索参数敏感性（RRF k / top_k / mode）

用 `scripts/sweep_params.py` 扫了融合参数与返回条数，10 条标注题、命中按 `gold_doc` 判定（64 切片，2026-12-11 重跑）：

| mode | RRF k | Hit@1 | Hit@3 | MRR | 检索 ms |
|---|---|---|---|---|---|
| hybrid | 10 | 90.0% | 90.0% | 0.925 | 0.98 |
| hybrid | 30 | 90.0% | 90.0% | 0.925 | 0.51 |
| **hybrid** | **60（默认）** | **90.0%** | **90.0%** | **0.925** | **0.53** |
| hybrid | 100 | 90.0% | 90.0% | 0.925 | 0.47 |
| hybrid | 200 | 90.0% | 90.0% | 0.925 | 0.48 |
| bm25 | — | 90.0% | 100% | **0.950** | 0.28 |
| vector | — | 80.0% | 100% | 0.883 | 0.46 |

| top_k | 命中率 | MRR | 检索 ms |
|---|---|---|---|
| 1 | 90.0% | 0.900 | 0.45 |
| 3 | 90.0% | 0.900 | 0.47 |
| 5（默认） | 100% | 0.925 | 0.53 |
| 8 | 100% | 0.925 | 0.50 |
| 10 | 100% | 0.925 | 0.49 |

结论（都是实测，不是推测）：
- **RRF k 从 10 到 200，Hit@1 和 MRR 一位不动**。原因是两路各自 top-30 高度重合，融合权重怎么调都排不出差别；所以默认 60 只是沿用惯例，不是调出来的最优值。
- **top_k 从 1 提到 5 才有收益（命中率 90%→100%），再往上饱和**；检索延迟 0.3~0.5 ms，与 top_k 基本无关。默认 5 是给下游重排留余量。
- 单路 BM25 的 MRR 略高于混合（0.950 vs 0.925）——小样本上的一题之差，不构成"去掉向量"的理由：关键词问法上向量单路 Hit@1 80%，混合靠两路互补保住 90%；口语题上两路都到 100%。

复现：`python scripts/sweep_params.py` → `reports/param_sweep.md`。

### 8.2 答案质量（30 条标注，检索对 ≠ 答得对）

检索命中率只能证明"资料找到了"。另建 30 条答案级评测：27 条可答（标注出处文档 + 答案关键词）+ 3 条库外问题（期望拒答）。

| 指标 | 数值 | 含义 |
|---|---|---|
| doc_hit | **100.00%** | 出处文档进入上下文 |
| evidence_hit | **88.89%** | 出处文档的摘录里含答案关键词 |
| answer_hit | **88.89%** | 最终答案含答案关键词 |
| support_rate | **100.00%** | 答对的样本全部有出处支撑 |
| refuse_ok | **0.00%** | 库外问题正确拒答的比例 |

三条未命中都是**抽取式降级**（未配 LLM Key）把同文档相邻句子当成答案：如"国家奖学金名额"应得"12 万名"，实际摘到《评审办法》的申请条件段；"证书遗失怎么办"的答案句被切片边界截断在"出具相应的证明书"。

**低置信拒答实验（做了，但默认关闭）：** 给 `RagPipeline` 加了 `min_bm25` 阈值。取 20 时库外 3 条全部拒答，但同一语料另外 11 条正常问题被误拒 2 条（"转专业需要什么条件"BM25 18.4、"休学最长时间"9.3）——BM25 绝对分随问句长度变化，短问句天然低分。也试过 IDF 覆盖度，方向相反（"食堂几点开门"覆盖度 1.00）。所以默认 `min_bm25=0`（关闭），只留 `RAG_MIN_BM25` 作实验开关；正解是大模型判定或 cross-encoder 分数，已进路线图。

复现：`python scripts/eval_answer.py --top-k 3` → `reports/answer_eval.md`；细节见 `docs/答案质量评测.md`。

### 8.3 与 LangChain 的 A/B（为什么没用框架）

把同一套切片、同一个哈希向量、同一批 16 道题用 LangChain 重拼一遍（`src/langchain_rag.py`：`Document` + `InMemoryVectorStore` + `BM25Retriever` + `EnsembleRetriever`，生成侧 `ChatPromptTemplate | ChatOllama | StrOutputParser`），用同一把尺子量：

| 指标 | 手写管线 | LangChain 版 |
|---|---|---|
| Hit@1 / Hit@3 / Hit@5 / MRR（16 题） | 93.8% / 93.8% / 100% / 0.9531 | 93.8% / 93.8% / 100% / 0.9531 |
| 管线构造 | 近 0 ms（懒加载） | 74.2 ms |
| 单题检索中位数 | **0.39 ms** | 2.53 ms |
| 生成层端到端（同模型同提示词） | 2.2–2.9 s | 2.2–4.4 s |

结论：**换框架不会让检索变准，只会让检索变慢、把可调参数藏起来**。所以生产路径仍只用 numpy；LangChain 那套只在 `scripts/requirements-ab.txt` 里作为对照实验存在。什么时候该上框架（数据源 10+、团队已有栈、需要 tracing、原型期不在乎可调性）也写进了 [docs/langchain_ab.md](docs/langchain_ab.md)。

## 9. 设计决策（答辩时会被问）

1. **为什么切片 500 字、重叠 80？** 规章/办法的"条"通常 100-400 字，500 字能装下完整条款；重叠 80 字防止答案跨块被截断。
2. **为什么 BM25 + 向量混合？** 政策文本有大量精确字段（10 日、5 个工作日、LPR 减 60 个基点、16000 元），纯向量对这类精确匹配明显更弱（口语化 Hit@1 仅 50%）；RRF 融合不需要调权重。
3. **为什么做查询改写？** 用户说的是口语（"评贫困生""国奖"），原文是公文（"家庭经济困难学生认定""国家奖学金"）。同义词表可维护、可解释、零训练成本，比直接上大模型改写更可控。
4. **怎么控制幻觉？** 提示词限定"只能依据资料、必须标引用、资料不足就说无法确定"；无 Key 时降级抽取式；后续加引用校验。
5. **数据会不会过期？** 会。政策是抓取时点的公开文本，所以产品上要支持"文档版本 + 引用溯源 + 更新提示"，这也是下一步。
6. **为什么不用 LangChain？** 不是印象，是测过：同一语料同一批题，两版检索指标一分不差（16 题 Hit@1 93.8%、MRR 0.9531），但 LangChain 版单题检索 2.53 ms vs 手写 0.39 ms、启动多 74 ms，还把 RRF c、切片、候选数都藏进抽象层。A/B 代码在 `src/langchain_rag.py`，结论与复现见 [docs/langchain_ab.md](docs/langchain_ab.md)。

## 10. 简历怎么写

> **高校学生政策问答助手（RAG）**（个人项目，2026.11）
> - 独立实现政策文档问答：标题感知切片 + BM25/向量混合检索（RRF）+ 查询改写（口语→政策术语）+ 大模型带引用生成。
> - 抓取并清洗 6 份公开政策文件（教育部规章、安徽省认定办法、资助政策等），自建 16 题标注评测集。
> - 16 题检索评测 Hit@1 93.8%、MRR 0.953、Hit@5 100%（关键词 10 题 90%，口语 6 题 100%）；查询改写把口语映射到公文术语，与拒答门控共用同一套 token。
> - 工程化：索引持久化、CLI + Streamlit 双入口、9 个单元测试、无 API Key 自动降级抽取式回答。
> - 自建 30 条答案级评测（出处命中 100%、答案命中 88.9%、有出处支撑 100%），并做了检索参数扫描：RRF k 10→200 指标不变、top_k 3 以上饱和，用数据说明默认值不是拍脑袋。
> - 服务化：FastAPI 接口层（统一错误码 + request-id）、40 条 pytest 数据驱动接口测试、多阶段 Dockerfile（343 MB、非 root）、GitHub Actions 三 job、压测实测 157 QPS / P95 69 ms。
> - Agent 层：3 个工具（政策检索 / 校历 / 网页抓取）+ 可解释规则规划器 + 多轮会话记忆；20 条标注集上工具选择准确率 20/20，接口端到端 P95 17.5 ms（自建小样本，不代表泛化）。

English bullet：

> Built a retrieval-augmented QA assistant over public university policies: heading-aware chunking, hybrid BM25 + vector retrieval with RRF, query rewriting (colloquial → policy terminology), and citation-grounded LLM generation. Created a 16-question labeled eval set (Hit@1 93.8%, MRR 0.953, Hit@5 100%); a hand-written vs LangChain A/B gave identical retrieval metrics at 6.5x lower retrieval latency (0.39 ms vs 2.53 ms). Built a 30-case answer-level eval (100% doc hit, 88.9% answer hit, 100% evidence support) and a retrieval parameter sweep. Shipped a FastAPI service (40 pytest cases, multi-stage Docker, GitHub Actions CI, 157 QPS at P95 69 ms) and a tool-calling agent layer (policy search / calendar / web fetch, session memory, 20/20 tool-selection accuracy on a self-built set).

### 三行版（一页简历放 3 个项目时用）

> **高校政策问答服务（RAG + FastAPI + Agent）**｜个人项目｜2026.11
> - 标题感知切片 + BM25/向量混合检索（RRF）+ 查询改写 + 带引用生成；自建 16 题评测 Hit@1 93.8%、Hit@5 100%；手写 vs LangChain A/B 指标一致、检索 0.39 vs 2.53 ms。
> - 30 条答案级评测（出处 100%、答案命中 88.9%）+ 检索参数扫描（RRF k 10→200 指标不变）；FastAPI 统一错误码 + 40 条接口测试 + Docker 343 MB + CI 三 job，压测 157 QPS / P95 69 ms。
> - Agent 层：政策检索 / 校历 / 网页抓取三工具 + 规则规划器 + 会话记忆，20 条标注集工具选择 20/20；全量 90 条测试。

## 11. 演示与答辩材料

- `docs/演示脚本.md`：3 分钟现场演示逐句稿
- `docs/答辩问答.md`：高频追问与参考答案

## 12. 改进路线图

- [ ] Cross-encoder rerank（bge-reranker）提升 Top-3 精度；同时用它的相关性分数做低置信拒答（BM25 阈值实测误拒 2/11，已放弃）
- [ ] 用大模型做查询改写，与同义词表做 A/B
- [ ] 引用校验：答案中的 [n] 必须能在上下文找到
- [ ] 文档版本管理 + 政策更新时间提示
- [x] Docker 化（多阶段构建 + 非 root + compose）
- [x] HTTP 接口层 + YAML 数据驱动接口测试 + CI
- [x] 压测基线（bench.py / locust）
- [x] Agent 工具调用（3 个工具 + 多轮记忆 + 20 条评测集）
- [ ] 答案级评测扩到 100 条并覆盖多跳问题（当前 30 条、单跳）
- [ ] 缓存与流式输出
- [ ] 用真实问法日志扩充工具选择评测集（当前 20 条与关键词表同源）
- [ ] 大模型规划路径实测（配置 LLM_API_KEY 后先跑这 20 条）
- [ ] 会话记忆换 Redis，支持多副本

## 13. 许可

仅用于学习与赛事展示；政策文本版权归原发布机构，引用时请注明来源。