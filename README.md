# RAG · 可追溯的本地知识库

[![CI](https://github.com/ibhYin/RAG/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ibhYin/RAG/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-问答链-1C3C3C?logo=langchain&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-本地模型-6366F1)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

导入中文 PDF、Markdown 或 TXT，围绕文档连续追问。页面实时显示检索进度和逐段生成的答案，点击引用即可回到原文核对。

[快速开始](#快速开始) · [核心能力](#核心能力) · [流式问答](#流式问答) · [检索评估](#检索评估) · [配置与运行边界](#配置与运行边界)

> **星河项目的试用期是多少天？**
>
> 星河项目的试用期为 **14 天**。[星河项目试用手册](examples/documents/handbook.md#试用与申请)

## 快速开始

需要 macOS 或 Linux、Python 3.10+、Ollama 和 `lsof`。以下步骤从全新克隆开始。

### 1. 安装项目并复制样例

```sh
git clone https://github.com/ibhYin/RAG.git
cd RAG
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
mkdir -p data/raw
cp -n examples/documents/* data/raw/
```

### 2. 准备本地模型

启动 Ollama。如果它尚未运行，在另一个终端执行 `ollama serve`。然后下载问答和嵌入模型。

```sh
ollama pull qwen2.5:1.5b
ollama pull bge-m3
```

### 3. 建立索引并打开问答页

```sh
python -m app.main ingest
python -m app.main maintain-indexes --migrate-legacy
python -m app.main web --host 127.0.0.1 --port 8000
```

第二条命令把首次入库生成的索引移到受管理目录，沿用已有的解析结果和向量。

打开 <http://127.0.0.1:8000>，提问「星河项目的试用期是多少天？」，再点答案中的引用核对原句。也可以换一个参考问题继续验证。[四个问题与参考证据](examples/evaluation.json)

## 核心能力

- **带引用的多轮问答**。结合对话改写追问，展示检索与生成进度，并保留可定位的原文引用。
- **三种检索模式**。可单独使用向量或 BM25。混合模式并行召回后融合结果，一路出错时继续使用另一路，并在页面显示降级原因。
- **无证据不编造**。检索未命中时自动改写问题、放宽阈值重试；仍无证据就跳过回答生成，直接提示补充关键词。上下文不足时只回答有依据的部分。
- **安全重建索引**。在独立目录构建并校验新索引，成功后原子切换，失败时保留当前索引。
- **增量入库**。入库前按文件指纹比对，内容与切片参数都没变的文件直接跳过，只重新嵌入有变化的文件。

Web 使用 FastAPI 和原生 JavaScript，问答链使用 LangChain，向量和关键词索引分别使用 Chroma 与 SQLite FTS5。

<details>
<summary>文档入库流程</summary>

<a href="assets/ingestion-pipeline-light.svg">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/ingestion-pipeline-dark.svg">
    <img src="assets/ingestion-pipeline-light.svg" alt="文档经过解析、缓存和切片，写入 Chroma 向量库与 BM25 索引">
  </picture>
</a>

入库前先比对文件指纹（内容加切片参数），未变化的文件跳过加载与向量编码；索引目录中的 `fingerprints.json` 记录这批指纹。

</details>

<details>
<summary>问答检索流程</summary>

<a href="assets/query-pipeline-light.svg">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/query-pipeline-dark.svg">
    <img src="assets/query-pipeline-light.svg" alt="问题经过改写、条件提取和检索，最终生成带原文引用的答案">
  </picture>
</a>

</details>

## 流式问答

网页提交问题后，服务端返回任务 ID。页面通过 SSE 订阅任务进度，生成时只接收新增文字，完成后用最终答案和引用更新页面。连接中断时，页面自动改为查询原任务，避免重复提问和计费。

| 阶段 | 执行方式 |
| --- | --- |
| 意图识别、追问改写、公司识别 | 每次问答合并调用一次 `ainvoke()`，解析失败时按原问题检索 |
| 混合检索 | 异步编码问题，同时在线程池执行 BM25。编码完成后在线程池查询 Chroma |
| 重排、压缩 | 可选的远程重排使用异步 HTTP，本地压缩在线程池执行 |
| 答案生成 | LangChain `astream()` 接收模型片段，通过 SSE 推送到页面 |

<details>
<summary>并发上限与排队示例</summary>

在 [环境变量配置](.env.example) 中可分别调整以下上限。任务状态保存在单个服务进程的内存中。

| 环境变量 | 默认值 | 限制范围 |
| --- | ---: | --- |
| `MAX_CONCURRENT_ANSWERS` | 3 | 意图识别、查询改写和答案生成共享的模型调用额度 |
| `MAX_CONCURRENT_RETRIEVALS` | 3 | 同时进行检索、重排和压缩的问答任务数 |
| `MAX_ANSWER_JOBS` | 10 | 网页问答中等待和运行的任务总数，达到上限后新请求返回 HTTP 429 |

例如，已有 3 个回答正在生成时，第 4 个问题如果无需先调用模型，且检索有空位，就能先检索。生成仍需等待模型额度释放。切换会话会关闭页面订阅，已提交的任务继续运行。

</details>

## 检索评估

一次历史实验用 **16 份 A 股年报、36 道人工复核题**比较了三种检索方式。下表各组均关闭重排，实验语料未随仓库分发。

| 检索方式 | Hit@1 | Hit@5（命中题数） | MRR |
| --- | ---: | ---: | ---: |
| 向量 | 25.0% | 44.4%（16/36） | 0.331 |
| BM25 | 27.8% | 50.0%（18/36） | 0.360 |
| 混合 | **33.3%** | **52.8%（19/36）** | **0.422** |

按 Hit@5 计，混合比向量多命中 3 题（8.3 个百分点），差异未达统计显著。精确匹配题上 BM25 的 Hit@5 更高，语义改写题上向量的 Hit@5 更高。当时的指标口径是 Hit@K（前 K 条至少命中一条）；当前代码输出 Precision@K（前 K 条相关占比），[评测集公开副本](examples/evaluation-16reports.jsonl) 随仓库分发。

<details>
<summary>实验条件、重排结果与评估命令</summary>

实验共 15,799 个切片，精确匹配、语义改写和跨段多跳各 12 题。检索参数为 `--top-k 10 --pool 100 --threshold 0`，RRF k=60。人工逐条判断三路 top-10 的去重并集，三路均未找到正确切片的 14 题按零分计。混合相对向量的 Hit@5 差值 95% CI 为 [−5.6, +22.2] 个百分点，McNemar p=0.453。

| 条件 | Hit@1 | Hit@3 | Hit@5 | MRR | Recall@5（下界） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 向量 | 0.250 | 0.417 | 0.444 | 0.331 | 0.342 |
| BM25 | 0.278 | 0.444 | 0.500 | 0.360 | 0.367 |
| 混合 | 0.333 | 0.500 | 0.528 | 0.422 | 0.408 |
| 向量 + 重排 | 0.306 | 0.500 | 0.528 | 0.402 | 0.378 |
| 混合 + 重排 | 0.306 | 0.528 | 0.528 | 0.423 | 0.413 |

混合检索启用重排后，Hit@5 持平，p50 延迟从约 470 ms 增至约 1,380 ms（同机顺序执行）。Recall@K 受人工标注覆盖范围限制，仅作下界参考。

可用公开样例练习标注和快照比较。将 `--relevant` 的占位符换成在检索结果中人工核对过的 `chunk_id`。

```sh
export RETRIEVAL_QUERY_CACHE="$PWD/data/eval-query-cache.json"
python -m app.main retrieve "星河项目的试用期是多少天？" --method hybrid --top-k 5
python -m app.main eval label "星河项目的试用期是多少天？" --relevant '<实际 chunk_id>'
python -m app.main eval run --method vector --k 1,3,5 --save reports/vector.json
python -m app.main eval run --method hybrid --k 1,3,5 --save reports/hybrid.json
python -m app.main eval compare reports/vector.json reports/hybrid.json
```

正式比较时固定语料、标注和模型配置，并用查询缓存固定查询向量。实验中未使用缓存时，同一份标注重跑三次的 Hit@5 为 0.500、0.528、0.556。样例只有两份文档，适合验收流程。

</details>

## 配置与运行边界

- **运行模式**。默认本机开放模式具备管理权限，请保持监听 `127.0.0.1`。主 Web 服务以单 worker 运行。[部署模板](deploy/)
- **运行数据**。原文件、索引、解析缓存、对话及权限配置保存在本地。[数据目录说明](data/README.md)

<details>
<summary>嵌入模型与索引绑定</summary>

对话和嵌入可分别配置 OpenAI 兼容端点。`EMBEDDING_BASE_URL` 填到 `/v1`，SDK 会追加 `/embeddings`。设置页保存的 `config/runtime_config.json` 优先于 `.env` 中的同名字段。

索引清单记录建库时的嵌入模型。更换模型后需用新目录重新入库，或在设置中重建索引。模型不匹配期间，向量检索拒绝使用旧向量，混合检索降级为 BM25。

PDF 结构化解析、扫描件 OCR、音视频转写和本地上下文压缩均需额外配置。使用外部模型服务可能产生费用。[环境变量示例](.env.example)

</details>

<details>
<summary>按公司筛选与旧索引补写</summary>

按公司筛选使用入库时从「代码_年份_公司」格式文件名提取的字段，例如 `002626_2019_金达威.pdf`。识别失败或筛选无结果时，会在全库检索。两份公开样例没有公司字段。

已有索引可在停服后补写公司字段。命令只更新元数据，沿用已有向量。

```sh
# 预览待补写的文档、切片和公司
python -m app.main maintain-indexes --backfill-company
# 写入元数据
python -m app.main maintain-indexes --backfill-company --apply-backfill
```

</details>

<details>
<summary>启用登录与访问组</summary>

先停止 Web 服务。在尚未创建认证文件的新环境中，复制示例策略，为 `demo-admin` 设置密码并生成会话密钥。脚本以独占模式创建认证文件，保护已有配置。[权限示例](config/access_policy.example.json)

```sh
cp -n config/access_policy.example.json config/access_policy.json
python - <<'PY'
import json
import os
import secrets
from getpass import getpass
from pathlib import Path

from app.web_auth import hash_password

path = Path("config/web_auth.json")
password = getpass("设置 demo-admin 密码（至少 8 位）: ")
if len(password) < 8:
    raise SystemExit("密码至少 8 位")
payload = {
    "secret": secrets.token_urlsafe(32),
    "users": {"demo-admin": {"password_hash": hash_password(password)}},
}
fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
with os.fdopen(fd, "w") as output:
    json.dump(payload, output)
PY
```

重启后用新密码登录，在「用户」页创建账号和分配访问组。可登录账号须同时存在于权限策略和认证文件中。

</details>

<details>
<summary>开发验证</summary>

```sh
python -m pip install ruff==0.14.10 coverage==7.13.1
python -m ruff check --target-version py310 app chains rag scripts tests
python -m coverage run --source=app,chains,rag -m pytest -q
python -m coverage report --show-missing --skip-empty
for file in tests/*.cjs; do node "$file" || exit 1; done
```

GitHub Actions 的运行摘要展示 `app`、`chains` 和 `rag` 的 Python 行覆盖率，未覆盖行号见 Python 任务日志。Ruff 检查失败会阻止 CI 通过，覆盖率暂不设门槛。

测试使用临时数据和模拟模型。[公开样例回归检查](tests/test_public_demo.py)

</details>
