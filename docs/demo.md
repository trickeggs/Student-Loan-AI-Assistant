# 01 在本机运行学生贷款助手

[打开政策引用效果图](assets/policy-citation.png) · [查看申请更正后的材料清单](assets/application-correction.png) · [查看模拟工单回执](assets/investigation-receipt.png)

界面和处理说明使用中文，提问和回答使用英文。模型在本机运行，政策依据来自历史资料。申请、贷款、身份和工单均为模拟数据。请只使用示例编号，不输入真实身份或付款信息。

## 1.1 安装环境

从仓库根目录执行。验证环境为 Windows、Python 3.10 和支持 BF16 的 NVIDIA GPU。推理使用 Qwen3-4B-Instruct-2507 基座，BGE 和 MiniLM 在 CPU 上完成检索与重排。三个模型文件共约 8.3 GB，需另留依赖、数据和运行缓存空间。

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

若 PowerShell 限制激活脚本，可直接用 `.\.venv\Scripts\python.exe` 代替后续命令里的 `python`。有合适的独立 Python 环境时可直接安装[依赖清单](../requirements.txt)。

## 1.2 准备知识库与模型

1. 按[数据说明](../data/README.md)下载 [Doc2Dial 数据包](https://doc2dial.github.io/file/doc2dial_v1.0.1.zip)，保存在 `data/raw/doc2dial_v1.0.1.zip`。已有 `doc2dial_doc.json` 时可将 `--source` 指向该文件。
2. 执行下列命令构建知识库、检查数据并下载模型。模型脚本使用[固定版本和文件校验值](../configs/models.json)，校验不一致时停止并保留原文件。生成的完整知识库、模型、索引和运行记录均留在本机。

```bash
python -B scripts/build_knowledge.py --source data/raw/doc2dial_v1.0.1.zip
python -B scripts/check_data.py --full
python -B scripts/restore_demo_models.py
python -B -m src.web.demo_server --check
```

[模型准备脚本](../scripts/restore_demo_models.py)从 [Qwen](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)、[BGE](https://huggingface.co/BAAI/bge-small-en-v1.5) 和 [MiniLM](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) 对应仓库取得文件。已有完整模型目录时，可先用 `python -B scripts/restore_demo_models.py --check --models "模型目录"` 离线核对全部文件。后续启动和真实推理验收使用同一个 `--models` 参数。目录中应包含以上三个按模型名命名的子目录。

## 1.3 启动与关闭

```bash
python -B -m src.web.demo_server
```

打开 [学生贷款助手](http://127.0.0.1:8000/demo)。首次需要推理或政策检索时加载模型并生成向量缓存。服务只监听本机，退出时在终端按 `Ctrl+C`。再次启动会保留本机对话历史。

| 运行选项 | 用途 |
| --- | --- |
| `--port 8100` | 默认端口被占用时改用 `http://127.0.0.1:8100/demo` |
| `--state outputs/second-demo` | 使用独立的模拟库和会话目录。默认目录为 `outputs/demo` |
| `--models models` | 指定三个模型子目录共同的父目录 |
| `--device cuda` | 显式使用支持 BF16 的 CUDA 设备。默认 `auto`，也可指定 `cpu`，推理耗时和内存需求随设备变化 |
| `--timeout 900` | 单次模型调用的等待上限，单位为秒。工单草稿有效期独立计算 |

# 02 复现三条对话

每个案例从“新建对话”开始。按顺序逐条发送，等待对应回答后再继续。下表列出核对要点，生成文本可能随设备和运行环境变化。

## 2.1 月供压力与政策依据

| 英文输入 | 核对要点 |
| --- | --- |
| `I'm having trouble with my student loan payments.` | 先区分还款压力与已付款未显示，不查个人账户 |
| `I can't afford the monthly amount anymore.` | 展示政策回答。点引用序号查看原文与出处 |
| `Would I qualify for that?` | 沿用上轮主题，说明无法仅凭历史资料确认个人资格 |

## 2.2 申请进度与编号更正

| 英文输入 | 核对要点 |
| --- | --- |
| `I applied for student aid weeks ago and still haven't heard back.` | 追问申请号 |
| `TPD-1001` | 返回收入证明和身份证明两项缺件 |
| `Sorry, I meant TPD-1004.` | 重新查询，当前清单只剩收入证明。刷新页面仍能看到更正结果 |

## 2.3 付款未匹配与调查授权

| 英文输入或操作 | 核对要点 |
| --- | --- |
| `The money left my bank days ago but the payment isn't showing on my student loan.` | 只追问贷款账户尾号 |
| `4242` | 读取模拟记录，说明付款暂未匹配 |
| `Does that mean my payment failed?` | 引用已有回执解释，不将未匹配判为付款失败 |
| `Yes, please.` | 复查异常后产生待确认草稿，未提交工单 |
| 点击“先问别的”暂存草稿，再输入 `While we're here, can you check my application TPD-1006?` | 切换到申请查询，返回三项缺件，之前的草稿仍独立保留 |
| 点击“返回草稿”，再点“取消草稿” | 本次操作没有创建确认记录或工单 |

**单独验证提交**　另开对话，发送 `Check my student loan payment for account ending 4242.`，收到调查提议后回复 `Yes, please.`。核对草稿后点击“确认提交模拟工单”。回执表示模拟工单已登记，付款仍待核实。自动验收还会对同一确认请求重复调用，核对最终只有一张工单。

# 03 验证与复现范围

| 验证层级 | 命令 | 检查内容 |
| --- | --- | --- |
| 对话规则和模拟业务接口 | `python -B -m pytest -q tests` | 无需模型权重。用可控分类结果、临时 SQLite 和本机 HTTP 验证追问、越权拦截、草稿过期、重复提交及回执丢失后的恢复 |
| 真实模型完整流程 | `python -B scripts/verify_demo.py` | 自动建立临时模拟库，执行上面三组对话与独立确认分支。检查模型调用、引用、缺件、会话恢复和工单数量 |
| 检索与执行策略 | [两项实验](../experiments/README.md) | 默认逐项复算保存的记录。重新检索需要完整资料，执行策略重新推理需要已启动的 Demo |

真实模型验收会启动自己的模型进程。显存只能容纳一个进程时，先关闭交互服务。脚本使用独立的临时业务库，结束后释放模型并清理该库。`--check` 只核对文件，实际生成需执行真实模型验收。这里的三组对话和确认分支未覆盖[产品验收集](../data/eval/README.md)的全部场景。

# 04 代码入口

| 要查看的能力 | 主要文件 |
| --- | --- |
| 页面、结果卡和来源说明 | [页面](../web/static/loan.html) · [交互](../web/static/loan.js) · [处理过程](../web/static/loan-story.js) · [展示脱敏](../web/static/loan-privacy.js) |
| 启动、接口和对话恢复 | [本机服务](../src/web/demo_server.py) · [接口](../src/web/demo_api.py) · [任务与历史](../src/web/demo_jobs.py) |
| 任务理解与跨业务衔接 | [对话判断](../src/runtime/loan_dialogue.py) · [记忆](../src/runtime/loan_memory.py) · [LangGraph 主流程](../src/runtime/demo_graph.py) |
| 模型与政策依据 | [本地推理](../src/inference/demo_worker.py) · [检索](../src/rag/demo_graph.py) · [引用核验](../src/runtime/demo_answers.py) |
| 查询、授权与提交 | [业务接口](../src/case_resolution/service.py) · [任务约束](../configs/task_contract.json) · [确认与恢复](../src/case_resolution/runtime.py) · [结果校验](../src/case_resolution/verifier.py) |

[项目背景](../README.md) · [产品需求](PRD.md) · [产品技术路线](implementation.md) · [真实模型验收脚本](../scripts/verify_demo.py)
