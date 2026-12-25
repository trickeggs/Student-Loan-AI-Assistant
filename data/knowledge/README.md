# 01 学生贷款政策知识库

## 1.1 同一份资料如何回答不同问题

[贷款切片样例](loan_examples.jsonl)保留原工程默认视图的 10 条记录。以其中的 *Lower or Suspend Student Loan Payments* 为例，同一文档的三个章节都谈到还款压力，适用的提问却不同。

| 用户补充的信息 | 回看样例 | 原文位置 `span_ids` | 核对重点 |
| --- | --- | --- | --- |
| “我只担心下一期。” | [Get Temporary Relief](loan_examples.jsonl#L8) | 42–47 | 找到短期缓解安排及需要核实的影响，避免直接套用长期方案 |
| “我希望长期降低月供。” | [Apply for an Income-Driven Repayment Plan](loan_examples.jsonl#L6) | 15–21 | 区分一般说明与个人核算结果，原文中的示例金额不能成为用户承诺 |
| “我已有按收入还款计划，最近收入下降了。” | [Change Your Income-Driven Repayment Plan](loan_examples.jsonl#L7) | 34–40 | 识别用户已有计划，核对重新核算相关资料，避免只重复首次申请步骤 |

**引用核验需要定位到具体段落。** 仅核对文档标题，三种回答都可能被判为命中。核对章节、正文和用户补充的条件，才能识别引用相关却答非所问的情况。

## 1.2 样例选取

| 样例行 | 文档主题 | 保留目的 |
| --- | --- | --- |
| [1](loan_examples.jsonl#L1)、[8](loan_examples.jsonl#L8) | 暂缓还款与短期困难 | 核对选项、附带影响及不能省略的限制 |
| [2](loan_examples.jsonl#L2)、[4](loan_examples.jsonl#L4) | 家长 PLUS 贷款与合并贷款 | 核对贷款类型和条件，也可与[中文训练样本](../training/README.md)对照 |
| [3](loan_examples.jsonl#L3)、[9](loan_examples.jsonl#L9)、[10](loan_examples.jsonl#L10) | 贷款服务机构、还款困难与逾期风险 | 区分一般核实途径和个人付款查询 |
| [5](loan_examples.jsonl#L5)、[6](loan_examples.jsonl#L6)、[7](loan_examples.jsonl#L7) | 还款计划选择、申请和调整 | 分辨首次了解计划、已有计划发生变化等不同阶段 |

样例来自 8 份历史英文文档，共覆盖 74 个正文片段。每行是一个完整 JSON 对象，保留原切片中的英文、分段、来源和标识。样例按场景选取，不用于推算全库检索命中率。

# 02 数据来源、版本与署名

- **来源**　[IBM/doc2dial 数据卡](https://huggingface.co/datasets/IBM/doc2dial)与 [v1.0.1 数据加载说明](https://huggingface.co/datasets/IBM/doc2dial/blob/main/doc2dial.py)。知识库只读取 `doc2dial_doc.json` 中的 `doc_data.studentaid`。文档正文和对话样本分开处理。
- **原作**　Song Feng、Hui Wan、Chulaka Gunasekara、Siva Patel、Sachindra Joshi、Luis Lastras，[doc2dial: A Goal-Oriented Document-Grounded Dialogue Dataset](https://aclanthology.org/2020.emnlp-main.652/)。
- **许可与改动**　[IBM 数据卡的许可声明](https://huggingface.co/datasets/IBM/doc2dial#licensing-information)标注 [Creative Commons Attribution 3.0 Unported](https://creativecommons.org/licenses/by/3.0/)。本项目选取 StudentAid 子集，规范空白、按章节合并正文、生成切片标识与长度字段，再筛选学生贷款样例。引用数据不表示原作者或相关机构对本项目的认可。
- **使用限制**　资料反映采集时的文本，包含历史计划名称、金额示例及有时效的安排。原文可供追溯，当前规则和个人适用性需另行核实。业务库中的 `local-simulated://` 条目不属于 Doc2Dial。

# 03 从原始文档到检索切片

## 3.1 三种视图

完整检索库按 `doc_id` 计有 92 份 StudentAid 文档。以下三个视图均覆盖相同的 6,231 个正文片段，切片条数不能相加为独立知识量。

| 视图 | 合并阈值 | 切片数 | 用途 |
| --- | --- | ---: | --- |
| `section_small` | 约 200 个词元或 900 个字符 | 978 | 默认检索，保留局部条件和上下文 |
| `section_medium` | 约 550 个词元或 2,200 个字符 | 758 | 对照较长上下文能否减少条件割裂 |
| `span_atomic` | 一条正文片段单独成片 | 6,231 | 逐段核对原文，检查证据缺失的位置 |

1. **恢复顺序**　按原始文档顺序读取，文档内按起始位置、片段编号排序。压缩空白，跳过空内容和无法定位的正文。
2. **识别边界**　标题更新所属章节，并结束上一片。正文片段间保留一个空行，禁止跨标题拼接。
3. **控制长度**　加入下一段将超过任一阈值时另起一片，单个长片段保持完整。词元数量采用字符和单词规则估算，不能当作生成模型的实际计费或上下文用量。
4. **写入来源**　每份文档、每种视图单独编号。跨视图比较时用 `doc_id` 与 `span_ids` 的组合定位相同原文，切片序号只在对应视图内有意义。

## 3.2 字段字典

| 字段 | 含义与使用约束 |
| --- | --- |
| `chunk_id`、`chunk_version` | 切片唯一标识与切片策略版本，用于去重、排序及引用回看 |
| `domain`、`doc_id`、`source` | 资料范围、原始文档标识及数据集内来源。`IBM/doc2dial#…` 是来源标识，不是当前政策网址 |
| `title`、`section`、`tags` | 文档标题、所属章节和检索标签。标签依次保留章节和标题 |
| `content`、`span_ids` | 清理后的正文及有序原始片段编号，编号为字符串，需在该文档内解释 |
| `chunk_type` | `doc2dial_section_span_group`，标记正文来自 Doc2Dial 章节片段 |
| `char_count`、`token_count_estimate` | 正文字符数和估算词元数，用于检查切片大小 |

# 04 本地复现与引用检查

## 4.1 构建与复核

按[数据准备步骤](../README.md)运行 [build_knowledge.py](../../scripts/build_knowledge.py)。脚本支持原始 ZIP 或 JSON，读取压缩包时只打开文档成员。默认写入仓库根目录下的 `data/knowledge/doc2dial_gold/studentaid/`。

```text
chunks_section_small_v1.jsonl
chunks_section_medium_v1.jsonl
chunks_span_atomic_v1.jsonl
```

可用 `--output` 指定独立输出目录，再用 `python -B scripts/check_data.py --full 路径` 核对。来源不匹配或已有同名文件内容不同时停止。已有文件和基准一致时复用原文件。

[清单](../manifest.json)中的 `studentaid_sha256_canonical` 对 StudentAid 对象按键排序，以紧凑 UTF-8 JSON 计算。输出及公开样例的 `sha256_lf` 在将 CRLF 换成 LF 后计算。除摘要外，[检查脚本](../../scripts/check_data.py)还会逐一核对三种视图的原文覆盖范围，以及 10 条公开样例与默认视图是否一致。

## 4.2 切片如何进入回答

1. **建索引**　运行时组合标题、正文和标签，分别构建 BM25 关键词索引与 BGE 语义向量索引。向量缓存在本机，与语料和模型版本关联。数据脚本只准备切片，不下载模型或生成向量。
2. **选证据**　两路召回后按切片标识合并去重，再由重排模型和相关性检查筛选。未获得可用证据时说明资料缺口。
3. **核引用**　生成使用筛选后的文本副本，核验以实际送入模型的内容为准。展示时从引用编号回到原切片。原文中存在某个数字，也不能据此推断用户的月供。
4. **查原文**　从回答引用找到 `chunk_id`，再用 `doc_id` 和 `span_ids` 核对原始文档。具体检索参数与风险控制见[技术路线第 4 章](../../docs/implementation.md)。
