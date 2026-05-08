# SpecAgent Demo

基于 **LangGraph** 的 **Reason-Act-Critique** 循环 Agent，用于分子谱图（Mass Spectrometry）解释。

从原始项目中提炼出的最小可运行版本，聚焦于展示核心架构而非分布式优化。

## 项目架构

```
spec_master_demo/
├── demo.py                      # 入口脚本：CLI 参数 + 样本运行
├── requirements.txt             # Python 依赖
├── README.md
│
└── agent/
    ├── __init__.py              # 导出 SpecAgent
    ├── specagent.py             # 核心 Agent：Reason-Act-Critique 循环
    │
    ├── llms/
    │   ├── __init__.py
    │   ├── base_llm.py          # LLM 抽象基类
    │   └── vllm_llm.py          # vLLM OpenAI-兼容 API 适配器
    │
    └── conf/
        ├── prompts/
        │   ├── reasoning.yaml   # Reason 节点 Prompt 模板
        │   └── critique.yaml    # Critique 节点 Prompt 模板
        └── tools/
            ├── MS_PREDICT_SMILES.yaml  # MS → SMILES 预测工具定义
            ├── MS_RETRIEVE_SIMILES.yaml # MS → 数据库检索工具定义
            └── ANSWER.yaml             # 最终答案工具定义
```

## 核心概念

### Reason-Act-Critique 循环

```
┌─────────┐     ┌─────────┐     ┌───────────┐
│ Reason  │────▶│   Act   │────▶│ Critique  │
│ (LLM选  │     │ (执行   │     │ (LLM分析  │
│  工具)  │     │  工具)  │     │  结果)    │
└─────────┘     └─────────┘     └───────────┘
                     │                │
                     │ (有答案?)      │ (无答案)
                     ▼                ▼
                    END           ┌─────────┐
                                 │ Reason  │ (继续循环)
                                 └─────────┘
```

1. **Reason 节点**：LLM（Qwen2.5-1.5B-Instruct）根据当前状态（任务、谱图数据、候选分子、约束、上一步观察）选择一个工具
2. **Act 节点**：执行选中的工具
   - `MS_PREDICT_SMILES`：基于质谱数据预测候选 SMILES
   - `MS_RETRIEVE_SIMILES`：从数据库检索相似分子
   - `ANSWER`：输出最终答案
3. **Critique 节点**：LLM 分析执行结果，更新候选分子列表和约束
4. 循环直到 LLM 选择 `ANSWER` 或达到最大步数

## 部署与运行

### 1. 安装依赖

```bash
cd spec_master_demo
pip install -r requirements.txt
```

### 2. 部署 LLM

使用 vLLM 部署 Qwen2.5-1.5B-Instruct（2 × A100-40G 足够跑这个模型）：

```bash
# 在 GPU 节点上执行
CUDA_VISIBLE_DEVICES=0 vllm serve /path/to/Qwen2.5-1.5B-Instruct \
    --dtype auto \
    --trust-remote-code \
    --served_model_name Qwen2.5-1.5B-Instruct \
    --host 0.0.0.0 \
    --port 8888
```

验证部署：
```bash
curl http://localhost:8888/v1/models
```

### 3. 运行 Demo

```bash
# Mock 模式（不需要 MS API，展示 Agent 流程）
python demo.py

# 运行第 3 个样本
python demo.py --sample 3

# 运行所有 5 个样本
python demo.py --all

# 真实 MS API 模式
python demo.py --real-ms --ms-api http://your-ms-api:9000

# 自定义 vLLM 地址
python demo.py --vllm-base http://your-host:8888/v1 --model Qwen2.5-1.5B-Instruct
```

### 4. 与 MS API 对接

默认 MS API 地址为 `http://101.126.67.113:9000`，可通过环境变量覆盖：

```bash
export MS_API_BASE_URL="http://your-ms-service:9000"
python demo.py --real-ms
```

## 与原始项目的差异

| 维度 | 原始项目 | Demo |
|------|---------|------|
| LLM | 多模型支持（Azure GPT-5 / vLLM Qwen2.5-7B） | **Qwen2.5-1.5B-Instruct** |
| 分布式 | 轻量级分布式训练探索 | 无分布式优化 |
| 工具 | 硬编码 API 调用（异步/同步版本不一致） | 统一抽象 + mock 回退 |
| 配置 | 多 prompt 模板 + 冗余辅助函数 | **精简到 4 个 YAML 文件** |
| MS API | 同步/异步两套代码，版本混杂 | 统一 httpx，mock 可选 |
| 入口 | 远程路径硬编码 | 本地 CLI 参数 |
| 文档 | 仅有 "i made it！" | 完整注释 + README |

## License

根据原始项目许可证。
