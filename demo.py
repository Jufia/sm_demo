"""
demo.py — SpecAgent 最小可运行 Demo

用法：
  1. 先在 GPU 节点上用 vLLM 部署 Qwen2.5-1.5B-Instruct：
     CUDA_VISIBLE_DEVICES=0 vllm serve /path/to/Qwen2.5-1.5B-Instruct \
       --dtype auto --trust-remote-code \
       --served_model_name Qwen2.5-1.5B-Instruct \
       --host 0.0.0.0 --port 8888

  2. 运行本脚本：
     python demo.py                     # Mock 模式（不需要 API，展示流程）
     python demo.py --real-ms           # 真实 MS API 模式
     python demo.py --sample N          # 运行第 N 个样本
     python demo.py --all               # 运行所有 3 个样本
"""
import argparse
import json
import os
import sys
from pathlib import Path

# 确保项目根目录在 Python 路径中
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agent import SpecAgent


# ================================================================
# 示例数据：5 个用于展示的谱图样本
# ================================================================

SAMPLE_DATA = [
    {
        "name": "Sample 1 — 乙醇 (Ethanol)",
        "smiles": "CCO",
        "peaks": "31.0:0.5, 45.0:1.0, 46.0:0.3",
        "task": "Predict the molecular structure from the given mass spectrometry data.",
    },
    {
        "name": "Sample 2 — 苯酚 (Phenol)",
        "smiles": "C1=CC=C(C=C1)O",
        "peaks": (
            "39.0:0.3, 50.0:0.4, 51.0:0.6, 63.0:0.3, 65.0:0.8, "
            "66.0:0.9, 74.0:0.5, 75.0:0.4, 76.0:0.3, 77.0:0.6, "
            "78.0:0.2, 79.0:0.7, 80.0:0.3, 91.0:0.4, 93.0:0.5, "
            "94.0:1.0, 95.0:0.1"
        ),
        "task": "Predict the molecular structure from the given mass spectrometry data.",
    },
    {
        "name": "Sample 3 — 乙酸 (Acetic Acid)",
        "smiles": "CC(=O)O",
        "peaks": (
            "28.0:0.2, 29.0:0.3, 42.0:0.6, 43.0:1.0, 44.0:0.4, "
            "45.0:0.8, 46.0:0.1, 60.0:0.5, 61.0:0.05"
        ),
        "task": "Predict the molecular structure from the given mass spectrometry data.",
    },
    {
        "name": "Sample 4 — 甲苯 (Toluene)",
        "smiles": "CC1=CC=CC=C1",
        "peaks": (
            "27.0:0.2, 39.0:0.3, 45.0:0.4, 50.0:0.3, 51.0:0.6, "
            "52.0:0.2, 62.0:0.2, 63.0:0.5, 64.0:0.3, 65.0:1.0, "
            "66.0:0.1, 91.0:0.7, 92.0:0.5"
        ),
        "task": "Predict the molecular structure from the given mass spectrometry data.",
    },
    {
        "name": "Sample 5 — 苯 (Benzene)",
        "smiles": "C1=CC=CC=C1",
        "peaks": "39.0:0.3, 50.0:0.4, 51.0:0.6, 52.0:0.3, 77.0:0.5, 78.0:1.0, 79.0:0.1",
        "task": "Predict the molecular structure from the given mass spectrometry data.",
    },
]


def format_peaks_short(peaks_str: str, max_len: int = 80) -> str:
    """截断过长的峰值字符串用于显示。"""
    if len(peaks_str) <= max_len:
        return peaks_str
    return peaks_str[:max_len] + "..."


def run_sample(agent: SpecAgent, sample: dict) -> dict:
    """运行一个样本，返回结果字典。"""
    print(f"\n{'='*60}")
    print(f"▶ 样本: {sample['name']}")
    print(f"  真实 SMILES: {sample['smiles']}")
    print(f"  谱图 (前80字符): {format_peaks_short(sample['peaks'])}")
    print(f"{'='*60}")

    result = agent.invoke(
        task=sample["task"],
        spectra_input={"ms": sample["peaks"]},
    )

    predicted_smiles = result.get("answer") or (
        result.get("smiles_list", [None]) or [None]
    )[0]

    print(f"\n--- 结果 ---")
    print(f"  预测 SMILES: {predicted_smiles}")
    print(f"  真实 SMILES: {sample['smiles']}")
    print(f"  是否匹配: {'✓' if predicted_smiles == sample['smiles'] else '✗'}")
    print(f"  步数: {result.get('steps', '?')}")
    print(f"  工具历史: {result.get('tool_history', [])}")
    print(f"  总对话轮次: {len(result.get('history', []))}")

    return {
        "name": sample["name"],
        "true_smiles": sample["smiles"],
        "predicted": predicted_smiles,
        "correct": predicted_smiles == sample["smiles"],
        "steps": result.get("steps"),
        "tool_history": result.get("tool_history"),
        "history_count": len(result.get("history", [])),
    }


def main():
    parser = argparse.ArgumentParser(
        description="SpecAgent Demo — 谱图解释 Agent"
    )
    parser.add_argument(
        "--sample", type=int, default=1,
        help="运行第 N 个样本 (1-5, 默认: 1)"
    )
    parser.add_argument(
        "--all", action="store_true",
        help="运行所有 5 个样本"
    )
    parser.add_argument(
        "--real-ms", action="store_true",
        help="使用真实 MS API（而非 mock）"
    )
    parser.add_argument(
        "--vllm-base", type=str, default="http://0.0.0.0:8888/v1",
        help="vLLM API 地址 (默认: http://0.0.0.0:8888/v1)"
    )
    parser.add_argument(
        "--model", type=str, default="Qwen2.5-1.5B-Instruct",
        help="vLLM 模型名 (默认: Qwen2.5-1.5B-Instruct)"
    )
    parser.add_argument(
        "--max-steps", type=int, default=5,
        help="Agent 最大步数 (默认: 5)"
    )
    parser.add_argument(
        "--ms-api", type=str, default=None,
        help="MS API 地址 (默认环境变量 MS_API_BASE_URL 或 mock)"
    )
    args = parser.parse_args()

    # 设置 MS API 地址
    if args.ms_api:
        os.environ["MS_API_BASE_URL"] = args.ms_api

    print(f"{'='*60}")
    print(f"  SpecAgent Demo")
    print(f"  模型: {args.model}")
    print(f"  vLLM API: {args.vllm_base}")
    print(f"  MS 工具: {'真实 API' if args.real_ms else 'Mock'}")
    print(f"  最大步数: {args.max_steps}")
    print(f"{'='*60}\n")

    # 初始化 Agent
    print("初始化 SpecAgent...")
    agent = SpecAgent(
        max_steps=args.max_steps,
        vllm_api_base=args.vllm_base,
        vllm_model_name=args.model,
        use_mock_tools=not args.real_ms,
    )
    print("✓ Agent 初始化完成\n")

    # 选择要运行的样本
    if args.all:
        samples_to_run = SAMPLE_DATA
    else:
        idx = max(0, min(args.sample - 1, len(SAMPLE_DATA) - 1))
        samples_to_run = [SAMPLE_DATA[idx]]

    # 运行
    all_results = []
    for sample in samples_to_run:
        result = run_sample(agent, sample)
        all_results.append(result)

    # 汇总
    if len(all_results) > 1:
        correct = sum(1 for r in all_results if r["correct"])
        print(f"\n{'='*60}")
        print(f"  汇总: {correct}/{len(all_results)} 正确")
        for r in all_results:
            mark = "✓" if r["correct"] else "✗"
            print(f"  [{mark}] {r['name']}: 预测={r['predicted']}, 真实={r['true_smiles']}")
        print(f"{'='*60}")

    # 保存日志
    log_path = "demo_results.json"
    with open(log_path, "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存至 {log_path}")


if __name__ == "__main__":
    main()
