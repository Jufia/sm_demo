"""
specagent.py — SpecAgent 核心实现

基于 LangGraph 的 Reason-Act-Critique 循环 Agent，用于谱图解释。
工作流程：
  1. Reason 节点：LLM 根据当前状态选择下一个工具（JSON action）
  2. Act 节点：执行工具（MS_PREDICT_SMILES / MS_RETRIEVE_SIMILES / ANSWER）
  3. Critique 节点：LLM 分析执行结果，更新候选分子列表和约束
  4. 循环直到生成 ANSWER 或达到最大步数

注意：MS 工具通过 HTTP 调用外部 API 服务，demo 中内置了 mock 模式，
      当 API 不可用时自动回退到规则基预测。
"""
import json
import os
import logging
from typing import Any, Dict, List, Optional, TypedDict

import httpx
import yaml
from langgraph.graph import StateGraph, END

from .llms.vllm_llm import VLLMOpenAIModel, DEFAULT_VLLM_CONFIG

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)


# ================================================================
# 状态定义
# ================================================================

class ReActRState(TypedDict, total=False):
    """
    LangGraph 图中传递的状态。

    - task: 任务描述
    - input: 输入的谱图数据（如 {"ms": "100.5:0.8, 150.2:1.0"}）
    - smiles_list: 候选分子 SMILES 列表
    - constrains: 分子约束条件
    - last_action: 上一步选择的 action JSON
    - last_observation: 上一步工具执行后的文本观察
    - steps: 步数计数器
    - answer: 最终答案（SMILES）
    - tool_history: 已使用的工具名列表
    - history: 对话历史（用于调试和追溯）
    """
    task: str
    input: Dict[str, Any]
    smiles_list: List[str]
    constrains: List[str]
    last_action: Dict[str, Any]
    last_observation: str
    steps: int
    answer: Optional[str]
    tool_history: List[str]
    history: List[Dict[str, Any]]


# ================================================================
# 工具函数
# ================================================================

def _read_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _extract_first_json(text: str) -> Dict[str, Any]:
    """从 LLM 输出中提取第一个有效 JSON 对象。

    优先从 <answer>...</answer> 标签中提取，然后尝试整个文本，
    最后回退到花括号扫描。
    """
    text = text.strip()

    # 优先从 <answer> 标签中提取
    if "<answer>" in text:
        after = text.split("<answer>", 1)[1]
        inner = after.split("</answer>", 1)[0] if "</answer>" in after else after
        inner = inner.strip()
        try:
            return json.loads(inner)
        except Exception:
            text = inner  # fall through to brace scan

    # 直接 JSON 解析
    try:
        return json.loads(text)
    except Exception:
        pass

    # 花括号扫描：找到第一个完整的 {...}
    start = text.find("{")
    while start != -1:
        depth = 0
        for end in range(start, len(text)):
            if text[end] == "{":
                depth += 1
            elif text[end] == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start: end + 1]
                    try:
                        return json.loads(candidate)
                    except Exception:
                        break
        start = text.find("{", start + 1)

    raise ValueError("Failed to extract JSON action from model output.")


# ================================================================
# Mock 工具函数（当 MS API 不可用时使用）
# ================================================================

def _mock_ms_predict(peaks_text: str, top_k: int = 3) -> List[str]:
    """当 MS 预测 API 不可用时的 mock 函数。

    在实际使用中，应替换为真实的 API 调用。
    这里返回一些示例 SMILES 以展示流程。
    """
    logger.warning("Using MOCK MS_PREDICT_SMILES — replace with real API for production.")
    # 模拟：根据输入峰的复杂程度返回不同的候选
    num_peaks = len([p for p in peaks_text.split(",") if ":" in p])
    if num_peaks > 10:
        return ["CCO", "CCCO", "CCCC=O"]
    else:
        return ["C1=CC=CC=C1", "C1=CC=C(C=C1)O", "CC(=O)O"]


def _mock_ms_retrieve(peaks_text: str, top_k: int = 5) -> List[str]:
    """当 MS 检索 API 不可用时的 mock 函数。"""
    logger.warning("Using MOCK MS_RETRIEVE_SIMILES — replace with real API for production.")
    return ["CCN(CC)CC", "C1CCCCC1", "C(C(=O)O)N", "C1=CNC=C1", "CC(=O)OC(C)=O"]


# ================================================================
# MS API 配置
# ================================================================

MS_API_BASE_URL = os.environ.get("MS_API_BASE_URL", "http://101.126.67.113:9000")


# ================================================================
# SpecAgent 核心类
# ================================================================

class SpecAgent:
    """
    基于 LangGraph 的 Reason-Act-Critique 循环 Agent。

    核心流程：
      Reason → Act → (Critique → Reason → ...) → END

    每个循环中：
    - Reason：LLM 分析当前状态，选择下一个工具
    - Act：执行选中的工具（MS 预测/检索/回答）
    - Critique：LLM 分析执行结果，更新候选分子和约束
    """

    def __init__(
        self,
        config_root: Optional[str] = None,
        max_steps: int = 10,
        vllm_api_base: Optional[str] = None,
        vllm_model_name: Optional[str] = None,
        use_mock_tools: bool = False,
    ):
        # ---- 加载工具和 Prompt 配置 ----
        self.tools_conf: Dict[str, Dict] = {}
        self._load_configs(config_root)

        # ---- 初始化 LLM ----
        self.llm = VLLMOpenAIModel(
            api_base=vllm_api_base,
            model_name=vllm_model_name,
        )

        # ---- 组装动作描述（注入到 Prompt 中） ----
        self.action_descriptions = self._compose_action_descriptions()

        # ---- 控制参数 ----
        self.max_steps = max_steps
        self.use_mock_tools = use_mock_tools

        # ---- 构建 LangGraph ----
        self.graph = self._build_graph()

    # ---------- 配置加载 ----------

    def _load_configs(self, config_root: Optional[str] = None) -> None:
        """加载 Prompt 模板和工具配置 YAML。"""
        base_dir = config_root or os.path.join(os.path.dirname(__file__), "conf")

        # Prompt 模板
        self.reasoning_conf = _read_yaml(os.path.join(base_dir, "prompts", "reasoning.yaml"))
        self.critique_conf = _read_yaml(os.path.join(base_dir, "prompts", "critique.yaml"))

        # 工具配置
        tools_dir = os.path.join(base_dir, "tools")
        if os.path.isdir(tools_dir):
            for fname in os.listdir(tools_dir):
                if not fname.endswith(".yaml"):
                    continue
                tool_name = fname.rsplit(".", 1)[0].lower()
                self.tools_conf[tool_name] = _read_yaml(os.path.join(tools_dir, fname))

    def _compose_action_descriptions(self) -> str:
        """将工具配置组装为描述字符串，注入 Reasoner 的 Prompt。"""
        sections: List[str] = []
        for tool_name, conf in self.tools_conf.items():
            header = f"Tool Name: {tool_name}"
            desc = conf.get("description", "").strip()
            sections.append(f"{header}\n{desc}" if desc else header)
        return "\n\n".join(sections)

    # ---------- LangGraph 节点 ----------

    def _reason(self, state: ReActRState) -> Dict[str, Any]:
        """Reason 节点：LLM 选择下一步动作。"""
        # 构建 system prompt（注入动作描述）
        system_prompt = (self.reasoning_conf.get("system", "") or "").replace(
            "{ACTION_DESCRIPTIONS}", self.action_descriptions
        )
        # 构建 user prompt（注入当前状态）
        user_template = self.reasoning_conf.get("user_template", "") or ""

        tool_history = "\n".join(state.get("tool_history", [])) or "(none)"

        user_prompt = user_template.format(
            OVERALL_GOAL=state.get("task", ""),
            SPECTRUM_INPUT=json.dumps(state.get("input", {}), ensure_ascii=False),
            SMILES_LIST=json.dumps(state.get("smiles_list", []), ensure_ascii=False),
            CONSTRAINS=json.dumps(state.get("constrains", []), ensure_ascii=False),
            ACTION=json.dumps(state.get("last_action", {}), ensure_ascii=False),
            OBSERVATION=state.get("last_observation", ""),
            TOOL_HISTORY=tool_history,
        )

        # 调用 LLM
        raw = self.llm.generate(
            query=user_prompt,
            system_instruction=system_prompt,
        )
        logger.info(f"[Reason] raw output: {raw[:200]}...")

        # 解析 JSON action
        format_valid = True
        try:
            action_json = _extract_first_json(raw)
        except Exception:
            format_valid = False
            action_json = {"tool": "SKIP", "params": {}}

        if not isinstance(action_json, dict) or "tool" not in action_json:
            raise ValueError("Reasoner did not return a valid tool JSON.")
        if "params" not in action_json or not isinstance(action_json["params"], dict):
            action_json["params"] = {}

        logger.info(f"[Reason] selected action: {action_json['tool']}")

        # 记录历史
        history: List[Dict] = list(state.get("history", []))
        history.append({
            "node": "reason",
            "system": system_prompt,
            "user": user_prompt,
            "assistant": raw,
            "format_valid": format_valid,
        })

        new_state = dict(state)
        new_state["last_action"] = action_json
        new_state["history"] = history
        return new_state

    def _act(self, state: ReActRState) -> Dict[str, Any]:
        """Act 节点：执行选中的工具。"""
        action_spec = state.get("last_action", {})
        action = (action_spec.get("tool") or "").upper()
        params = action_spec.get("params", {}) or {}

        observation = ""
        answer: Optional[str] = None

        if action == "SKIP":
            observation = "No action taken."

        elif action == "MS_PREDICT_SMILES":
            ms_data = params.get("ms_data", "")
            top_k = int(params.get("top_k", 5))

            if self.use_mock_tools:
                smiles_list = _mock_ms_predict(ms_data, top_k)
                observation = (
                    f"PREDICT from MS done. MS='{ms_data[:80]}', "
                    f"Candidates={len(smiles_list)}\nList:\n{smiles_list}"
                )
            else:
                try:
                    with httpx.Client(timeout=30) as client:
                        resp = client.post(
                            f"{MS_API_BASE_URL}/search",
                            json={
                                "mode": "generate",
                                "peaks_text": ms_data,
                                "num_samples": 10,
                                "top_k": top_k,
                            },
                        )
                        resp.raise_for_status()
                        data = resp.json()
                        results = data.get("results", [])
                        observation = (
                            f"PREDICT from MS done. MS='{ms_data[:80]}', "
                            f"Candidates={len(results)}\nList:\n{results}"
                        )
                except Exception as e:
                    observation = f"Error during MS_PREDICT_SMILES: {e}"

        elif action == "MS_RETRIEVE_SIMILES":
            ms_data = params.get("ms_data", "")
            top_k = int(params.get("top_k", 10))

            if self.use_mock_tools:
                smiles_list = _mock_ms_retrieve(ms_data, top_k)
                observation = (
                    f"RETRIEVE from MS done. MS='{ms_data[:80]}', "
                    f"Candidates={len(smiles_list)}\nList:\n{smiles_list}"
                )
            else:
                try:
                    with httpx.Client(timeout=30) as client:
                        resp = client.post(
                            f"{MS_API_BASE_URL}/search",
                            json={
                                "mode": "retrieve",
                                "peaks_text": ms_data,
                                "top_k": top_k,
                            },
                        )
                        resp.raise_for_status()
                        data = resp.json()
                        results = data.get("results", [])
                        observation = (
                            f"RETRIEVE from MS done. MS='{ms_data[:80]}', "
                            f"Candidates={len(results)}\nList:\n{results}"
                        )
                except Exception as e:
                    observation = f"Error during MS_RETRIEVE_SIMILES: {e}"

        elif action == "ANSWER":
            answer = params.get("answer", "")
            observation = f"ANSWER: {answer}"

        else:
            observation = f"Unknown tool: {action}"

        logger.info(f"[Act] {action} → {observation[:120]}...")

        new_state = dict(state)
        new_state["last_observation"] = observation
        new_state["answer"] = answer
        new_state["steps"] = int(state.get("steps", 0)) + 1
        new_state["tool_history"] = list(state.get("tool_history", [])) + [action]
        return new_state

    def _critique(self, state: ReActRState) -> Dict[str, Any]:
        """Critique 节点：LLM 分析执行结果，更新候选分子和约束。"""
        system_prompt = self.critique_conf.get("system", "") or ""
        user_template = self.critique_conf.get("user_template", "") or ""

        user_prompt = user_template.format(
            SPECTRUM_INPUT=json.dumps(state.get("input", {}), ensure_ascii=False),
            SMILES_LIST=json.dumps(state.get("smiles_list", []), ensure_ascii=False),
            CONSTRAINS=json.dumps(state.get("constrains", []), ensure_ascii=False),
            ACTION=json.dumps(state.get("last_action", {}), ensure_ascii=False),
            OBSERVATION=state.get("last_observation", ""),
        )

        raw = self.llm.generate(
            query=user_prompt,
            system_instruction=system_prompt,
        )
        logger.info(f"[Critique] raw output: {raw[:200]}...")

        # 解析 JSON 更新
        try:
            content = _extract_first_json(raw)
        except Exception:
            content = {}

        smiles_update = content.get("smiles_list", []) if isinstance(content, dict) else []
        constrains_update = content.get("constrains", []) if isinstance(content, dict) else []

        # 记录历史
        history: List[Dict] = list(state.get("history", []))
        history.append({
            "node": "critique",
            "system": system_prompt,
            "user": user_prompt,
            "assistant": raw,
            "format_valid": bool(content),
        })

        new_state = dict(state)
        new_state["history"] = history
        if content:
            new_state["smiles_list"] = smiles_update
            new_state["constrains"] = constrains_update

        return new_state

    # ---------- Graph 构建 ----------

    def _build_graph(self):
        """构建 Reason → Act → (Critique → Reason) →...→ END 图。"""
        graph = StateGraph(ReActRState)

        graph.add_node("reason", self._reason)
        graph.add_node("act", self._act)
        graph.add_node("critique", self._critique)

        graph.set_entry_point("reason")
        graph.add_edge("reason", "act")

        def _router(state: ReActRState) -> str:
            if state.get("answer") or int(state.get("steps", 0)) >= self.max_steps:
                return "end"
            return "critique"

        graph.add_conditional_edges(
            "act", _router, {"end": END, "critique": "critique"}
        )
        graph.add_edge("critique", "reason")

        return graph.compile()

    # ---------- 公共接口 ----------

    def invoke(
        self,
        task: str,
        spectra_input: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        运行 Agent。

        参数:
            task: 任务描述，如 "Predict the molecular structure from the given spectra."
            spectra_input: 谱图数据，如 {"ms": "100.5:0.8, 150.2:1.0, ..."}

        返回:
            final_state: 执行结束后的完整状态字典，包含 answer、smiles_list、history 等
        """
        initial_state: ReActRState = {
            "task": task,
            "input": spectra_input or {},
            "smiles_list": [],
            "constrains": [],
            "last_action": {},
            "last_observation": "",
            "steps": 0,
            "tool_history": [],
            "history": [],
            "answer": None,
        }

        final_state = self.graph.invoke(
            initial_state,
            config={"recursion_limit": 100},
        )
        return final_state
