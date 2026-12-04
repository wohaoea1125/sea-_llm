"""
llm_joint_planner.py
====================
    One-call LLM planner for UAV-user service priors and jammer macro attack priors.

Design:
- One LLM API call per update interval.
    - The prompt explicitly asks only for the enabled role(s):
      1) UAV-side optimizer: output UE service prior distributions for every UAV.
      2) Jammer-side attacker: output a macro attack prior over target channel, movement and power.
- Eve is intentionally NOT controlled by LLM in this version.
- Safe fallback: if LLM fails, UAV priors become uniform and jammer macro plan becomes zero.
"""

import json
import math
import os
import re
import time
from typing import Any, Dict, Optional

import numpy as np

try:
    import openai
except Exception:  # pragma: no cover
    openai = None

try:
    import httpx
except Exception:  # pragma: no cover
    httpx = None


def _json_default(obj):
    """Make numpy scalars/arrays JSON serializable."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


class UniformPriorPlanner:
    """No-LLM fallback planner with the same public API as LLMJointPlanner."""

    def __init__(self, num_users: int):
        self.num_users = int(num_users)
        self.call_count = 0
        self.success_count = 0
        self.fail_count = 0

    def generate_joint_plan(self, env_state: Dict[str, Any], num_uavs: int, max_retries: int = 3):
        self.call_count += 1
        self.success_count += 1
        return {
            "uav_priors": {
                f"uav_{i}": (np.ones(self.num_users, dtype=np.float32) / self.num_users).tolist()
                for i in range(int(num_uavs))
            },
            "jammer_plan": {
                "target_channel": 0,
                "theta": 0.0,
                "distance": 0.0,
                "power": 0.0,
            },
            "raw_reasoning": "uniform fallback planner",
        }


class LLMJointPlanner:
    """
    Joint planner using a single LLM call.

    The LLM output is validated and normalized before being returned to the environment.
    No API key is hard-coded. Use environment variables:
      - OPENAI_API_KEY, or the name passed by api_key_env
      - OPENAI_BASE_URL optionally, or pass base_url explicitly

    For local Ollama-compatible API:
      use_local_llm=True, base_url defaults to http://localhost:11434/v1.
    """

    def __init__(
        self,
        num_users: int,
        num_uavs: int,
        model: str = "gpt-4o-mini",
        use_local_llm: bool = False,
        base_url: str = "",
        api_key_env: str = "OPENAI_API_KEY",
        temperature: float = 0.2,
        max_tokens: int = 2600,
        timeout: float = 60.0,
        debug: bool = True,
        reward_weights: Optional[Dict[str, float]] = None,
        reward_version: int = 3,
        k_range: Optional[tuple] = None,
        sim_floor: float = 0.91,
        sim_target: float = 0.93,
        k_soft_high: float = 14.5,
        use_llm_uav: bool = True,
        use_llm_jammer: bool = True,
    ):
        self.num_users = int(num_users)
        self.num_uavs = int(num_uavs)
        self.model = str(model)
        self.use_local_llm = bool(use_local_llm)
        self.base_url = str(base_url or "")
        self.api_key_env = str(api_key_env or "OPENAI_API_KEY")
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.timeout = float(timeout)
        self.debug = bool(debug)
        # Fallback defaults mirror config_v17_nollm_stage4_run70.yaml. The
        # environment passes the live weights, so this dict only matters when
        # the planner is constructed standalone (tests / offline probes).
        self.reward_weights = reward_weights or {
            "W_PROCESSED": 5.0,
            "W_EDGE": 1.35,
            "W_COMPLETION": 1.0,
            "W_SEM_RATE": 0.05,
            "W_SEMANTIC": 0.8,
            "W_SECURITY": 2.21,
            "W_LOCAL_DELAY_BALANCE": 0.80,
            "W_DIVERSITY_BONUS": 0.3,
            "W_DELAY": 2.60,
            "W_FAKE_DELAY": 0.0,
            "W_SEMANTIC_FLOOR": 2.0,
            "W_SIM_GAP": 1.5,
            "W_SECURITY_LOW": 0.30,
            "W_LOW_PROCESS": 2.2,
            "W_ABS_PROCESSED_DEFICIT": 6.0,
            "W_COMPLETION_DEFICIT": 1.5,
            "W_K_LOW": 0.20,
            "W_K_HIGH": 0.50,
            "REWARD_VERSION": float(reward_version),
        }
        self.reward_version = int(
            round(float(self.reward_weights.get("REWARD_VERSION", reward_version) or reward_version)))
        self.k_range = tuple(k_range) if k_range else (1, 20)
        self.sim_floor = float(sim_floor)
        self.sim_target = float(sim_target)
        self.k_soft_high = float(
            self.reward_weights.get("uav_k_soft_high", k_soft_high) or k_soft_high)
        self.use_llm_uav = bool(use_llm_uav)
        self.use_llm_jammer = bool(use_llm_jammer)

        self.call_count = 0
        self.success_count = 0
        self.fail_count = 0
        self.last_raw_response = ""
        self.last_plan = None

        self.client = None
        self._init_client()

    @staticmethod
    def _load_env_file(path: str):
        """手动解析简单的 KEY=VALUE .env 文件，不依赖 python-dotenv。"""
        if not os.path.isfile(path):
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, value = line.split("=", 1)
                    key = key.strip()
                    value = value.strip().strip('"').strip("'")
                    if key and key not in os.environ:
                        os.environ[key] = value
        except Exception as e:
            print(f"[LLM] Failed to load env file {path}: {e}")

    def _resolve_api_key(self):
        """尝试多个来源获取 API key：指定环境变量、常见环境变量、.env 文件。"""
        # 1. 依次在若干候选位置查找 .env。源码有两层套法：
        #    <repo>/research_v11/src/llm_joint_planner.py  → 上溯两级才到仓库根，
        #    只上溯一级会落在 research_v11/ 而静默找不到 key，进而退化成
        #    uniform prior（"假 LLM 臂"）。这里把两级和三级都试一遍。
        here = os.path.dirname(os.path.abspath(__file__))
        candidates_env = [
            os.environ.get("LLM_ENV_FILE", ""),
            os.path.join(here, "..", "..", ".env"),   # <repo>/.env
            os.path.join(here, "..", ".env"),         # <research_v11>/.env
            os.path.join(os.getcwd(), ".env"),
        ]
        for candidate in candidates_env:
            if candidate and os.path.isfile(candidate):
                self._load_env_file(os.path.abspath(candidate))
                self._env_file_used = os.path.abspath(candidate)
                break

        # 2. 使用配置中指定的环境变量名
        candidates = [self.api_key_env]

        # 3. 回退到常见 API key 环境变量
        candidates.extend(["LLM_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY", "ANTHROPIC_API_KEY"])

        for env_name in candidates:
            value = os.getenv(env_name, "")
            if value and value not in ("ollama", "your-api-key-here"):
                if self.debug:
                    print(f"[LLM] Using API key from env '{env_name}'")
                return value
        return ""

    def _init_client(self):
        if openai is None:
            print("[LLM] openai package not available. Falling back to uniform priors.")
            return

        if self.use_local_llm:
            base_url = self.base_url or "http://localhost:11434/v1"
            api_key = os.getenv(self.api_key_env, "ollama")
        else:
            base_url = (self.base_url
                        or os.getenv("LLM_BASE_URL", "")
                        or os.getenv("OPENAI_BASE_URL", ""))
            api_key = self._resolve_api_key()

        if not api_key:
            searched = ", ".join([self.api_key_env, "LLM_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY", "ANTHROPIC_API_KEY", ".env"])
            print(f"[LLM] Missing API key. Searched: {searched}. Falling back to uniform priors.")
            return

        try:
            # Some compatible DashScope gateways request a TLS renegotiation
            # that the bundled OpenSSL/httpx rejects with EOF.  Keep normal
            # certificate verification as the default; an operator may opt in
            # to the narrowly scoped compatibility mode with
            # LLM_TLS_VERIFY=0.  trust_env=False also prevents an incompatible
            # system proxy from being inherited by the API client.
            tls_verify = str(os.getenv("LLM_TLS_VERIFY", "1")).strip().lower() not in (
                "0", "false", "no", "off"
            )
            http_client = None
            if httpx is not None and (not tls_verify or os.getenv("LLM_NO_PROXY", "0") == "1"):
                force_ipv4 = os.getenv("LLM_FORCE_IPV4", "0").strip().lower() in ("1", "true", "yes", "on")
                if force_ipv4:
                    transport = httpx.HTTPTransport(verify=tls_verify, local_address="0.0.0.0")
                    http_client = httpx.Client(transport=transport, trust_env=False, timeout=self.timeout)
                else:
                    http_client = httpx.Client(verify=tls_verify, trust_env=False, timeout=self.timeout)
            if self.debug:
                print(f"[LLM] TLS verify={tls_verify}, custom_httpx={http_client is not None}, "
                      f"force_ipv4={os.getenv('LLM_FORCE_IPV4', '0')}, trust_env=False")
            if base_url:
                kwargs = {"api_key": api_key, "base_url": base_url, "timeout": self.timeout}
            else:
                kwargs = {"api_key": api_key, "timeout": self.timeout}
            if http_client is not None:
                kwargs["http_client"] = http_client
            self.client = openai.OpenAI(**kwargs)
            print(f"[LLM] Joint planner initialized: model={self.model}, base_url={base_url or 'official'}")
        except Exception as e:
            print(f"[LLM] Client initialization failed: {e}")
            self.client = None

    def _fallback_plan(self) -> Dict[str, Any]:
        uniform = (np.ones(self.num_users, dtype=np.float32) / self.num_users).tolist()
        return {
            "uav_priors": {f"uav_{i}": list(uniform) for i in range(self.num_uavs)},
            "jammer_plan": {
                "target_channel": 0,
                "theta": 0.0,
                "distance": 0.0,
                "power": 0.0,
            },
            "raw_reasoning": "LLM fallback: uniform UAV priors and zero jammer plan",
        }

    def _reward_block(self) -> str:
        """Render the reward function from the LIVE weights instead of a stale copy.

        Historically this was a hard-coded 7-month-old dict, so the planner was
        optimising W_PROCESSED=6.6 / W_DELAY=1.8 / W_SECURITY=1.7 while training
        actually ran 5.0 / 2.6 / 2.21 — and it was never told about W_K_HIGH at
        all. Keep this generated.
        """
        rw = self.reward_weights or {}
        v = self.reward_version

        def g(k, d=0.0):
            try:
                return float(rw.get(k, d) or 0.0)
            except (TypeError, ValueError):
                return float(d)

        pos = [
            ("W_PROCESSED", g("W_PROCESSED"), "已处理任务量（按参考量归一后截断）"),
            ("W_EDGE", g("W_EDGE"), "边缘卸载量，乘以 quality_gate"),
            ("W_COMPLETION", g("W_COMPLETION"), "任务完成率"),
            ("W_SEMANTIC", g("W_SEMANTIC"), f"semantic_reward = W*(sim-{self.sim_target})，可正可负"),
            ("W_SECURITY", g("W_SECURITY"), "SSR 相对基准的增益（去饱和，掉 SSR 会真扣分）"),
            ("W_LOCAL_DELAY_BALANCE", g("W_LOCAL_DELAY_BALANCE"), "本地/边缘时延平衡"),
            ("W_SEM_RATE", g("W_SEM_RATE"), "语义速率（量级很小，可忽略）"),
        ]
        neg = [
            ("W_DELAY", g("W_DELAY"), "时延惩罚，越低越好"),
            ("W_SEMANTIC_FLOOR", g("W_SEMANTIC_FLOOR"),
             f"sim<{self.sim_floor} 时的下限惩罚，斜率很陡（约 "
             f"{g('W_SEMANTIC_FLOOR') / max(self.sim_target - self.sim_floor, 1e-9):.0f} 奖励/单位相似度）"),
            ("W_SIM_GAP", g("W_SIM_GAP"), "与最优 k 下可达相似度的差距惩罚"),
            ("W_SECURITY_LOW", g("W_SECURITY_LOW"), "安全不足惩罚"),
            ("W_K_LOW", g("W_K_LOW"), "语义 k 过低的惩罚"),
        ]
        if v >= 3:
            neg.append(("W_K_HIGH", g("W_K_HIGH"),
                        f"语义 k 超过 {self.k_soft_high} 后每单位惩罚（防止 k 通胀）"))
        if v < 3 and g("W_FAKE_DELAY") > 0:
            neg.append(("W_FAKE_DELAY", g("W_FAKE_DELAY"), "虚假低时延惩罚"))
        for k, label in (("W_LOW_PROCESS", "处理量过低惩罚"),
                         ("W_ABS_PROCESSED_DEFICIT", "处理量绝对不足惩罚"),
                         ("W_COMPLETION_DEFICIT", "完成率不足惩罚")):
            if g(k) > 0:
                neg.append((k, g(k), label))

        if v >= 4:
            # v4 collapses the 16-term engineering penalty into three objectives
            # plus three bounded constraints. The planner must be told the new
            # shape, otherwise it keeps advising "raise processed / raise k".
            w_ssr = g("W_V4_SSR", 1.0)
            w_thr = g("W_V4_THR", 1.0)
            w_dly = g("W_V4_DLY", 1.0)
            ssr_ref = g("uav_v4_ssr_ref_msuts", 1.0)
            dly_ref = g("uav_v4_delay_ref_s", 0.5)
            sim_floor4 = g("uav_v4_sim_floor", self.sim_floor)
            k_soft4 = g("uav_v4_k_soft_high", self.k_soft_high)
            res4 = g("uav_v4_batt_reserve_frac", 0.7)
            return "\n".join([
                f"当前训练用的奖励函数（REWARD_VERSION={v}，一集 80 步、4 架 UAV 各自独立计分）。",
                "它只有三个目标，直接加权求和；每一项先除以自己的参考值归一再乘权重：",
                f"- 语义保密速率 SSR：{w_ssr:g} × (SSR / {ssr_ref:g} msuts/s)，越高越好",
                f"- 任务处理量：{w_thr:g} × (已处理量 / 0.9 Mb)，越高越好",
                f"- 任务完成时延：{w_dly:g} × (1 − 时延 / {dly_ref:g} s)，越低越好"
                f"（时延超过 {2*dly_ref:g} s 后该项封底，不再继续恶化）",
                "另加三个有界约束罚，每项最多扣到自己的权重值，不会压过上面三项：",
                f"- 语义相似度低于 {sim_floor4:g} 时按缺口扣分（通信质量约束）",
                f"- 语义符号数 k 超过 {k_soft4:g} 时按超出量扣分",
                f"- 剩余电量低于初始值的 {res4*100:.0f}% 时按缺口扣分（能源约束；飞得越远耗电越多，"
                "所以远距离 UE 不只是链路差，还会挤占后续电量的评分）",
                "三个目标是等权的：不要再假设“处理量越多总奖励越高”。少处理一点但 SSR 更高、"
                "时延更低，净奖励可能更好。",
            ])

        lines = [f"当前训练用的奖励函数（REWARD_VERSION={v}，一集 {80} 步、4 架 UAV 各自独立计分）：", "正项："]
        lines += [f"- {k}={val:g}  {desc}" for k, val, desc in pos if val != 0]
        lines.append("惩罚项（越接近 0 越好）：")
        lines += [f"- {k}={val:g}  {desc}" for k, val, desc in neg if val != 0]
        return "\n".join(lines)

    def _system_prompt(self) -> str:
        k_lo, k_hi = self.k_range
        # v4 facts are rendered from the LIVE weights so the advice the planner
        # gives can never drift from what the environment actually scores.
        _rw = self.reward_weights or {}
        _v4 = int(self.reward_version) >= 4
        _ssr_ref = float(_rw.get("uav_v4_ssr_ref_msuts", 1.0) or 1.0)
        _dly_ref = float(_rw.get("uav_v4_delay_ref_s", 0.5) or 0.5)
        _q_ref_mb = float(_rw.get("uav_q_ref_bits", 0.90e6) or 0.90e6) / 1e6
        _sim_floor = float(_rw.get("uav_v4_sim_floor", self.sim_floor) or self.sim_floor)
        _k_soft = float(_rw.get("uav_v4_k_soft_high", self.k_soft_high) or self.k_soft_high)
        _w1 = float(_rw.get("W_V4_SSR", 1.0) or 1.0)
        _w2 = float(_rw.get("W_V4_THR", 1.0) or 1.0)
        _w3 = float(_rw.get("W_V4_DLY", 1.0) or 1.0)
        if _v4:
            _facts = "\n".join([
                "【必须记住的四个事实】",
                f"1. 奖励只有三个目标，按 w_SSR={_w1:g} / w_Q={_w2:g} / w_Delay={_w3:g} 加权。"
                "判断一个 UE 值不值得服务，看的是“链路通不通、通得多快、多久传完”，"
                "而不是把语义 k 往高里堆。",
                f"2. 语义相似度是**约束**不是目标：低于 {_sim_floor:g} 才按缺口扣分（罚值有上限），"
                "高于它不再加分。所以只要别让 sim 掉下去，不必无脑追高均值。",
                f"3. 语义 k 只有上限：超过 {_k_soft:g} 才按超出量扣分，低于它不罚。"
                "k 大则时延高、sim 高；k 小则时延低、sim 低。k 的收益主要通过 sim 体现，"
                "不要为了“语义”二字把 k 顶满。",
                f"4. 剩余电量低于初始值的 {100 * float(_rw.get('uav_v4_batt_reserve_frac', 0.2) or 0.2):.0f}% 时按缺口扣分。"
                "飞得越远耗电越多，远距离 UE 除了链路差，还会挤占后续电量的评分。",
                "5. 四架 UAV 抢同一个 UE 没有收益（重复选择会被判罚并回退），应给出差异化的偏好。",
            ])
            _pick = "\n".join([
                "【UAV 选点方法】",
                "对每架 UAV 的每个候选 UE 估一个**归一化**净收益（三项各自除以参考值，量级可比）：",
                f"  net ≈ {_w1:g}*(该链路 SSR / {_ssr_ref:g} msuts/s)"
                f" + {_w2:g}*(可处理量 / {_q_ref_mb:g} Mb)"
                f" + {_w3:g}*(1 − 时延 / {_dly_ref:g} s)",
                "        再减去：相似度缺口罚、k 超限罚、电量缺口罚。",
                "时延随距离增长、sim 随距离与遮挡下降、干扰机越近越危险。优先给 net 明显为正的 UE 高概率，",
                "把概率尽可能集中到 2~4 个 UE 上（不要摊平到 25 个），但对第二、第三候选也要留可观概率——",
                "因为如果本 UAV 的首选已被别的 UAV 占用，下层会屏蔽它并改用你的次选。",
            ])
        else:
            _facts = "\n".join([
                "【必须记住的四个事实】",
                f"1. sim<{self.sim_floor} 会触发最重的惩罚；sim 达到 {self.sim_target} 之后 quality_gate 就封顶，"
                "再高不再加分。所以目标是“把失败的链路救回来”，不是无脑追高均值。",
                f"2. 语义 k 的可用区间 [{k_lo},{k_hi}]，环境最优约 {self.k_soft_high:g}。"
                "k 过高会被 W_K_HIGH 罚、过低会被 W_K_LOW 罚。",
                "3. 被遮挡、距离远、或靠近干扰机的 UE，一旦传输失败 sim 会从 0.98 掉到 0.5 左右，"
                "单步净奖励可能直接转负——这类 UE 要显著压低概率。",
                "4. 四架 UAV 抢同一个 UE 没有收益（重复选择会被判罚并回退），应给出差异化的偏好。",
            ])
            _pick = "\n".join([
                "【UAV 选点方法】",
                "对每架 UAV 的每个候选 UE 在心里估一个粗略净收益：",
                f"  net ≈ {self.reward_weights.get('W_PROCESSED', 5.0):g}*task"
                f" + {self.reward_weights.get('W_SEMANTIC', 0.8):g}*(sim-{self.sim_target})",
                f"        + 安全增益 − {self.reward_weights.get('W_DELAY', 2.6):g}*时延 − 下限惩罚风险",
                "时延随距离增长、sim 随距离与遮挡下降、干扰机越近越危险。优先给 net 明显为正的 UE 高概率，",
                "把概率尽可能集中到 2~4 个 UE 上（不要摊平到 25 个），但对第二、第三候选也要留可观概率——",
                "因为如果本 UAV 的首选已被别的 UAV 占用，下层会屏蔽它并改用你的次选。",
            ])
        roles = []
        if self.use_llm_uav:
            roles.append(
                f"A.【UAV 优化者】为每架 UAV 给出它服务 {self.num_users} 个 UE 的先验概率分布。"
            )
        if self.use_llm_jammer:
            roles.append(
                "B.【干扰机攻击者】给干扰机一个宏观攻击计划（攻击哪个 UAV 子信道、朝哪移动、移动多远、用多大功率）。"
            )
        role_text = "\n".join(roles)
        output_fields = []
        if self.use_llm_uav:
            output_fields.append(
                f'  "uav_priors": {{"uav_0": [{self.num_users} 个非负浮点数，和为 1], "uav_1": [...], ...}}'
            )
        if self.use_llm_jammer:
            output_fields.append(
                f'  "jammer_plan": {{"target_channel": 0~{max(self.num_uavs - 1, 0)} 的整数,\n'
                f'                   "theta": 0~{2 * math.pi:.6f} 的弧度, "distance": 0~1, "power": 0~1}}'
            )
        output_fields.append('  "uav_reasoning": "≤80字，说明 UAV 侧依据"')
        if self.use_llm_jammer:
            output_fields.append('  "jammer_reasoning": "≤60字，说明攻击依据"')
        output_schema = "\n".join(output_fields)
        jammer_method = "" if not self.use_llm_jammer else f"""
【Jammer 计划方法】
- target_channel：优先打“价值高但链路脆弱”的 UAV 子信道（服务长距/被遮挡 UE、离干扰机近、当前未被压制）。
- theta：朝目标 UAV 或目标链路方向；distance：0=不动，1=最大步长，通常 0.3~0.8。
- power：0=不干扰，1=满功率。强压制可用 0.75~1.0，但长期满功率收益递减。
"""
        uav_method = "" if not self.use_llm_uav else """
【UAV 输出要求】
- 先验只表达 UE 选择偏好，逐时隙的连续动作（飞行、卸载、k）由 MAPPO 决定。
- 不要把概率平均摊到 25 个 UE；给高净收益候选集中概率，同时保留次选，避免多 UAV 冲突。
"""
        return f"""
你是"海陆域无人机辅助移动边缘计算 + 语义通信 + 恶意干扰"场景的低频宏观规划器。
每次先验更新调用你一次；本实验当前启用的角色如下：
{role_text}
A 与 B（若同时启用）是两个对立角色，不要把它们当成合作方。Eve 不受你控制，不要输出 Eve 策略。
你只给宏观先验，逐时隙的精细动作由下层 DRL 决定。

{self._reward_block()}

{_facts}

{_pick}
{uav_method}
{jammer_method}

【输出格式】只输出严格 JSON：不要 markdown 代码块、不要解释文字、不要注释、不要尾随逗号。
{{
{output_schema}
}}
{"必须给出 uav_0 到 uav_" + str(self.num_uavs - 1) + " 共 " + str(self.num_uavs) + " 个数组，每个长度 " + str(self.num_users) + "。" if self.use_llm_uav else "本轮不启用 UAV 先验时不要输出 uav_priors。"}
""".strip()

    def _user_prompt(self, env_state: Dict[str, Any]) -> str:
        state_text = json.dumps(env_state, ensure_ascii=False, default=_json_default)
        return f"""
当前 episode 的仿真状态：

{state_text}

请基于该全局状态输出一次宏观计划，严格按 system prompt 的 JSON 格式，不要任何额外文字。
{"uav_priors 共 " + str(self.num_uavs) + " 个数组、每个 " + str(self.num_users) + " 个非负数且和为 1。" if self.use_llm_uav else "本轮只需输出启用角色的字段。"}
""".strip()

    def _parse_json_from_text(self, text: str) -> Optional[Dict[str, Any]]:
        if not text:
            return None
        self.last_raw_response = text

        # First try fenced JSON; then raw object extraction.
        match = re.search(r"```json\s*(\{[\s\S]*?\})\s*```", text, re.DOTALL)
        if match:
            js = match.group(1)
        else:
            start = text.find("{")
            end = text.rfind("}")
            if start < 0 or end <= start:
                return None
            js = text[start:end + 1]

        # Remove comments and trailing commas defensively.
        js = re.sub(r"//.*", "", js)
        js = re.sub(r"/\*[\s\S]*?\*/", "", js)
        js = re.sub(r",\s*([\]}])", r"\1", js)

        try:
            return json.loads(js)
        except json.JSONDecodeError as e:
            print(f"[LLM] JSON parse failed: {e}")
            if self.debug:
                print("[LLM] Raw response head:", text[:800])
            return None

    def _normalize_prior(self, arr: Any) -> np.ndarray:
        uniform = np.ones(self.num_users, dtype=np.float32) / self.num_users
        try:
            p = np.asarray(arr, dtype=np.float32).reshape(-1)
        except Exception:
            return uniform
        if p.size != self.num_users:
            return uniform
        p = np.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0)
        p = np.maximum(p, 0.0)
        s = float(np.sum(p))
        if s <= 1e-8:
            return uniform
        return p / s

    def _validate_plan(self, parsed: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        if not isinstance(parsed, dict):
            return self._fallback_plan()

        raw_priors = parsed.get("uav_priors", {})
        uav_priors = {}

        # Accept either dict {"uav_0": [...]} or list [[...], ...].
        if isinstance(raw_priors, list):
            for i in range(self.num_uavs):
                arr = raw_priors[i] if i < len(raw_priors) else None
                uav_priors[f"uav_{i}"] = self._normalize_prior(arr).tolist()
        elif isinstance(raw_priors, dict):
            for i in range(self.num_uavs):
                key = f"uav_{i}"
                arr = raw_priors.get(key, raw_priors.get(str(i), None))
                uav_priors[key] = self._normalize_prior(arr).tolist()
        else:
            uniform = (np.ones(self.num_users, dtype=np.float32) / self.num_users).tolist()
            uav_priors = {f"uav_{i}": list(uniform) for i in range(self.num_uavs)}

        jp = parsed.get("jammer_plan", {})
        if not isinstance(jp, dict):
            jp = {}

        theta = jp.get("theta", jp.get("angle", 0.0))
        distance = jp.get("distance", jp.get("move_distance", 0.0))
        power = jp.get("power", jp.get("power_ratio", 0.0))
        target_channel = jp.get("target_channel", jp.get("channel", 0))

        try:
            theta = float(theta) % (2.0 * math.pi)
        except Exception:
            theta = 0.0
        try:
            distance = float(np.clip(float(distance), 0.0, 1.0))
        except Exception:
            distance = 0.0
        try:
            power = float(np.clip(float(power), 0.0, 1.0))
        except Exception:
            power = 0.0
        try:
            target_channel = int(np.clip(int(target_channel), 0, max(self.num_uavs - 1, 0)))
        except Exception:
            target_channel = 0

        plan = {
            "uav_priors": uav_priors,
            "jammer_plan": {
                "target_channel": target_channel,
                "theta": theta,
                "angle": theta,
                "distance": distance,
                "power": power,
                "power_ratio": power,
            },
            "uav_reasoning": str(parsed.get("uav_reasoning", ""))[:500],
            "jammer_reasoning": str(parsed.get("jammer_reasoning", ""))[:500],
            "raw_reasoning": {
                "uav": str(parsed.get("uav_reasoning", ""))[:500],
                "jammer": str(parsed.get("jammer_reasoning", ""))[:500],
            },
        }
        return plan

    def generate_joint_plan(self, env_state: Dict[str, Any], num_uavs: int, max_retries: int = 3) -> Dict[str, Any]:
        self.call_count += 1

        if self.client is None:
            self.fail_count += 1
            return self._fallback_plan()

        messages = [
            {"role": "system", "content": self._system_prompt()},
            {"role": "user", "content": self._user_prompt(env_state)},
        ]

        last_error = None
        for attempt in range(int(max_retries)):
            try:
                if self.debug:
                    print(f"[LLM] joint planning call {self.call_count}, attempt {attempt + 1}/{max_retries}")
                completion = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                text = completion.choices[0].message.content
                parsed = self._parse_json_from_text(text)
                if not isinstance(parsed, dict) or "uav_priors" not in parsed:
                    # Empty / truncated / malformed content. This used to be
                    # counted as a success because the HTTP call itself succeeded,
                    # which is exactly how run45's 94% empty responses stayed
                    # invisible. Never count it again.
                    fin = getattr(completion.choices[0], "finish_reason", "?")
                    print(f"[LLM] response has no usable JSON (finish_reason={fin}, "
                          f"len={len(text or '')}). attempt {attempt + 1}/{max_retries}")
                    last_error = f"empty/unparsable content (finish={fin})"
                    if attempt < int(max_retries) - 1:
                        time.sleep(2 ** attempt)
                    continue
                self.empty_content_count = getattr(self, "empty_content_count", 0)
                plan = self._validate_plan(parsed)
                self.success_count += 1
                self.last_plan = plan
                if self.debug:
                    jp = plan["jammer_plan"]
                    print(
                        f"[LLM] success. jammer target_ch={jp['target_channel']}, "
                        f"power={jp['power']:.2f}, distance={jp['distance']:.2f}"
                    )
                    if plan.get("uav_reasoning"):
                        print(f"[LLM-UAV] {plan['uav_reasoning']}")
                    if plan.get("jammer_reasoning"):
                        print(f"[LLM-JAM] {plan['jammer_reasoning']}")
                return plan
            except Exception as e:
                last_error = e
                cause = getattr(e, "__cause__", None)
                detail = f"; cause={cause!r}" if cause is not None else ""
                print(f"[LLM] planning failed on attempt {attempt + 1}: {e}{detail}")
                if attempt < int(max_retries) - 1:
                    time.sleep(2 ** attempt)

        self.fail_count += 1
        print(f"[LLM] all retries failed, fallback used. last_error={last_error}")
        return self._fallback_plan()
