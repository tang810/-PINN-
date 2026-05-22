# AI4PDE_CN/src/team_config.py
# -*- coding: utf-8 -*-
import os
import re
import sys
import asyncio
import subprocess
import tempfile
import io
import base64
import json
import requests
import logging
import traceback
import base64
from typing import List, Dict, Tuple, Optional
from sentence_transformers import CrossEncoder
import numpy as np
from fastapi.concurrency import run_in_threadpool
import uuid
from alpha.team import Team
from alpha.roles import Role
from alpha.logs import logger
from alpha.schema import Message
from alpha.actions import Action, UserRequirement
import mimetypes
from src.llm_utils import SeLLM
from src.llm_utils import load_config
from pydantic import PrivateAttr
import asyncio
from dotenv import load_dotenv
from typing import Union,  Any
import datetime
from fastapi import FastAPI, WebSocket, HTTPException, WebSocketDisconnect, File, UploadFile, Form
import asyncio, json, sys
from starlette.websockets import WebSocketDisconnect

load_dotenv()
today = datetime.datetime.now().strftime("%Y%m%d")
logger.configure(handlers=[
    {"sink": sys.stdout, "level": "INFO"},
    {"sink": f"logs/{today}.txt", "level": "INFO", "enqueue": True}
])
from alpha.schema import Message
# from src.oss_utils import download_to_file, oss_upload_by_path, get_image_url
from src.storage_utils import oss_upload, download_to_file, get_image_url,get_storage_client

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:10240"

# 读取环境变量
server_base = os.getenv('server_base')
config = load_config("config/config.yaml")
backend_url = config["BACKEND_URL"]
source_path = config['SOURCE_CODE_PATH']

minio_addr = "http://36.103.203.113:2300"
# https_vip_addr = "http://36.103.203.113:2300"
https_vip_addr = "https://www.science42.tech"

base_dir = '/data/AI4PDE_CN/src'
########################################
# 工具函数
########################################

# 修改正则，提取所有 python 代码块
CODE_BLOCK_PATTERN = re.compile(
    r"```python(.*?)```",
    re.DOTALL | re.IGNORECASE
)


########################################
# Jupyter Kernel 函数模块
def extract_all_python_codes(text: str) -> list:
    """从文本中提取所有 ```python ... ``` 代码块"""
    return [code.strip() for code in CODE_BLOCK_PATTERN.findall(text)]

# === 子进程执行 Python 代码（单文件版） ===
import asyncio, sys, os, tempfile, uuid, time, pathlib, contextlib
from typing import Optional, Callable, Tuple, List, Dict
try:
    import resource  # POSIX only
except ImportError:
    resource = None

def _tc_snapshot(dirpath: str) -> Dict[str, float]:
    p = pathlib.Path(dirpath)
    return {str(f): f.stat().st_mtime for f in p.rglob("*") if f.is_file()}

def _tc_delta_files(before: Dict[str, float], after: Dict[str, float]) -> List[str]:
    return [p for p, m in after.items() if p not in before or after[p] != before[p]]

async def run_code(  # 与你原有签名保持一致
    code: str,
    user_name: str,
    *,
    websocket=None,                             # 传入则边跑边推送日志
    on_stdout: Optional[Callable[[str], None]] = None,
    on_stderr: Optional[Callable[[str], None]] = None,
    timeout: Optional[float] = None,            # ✅ None = 不限时
    mem_limit_mb: Optional[int] = None,         # ✅ None = 不限地址空间
    cpu_time_sec: Optional[int] = None,         # ✅ None = 不限 CPU 时间
    workdir: Optional[str] = None,
    extra_env: Optional[Dict[str, str]] = None,
) -> Tuple[str, str, List[str]]:
    """
    以独立子进程执行整段 Python 代码，实时读取 stdout/stderr。
    返回: (stdout_text, stderr_text, outputs_files)
    """
    base_tmp = workdir or os.path.join(tempfile.gettempdir(), "ai4pde_exec", user_name)
    os.makedirs(base_tmp, exist_ok=True)
    script_path = os.path.join(base_tmp, f"{int(time.time())}_{uuid.uuid4().hex}.py")
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(code)

    before = _tc_snapshot(base_tmp)

    # 资源限制：全部关闭（不限）
    preexec_fn = None
    if resource is not None and os.name == "posix":
        def _set_limits():
            # 不设置 RLIMIT_AS / RLIMIT_CPU；仅禁止 core dump
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        preexec_fn = _set_limits

    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)

    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-u", script_path,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=base_tmp, env=env,
        preexec_fn=preexec_fn if os.name == "posix" else None,
    )

    stdout_chunks: List[str] = []
    stderr_chunks: List[str] = []

    async def _pump(reader, is_err=False):
        while True:
            line = await reader.readline()
            if not line:
                break
            text = line.decode("utf-8", errors="replace")
            (stderr_chunks if is_err else stdout_chunks).append(text)
            if is_err:
                if on_stderr: on_stderr(text)
                if websocket: await websocket.send_text(text)
            else:
                if on_stdout: on_stdout(text)
                if websocket: await websocket.send_text(text)

    pump_out = asyncio.create_task(_pump(proc.stdout, is_err=False))
    pump_err = asyncio.create_task(_pump(proc.stderr, is_err=True))

    # ✅ 不限时：不包 wait_for
    await asyncio.gather(pump_out, pump_err)
    await proc.wait()

    after = _tc_snapshot(base_tmp)
    new_files = _tc_delta_files(before, after)

    return "".join(stdout_chunks), "".join(stderr_chunks), new_files

########################################
# new CodeRetriever
import os
import json
from typing import List, Dict, Any
from alpha.logs import logger   # 你现有的日志工具

import os
import json
from typing import List, Dict, Any
from alpha.logs import logger

class CodeRetriever:
    """
    负责加载项目结构信息，并支持项目级检索
    """

    def __init__(self, 
                 json_file_path: str = "./tools/ai4pde_structure.json",
                 reranker_model_path: str = "/mnt/sdb/bge/bge-reranker-large",
                 score_threshold: float = 0.9):
        
        self.json_file_path = json_file_path
        self.reranker_model_path = reranker_model_path
        self.score_threshold = score_threshold

        # 项目存储
        self.projects: List[Dict[str, Any]] = []
        
        #建立索引
        self.path_desc_cache: Dict[str, str] = {}          # 全局: "PINN4Science/.../xxx" -> description
        self._project_desc_indexed: Dict[int, bool] = {}   # 每个 project_idx 是否已建立索引
        # 1. 加载所有项目
        self._load_projects()

        # 2. 初始化 reranker
        try:
            self.reranker = CrossEncoder(self.reranker_model_path)
            logger.info(f"[CodeRetriever] 成功加载 reranker: {self.reranker_model_path}")
        except Exception as e:
            logger.exception(f"[CodeRetriever] reranker 加载失败: {str(e)}")
            self.reranker = None
    
    #初始化所有的项目
    def _load_projects(self) -> None:
        """读取 JSON，提取所有项目（固定在第 2 层）"""
        if not os.path.exists(self.json_file_path):
            logger.error(f"[CodeRetriever] JSON 文件不存在: {self.json_file_path}")
            return

        try:
            with open(self.json_file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            self._json_root = data
            projects = []

            # 遍历第一层（领域）
            for domain in data.get("modules", []):
                domain_name = domain.get("name", "")
                domain_path = domain.get("path", "")
                domain_desc = domain.get("description", "")

                # 遍历第二层（项目）
                for proj in domain.get("submodules", []):
                    projects.append({
                        "domain": domain_name,
                        "name": proj.get("name", ""),
                        "path": proj.get("path", ""),
                        "description": proj.get("description", ""),
                    })

            self.projects = projects
            logger.info(f"[CodeRetriever] 已加载项目数量: {len(self.projects)}")
            # 打印所有项目名称
            # for proj in self.projects:
            #     print(f"[Project] {proj['domain']} / {proj['name']}")
        except Exception as e:
            logger.exception(f"[CodeRetriever] 加载 JSON 出错: {e}")

    #根据用户的问题匹配项目
    def find_matching_project(self, query: str):
        """
        使用 CrossEncoder 在所有已加载项目上打分，返回最匹配的项目、分数和索引
        返回: (project_dict or None, score: float, best_idx: int or None)
        """
        if not self.projects:
            logger.warning("[find_matching_project] 项目列表为空")
            return None, 0.0, None

        if self.reranker is None:
            logger.error("[find_matching_project] reranker 未初始化")
            return None, 0.0, None

        if not isinstance(query, str):
            query = str(query)

        texts = [
            f"{p.get('domain','')} | {p.get('name','')} | {p.get('description','')}"
            for p in self.projects
        ]
        pairs = [[query, t[:600]] for t in texts]

        try:
            scores = self.reranker.predict(pairs)
            best_idx = int(np.argmax(scores))
            best_proj = self.projects[best_idx]
            best_score = float(scores[best_idx])
            logger.info(
                f"[find_matching_project] Top1: {best_proj.get('domain','')}/{best_proj.get('name','')} "
                f"| score={best_score:.4f} | idx={best_idx}"
            )
            return best_proj, best_score, best_idx
        except Exception as e:
            logger.exception(f"[find_matching_project] reranker 评分异常: {e}")
            return None, 0.0, None

    #定位项目节点
    def _find_project_node_by_path(self, project_path: str):
        """
        只在第二层（domain.submodules）查找项目节点，不向下递归到 files 或更深层。
        project_path 形如: "PINN4Science/<domain>/<project>"
        """
        root = getattr(self, "_json_root", None)
        if not root:
            logger.warning("[_find_project_node_by_path] JSON 根未缓存 (_json_root 为空)")
            return None

        for domain in root.get("modules", []):                 # 第一层：领域
            for proj in domain.get("submodules", []) or []:    # 第二层：项目
                if proj.get("path") == project_path:
                    return proj
        return None

    #根据匹配到的Project，获取项目的信息
    def get_project_item(self, project_idx: int, item_type: str) -> str | None:
        """
        根据项目索引和类型，返回 JSON 中的相对路径（或相对目录）。
        item_type ∈ {"readme", "src", "results", "data", "model", "main"}
        """
        if project_idx is None or project_idx < 0 or project_idx >= len(self.projects):
            logger.warning(f"[get_project_item] 无效的项目索引: {project_idx}")
            return None

        proj = self.projects[project_idx]
        proj_path = proj["path"]  # 形如 PINN4Science/<domain>/<project>

        # 项目节点（仅在第二层查找）
        found_node = self._find_project_node_by_path(proj_path)
        if not found_node:
            logger.warning(f"[get_project_item] 未找到项目节点: {proj_path}")
            return None

        # 典型子目录：直接返回 "<proj_path>/<name>"，是否真实存在由上层决定
        if item_type in {"src", "results", "data", "model"}:
            # JSON 里判断是否存在同名子模块（小写匹配）
            submods = { (sm.get("name") or "").lower(): sm for sm in (found_node.get("submodules") or []) }
            if item_type in submods:
                return f"{proj_path}/{item_type}"
            else:
                return None

        # README：匹配任意大小写的 .md 文件
        if item_type == "readme":
            for f in (found_node.get("files") or []):
                name = (f.get("name") or "")
                if name.lower().endswith(".md"):
                    return f.get("path")
            return None

        # 主控：匹配 *_main.py 或 main.py（大小写不敏感）
        if item_type == "main":
            for f in (found_node.get("files") or []):
                name = (f.get("name") or "").lower()
                if name.endswith("_main.py") or name.endswith("main.py"):
                    return f.get("path")
            return None

        logger.warning(f"[get_project_item] 未知 item_type: {item_type}")
        return None


    #更新特定项目的描述索引缓存
    def _index_project_descriptions(self, project_idx: int) -> None:
        """为指定项目建立 path->description 映射（只做一次）"""
        if project_idx is None or project_idx < 0 or project_idx >= len(self.projects):
            logger.warning(f"[_index_project_descriptions] 无效项目索引: {project_idx}")
            return
        if self._project_desc_indexed.get(project_idx):
            return

        try:
            # 找到该项目在 JSON 中的第二层节点
            proj = self.projects[project_idx]

            target_path = proj["path"]  # "PINN4Science/<domain>/<project>"
            found_node = self._find_project_node_by_path(target_path)
            if not found_node:
                logger.warning(f"[_index_project_descriptions] 未在第二层找到项目节点: {target_path}")
                self._project_desc_indexed[project_idx] = True
                return

            # 这里再递归收集该“项目节点”下的所有 submodules/files 的 path->description
            def ingest(node):
                p = node.get("path")
                d = node.get("description", "")
                if p is not None and d is not None:
                    self.path_desc_cache[p] = d
                for f in (node.get("files") or []):
                    fp, fd = f.get("path"), f.get("description", "")
                    if fp:
                        self.path_desc_cache[fp] = fd
                for sm in (node.get("submodules") or []):
                    ingest(sm)

            ingest(found_node)
            self._project_desc_indexed[project_idx] = True

            logger.info(f"[_index_project_descriptions] 已索引项目 {proj['domain']}/{proj['name']} 的描述条目 "
                        f"{sum(1 for k in self.path_desc_cache if k.startswith(target_path))} 个")
            
            print(f"[_index_project_descriptions-Print] 已索引项目 {proj['domain']}/{proj['name']} 的描述条目 "
                    f"{sum(1 for k in self.path_desc_cache if k.startswith(target_path))} 个")
        except Exception as e:
            logger.exception(f"[_index_project_descriptions] 索引失败: {e}")
            self._project_desc_indexed[project_idx] = True  # 避免死循环

    #获取项目文件中的描述信息
    def get_item_description(self, project_idx: int, file_path: str) -> str:
        """
        根据 project_idx + 相对路径（PINN4Science/...）返回 JSON 中的 description。
        约定：file_path 必为 get_project_item 返回的相对路径；无需再做归一化。
        """
        if project_idx is None or project_idx < 0 or project_idx >= len(self.projects):
            logger.warning(f"[get_item_description] 非法 project_idx: {project_idx}")
            print(f"[get_item_description-Print] 非法 project_idx: {project_idx}")
            return ""

        # 确保该项目已建立 path->desc 索引（按项目懒加载）
        self._index_project_descriptions(project_idx)

        # 直接查缓存
        return self.path_desc_cache.get(file_path, "")



########################################
# Coding Action 模块
# - 功能：根据用户输入生成可运行的代码、选择模型脚本、执行与反馈运行结果
# - 支持 reranker 和 fallback 模式选择主程序入口
# - 执行模式支持 quick/train，数据支持 simul/load
########################################

class Coding(Action):
    # 智能体名称
    name: str = "AI4PDE"
    # 智能体简要描述
    desc: str = "基于AI算法的方程正向求解以及逆向计算"

    _code_retriever: CodeRetriever = PrivateAttr(default = None)
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    FALLBACK_STAGE1_PROMPT:str = """
        你是 AI4PDE 科研智能体，专注于基于物理建模与神经网络的偏微分方程求解。
        当前未匹配到现有案例。请基于[用户指令]与（若有）候选参考，输出科研风格方案，仅到 Step 4，**不要给出任何代码**。

        [候选参考信息]
        {ref_context}

        [输出要求]
        - 使用 Markdown、科研报告风格；所有公式用 $$...$$。
        - 仅输出以下部分（严禁出现 Step 5/6）：
        ## Step 1. 问题定义与建模目标
        ## Step 2. 控制方程与变量设定
        ## Step 3. 边界条件与物理约束
        ## Step 4. 建模策略与实现方法（PINN 或其他方法）
        - 鼓励在 Step 2/3 给出关键符号清单、物性/常数、变量/域范围、典型边界/初值表达式与解释。
        - 允许最小必要假设，并显式标注假设，不得臆造精确数值。
        - 若存在多种可选策略（如 PINN/gPINN/SPINN/常规数值），可列成对比要点（不写实现代码）。

        [用户指令]
        「{instruction}」
        """
    
    FALLBACK_STAGE2_PROMPT: str = """
        你是 AI4PDE 科研智能体。以下是**已确认的实现参数**与**上文技术脉络**。
        请基于这些内容，输出科研报告风格的 Step 5 与 Step 6，
        包括「文字说明 + 可独立运行的 Python 代码」两部分。

        [已确认参数]
        {confirmed_params_block}

        [上文技术脉络摘要（避免复述）]
        {stage1_brief}

        [输出要求]
        - 输出格式固定为两个章节：
        ## Step 5. 实现与训练（PyTorch）
        - 先给出**文字说明**（说明数据准备、网络结构、损失拆分逻辑、训练流程、关键超参数与停止条件）。
        - 随后给出**完整代码块**（```python```）。
        - 训练过程每 10% 进度打印一次，使用 `flush=True`。
        - 记得import torch.nn 模块
        - 训练结束或中断时，仅输出采样的 10 个 loss：
            ```python
            print("LOSSES_DUMP:", sampled_losses, flush=True)
            ```

        ## Step 6. 可视化与评估
        - 先给出**文字说明**（解释可视化内容、误差指标、评估思路）。
        - 随后给出**最小可运行代码块**（```python```）。
        - 误差曲线、场变量切片或动画示例必须存储到系统注入目录：
            ```python
            import os, matplotlib; matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            VIZ_DIR = os.environ.get("AI4PDE_VIZ_DIR", "viz")
            os.makedirs(VIZ_DIR, exist_ok=True)
            # 示例：
            plt.figure(figsize=(10,6)); ...
            out_path = os.path.join(VIZ_DIR, "step6_plot_01.png")
            plt.savefig(out_path, dpi=160, bbox_inches='tight'); plt.close()
            print("IMAGE_DUMP:", os.path.abspath(out_path), flush=True)
            ```
        - 不要打印保存路径；所有图文件命名为 `step6_*`。

        [其他约束]
        - 所有公式用 $$...$$。
        - 严禁输出 Step 1–4。
        - 所有实现细节必须完全服从 [已确认参数]。
        - 符号变量命名规则：
        - α → alpha，β → beta，λ → lambda_，μ → mu，ν → nu，ρ → rho，σ → sigma，θ → theta，ω → omega。
        - 输出必须包含科研风格说明 + Python 代码两部分（缺一不可）。

        [用户指令]
        「{instruction}」
        """

    ERROR_PROMPT_TEMPLATE: str = """
        以下科研任务生成的 Python 代码在执行时失败，请分析并修复。

        [修复要求]
        - 保持科研建模与方程求解逻辑不变；
        - 修复运行时或语法错误；
        - 输出仅包含修正后的完整代码，必须用 ```python ... ``` 包裹；
        - 不要添加解释说明或额外文字。
        - 输出不需要 ```markdown``` 代码块标记，直接输出内容。
        [完整上下文回答]（供参考，不要逐字照搬）
        {full_response}

        [出错代码片段]
        ```python
        {code_snippet}
        ```
        [错误信息]
        {error_info}
        """

    ########################################
    #做Check-point功能所需的函数


    async def check_point(
        self,
        websocket,
        type_: str,
        taskid: str,
        parameters: dict,
        message: str,
        send_timeout: float = 5.0,   # ⚠️ 建议 ≥ 5s，避免 600ms 过短
        recv_timeout: float | None = None,  # None 表示无限等待；也可以给比如 600.0
    ) -> Tuple[bool, dict]:
        """
        向前端发送一个 checkpoint 请求，并阻塞等待同一条 WebSocket 上的 checkpoint.reply。
        返回 (approved: bool, params: dict)。如果超时或断开，返回 (False, {}).
        """

        payload = {
            "type": type_,          # 如 "fallback_request"
            "taskid": taskid,
            "parameters": parameters,
            "message": message,
        }

        # 1) 发送（仅对发送阶段限时）
        try:
            await asyncio.wait_for(websocket.send_json(payload), timeout=send_timeout)
            print(f"[check_point] ✅ 已发送 {type_} 至前端 (taskid={taskid})")
        except asyncio.TimeoutError:
            print(f"[check_point] ❌ 发送超时（>{send_timeout:.1f}s），终止。")
            return False, {}
        except WebSocketDisconnect:
            print("[check_point] ❌ 客户端断开（发送阶段）")
            return False, {}

        print("[check_point] ⏳ 等待 checkpoint.reply ...")

        # 2) 接收（可无限等待，或设置较大的超时）
        async def _recv_one():
            while True:
                data = await websocket.receive_json()
                print("[WS-Debug] 收到:", data)

                # 类型过滤
                if data.get("type") != "checkpoint.reply":
                    print(f"[check_point] ⚠️ 跳过非 checkpoint.reply: {data.get('type')}")
                    continue

                # taskid 过滤（很重要，避免串话）
                if data.get("taskid") != taskid:
                    print(f"[check_point] ⚠️ taskid 不匹配，收到 {data.get('taskid')}，期望 {taskid}")
                    continue

                approved = bool(data.get("approved", False))
                params = data.get("params", {}) or {}
                return approved, params

        try:
            if recv_timeout is None:
                approved, params = await _recv_one()
            else:
                approved, params = await asyncio.wait_for(_recv_one(), timeout=recv_timeout)

            print(f"[check_point] ✅ 收到: approved={approved}, params={params}")
            return approved, params

        except asyncio.TimeoutError:
            print(f"[check_point] ❌ 等待前端确认超时（>{recv_timeout:.1f}s）")
            return False, {}
        except WebSocketDisconnect:
            print("[check_point] ❌ 客户端断开（接收阶段）")
            return False, {}
        except Exception:
            etype, evalue, _ = sys.exc_info()
            print(f"[check_point] ❌ 异常: {etype.__name__}: {evalue}")
            return False, {}


    # ========================
    # ⛔ fallback 辅助函数
    # ========================

    async def summarize_with_llm(self, llm, content: str, role: str) -> str:
        """
        调用 LLM 对指定内容做科研风格提炼
        - role 用于提示 LLM 输出哪个方面的总结
        - 返回一段字符串，不发 websocket
        """
        if not content.strip():
            return ""

        prompt = f"""
            你是科研助手。请基于以下资料，提炼和 {role} 相关的关键信息。
            [输出要求]
            - 学术化、克制，不超过300字；
            - 允许公式，但不要照搬原文，必须总结；
            - 不要出现文件/路径/项目痕迹；
            - 仅返回一段简短文本。
            [资料]
            {content[:2000]}
            """
        # 构造消息并请求 LLM
        messages = [llm._default_system_msg(), llm._user_msg(prompt)]
        out_text = await llm.acompletion_text(messages, temperature=0.2, timeout=8)
            # ✅ 保证 out_text 是 str
        if out_text is None:
            return ""

        # 如果是异步流或协程，则收集成字符串
        if hasattr(out_text, "__aiter__"):
            chunks = []
            async for chunk in out_text:
                if isinstance(chunk, dict):
                    chunks.append(
                        chunk.get("content") or chunk.get("delta") or chunk.get("text") or ""
                    )
                else:
                    chunks.append(str(chunk))
            out_text = "".join(chunks)
        elif asyncio.iscoroutine(out_text):
            out_text = await out_text
        elif isinstance(out_text, dict):
            # 有的 SDK 直接返回字典 {text: "..."}
            out_text = out_text.get("text") or out_text.get("content") or str(out_text)

        return str(out_text).strip()

    async def build_reference_context(self, llm, project_idx: int) -> str:
        """
        构建 fallback 用的参考上下文：
        - README context
        - src 结构 context
        - 核心代码 context
        返回拼接后的字符串
        """
        retriever = self._get_code_retriever()
        proj = retriever.projects[project_idx] if (0 <= project_idx < len(retriever.projects)) else {}

        # 1) README 内容
        readme_content = ""
        readme_path = self.get_project_item(project_idx, "readme")
        if readme_path and os.path.exists(readme_path):
            with open(readme_path, "r", encoding="utf-8") as f:
                readme_content = f.read()
        else:
            readme_content = proj.get("description", "")

        readme_summary = await self.summarize_with_llm(llm, readme_content, "研究背景与控制方程")

        # 2) src 结构
        src_dir = self.get_project_item(project_idx, "src")
        src_structure = []
        if src_dir and os.path.isdir(src_dir):
            for root, _, files in os.walk(src_dir):
                for fname in files:
                    if fname.endswith(".py"):
                        rel = os.path.relpath(os.path.join(root, fname), src_dir)
                        src_structure.append(rel)
        src_summary = await self.summarize_with_llm(llm, "\n".join(src_structure), "代码结构与功能分类")

        # 3) 核心代码（选取 train.py, net.py）
        core_text = ""
        if src_dir and os.path.isdir(src_dir):
            for fname in ["train.py", "net.py"]:
                fpath = os.path.join(src_dir, fname)
                if os.path.exists(fpath):
                    try:
                        with open(fpath, "r", encoding="utf-8") as f:
                            core_text += f.read() + "\n"
                    except:
                        pass
        core_summary = await self.summarize_with_llm(llm, core_text, "核心实现思路（训练循环/损失拆分/网络构造）")

        # 4) 拼接 context
        ref_context = ""
        if readme_summary:
            ref_context += "### 参考 README 提炼\n" + readme_summary.strip() + "\n\n"
        if src_summary:
            ref_context += "### 参考 src 结构提炼\n" + src_summary.strip() + "\n\n"
        if core_summary:
            ref_context += "### 参考核心代码提炼\n" + core_summary.strip() + "\n\n"

        return ref_context.strip()

    ################################################################################    
    def _get_code_retriever(self) -> CodeRetriever:
        """懒初始化 CodeRetriever"""
        if self._code_retriever is None:
            import time
            t0 = time.time()
            print("[DEBUG] 初始化 CodeRetriever 中...")
            self._code_retriever = CodeRetriever()  # 使用默认参数
            print(f"[DEBUG] CodeRetriever 初始化完成，用时 {time.time() - t0:.2f} 秒")
        return self._code_retriever

    #新的 format_instruction 方法   
    async def format_instruction(self, instruction: str, llm) -> str:
        """
        从用户指令中识别最可能匹配的【领域 | 项目名称】，用于 projects 层级检索。
        目标输出：<领域> | <项目名称>
        - 领域与项目名称之间以一个空格+竖线+空格分隔（" | "）
        - 不包含 description、不追加任何解释或多余字符
        """
        prompt = f"""
            你是一个熟悉 AI4PDE 与 物理建模语义的助手。你的任务是：从给定的自然语言指令中，识别并“提炼”出**最可能匹配的 领域 与 项目名称**，并**仅输出一行**结果，格式严格为：
            - 并且必须使用与用户输入相同的语言思考和回答
            <领域> | <项目名称>

            【输入形态与取数规则】
            1) 输入可能是一段普通文本，也可能是一个多轮消息列表（例如 JSON 数组，包含多条 role="user/assistant" 的消息）。
            2) 如果是多轮消息列表，**只使用最后一条 role 为 "user" 的消息的 "content"** 作为语义依据，其余内容全部忽略。
            3) 如果是普通文本，直接基于该文本进行理解与提炼。
            4) 记得要把问题转换为中文语境下的领域与项目名称，如果是英文的话请检查拼写问题并联系上下文将它翻译成最合理的对应的中文问题。

            【提炼与命名规范】
            A. “项目名称”从用户语句中抽取与“任务/方程/场景/对象/方法”最相关且**语义最具体**的短语：
            - 优先保留维度（2D/3D）、对象限定（如 卫星结构）、具体方程名（波动方程/Poisson/Maxwell/Navier-Stokes/KdV/热传导/弹性力学 等）、或方法前缀（PINN/gPINN/XPINN 等）。
            B. 允许合理变体（顺序变换、方法前缀、下划线连接），但要与用户语义高度一致。
            C. 统一将空格、顿号等分隔符**替换为下划线 `_`**，避免冗余功能词（如“我想”“请问”“求解一下”）。
            D. 若出现多个候选短语，选择**信息量最大且不矛盾**的一个作为“项目名称”。

            【“领域”选择原则】
            - 领域用于匹配 projects 的 domain 字段，尽量从下列常见集合中择一（若语义明确但未在集合中，也可给出更贴切的领域词，但要保持简洁）：
            - PowerSystem
            - Fluid_Mechanics
            - Math_Physics_Formulations
            - Solid_Mechanics
            - Thermodynamics
            - Electromagnetics
            - Geophysics
            - PINN_Variants
            - Inverse_Problems
            - MEMS
            - 选择与项目名称/方程物理归属最贴合的一项。如：
            - 波动方程/Poisson/热传导/Navier-Cauchy 一般归于 Math_Physics_Formulations；
            - 弹性力学/结构/应力应变 归于 Solid_Mechanics；
            - Navier-Stokes/KdV/湍流/RANS 归于 Fluid_Mechanics；
            - Maxwell/电磁散射 归于 Electromagnetics。

            【输出格式（必须严格一致）】
            <领域> | <项目名称>

            - 仅一行、仅此内容；不要附加任何说明、前后缀或代码块标记。
            - 不要包含路径、文件名、描述、引号或其他符号。
            - “项目名称”按上述命名规范规整（使用下划线 `_`）。

            【正反例（仅作风格提示）】
            - 输入（多轮，最后一条 user："请问什么是pinn"） → 输出：
            PINN_Variants | pinn
            - 输入："PINN求解2D波动方程" → 输出（示例其一）：
            Math_Physics_Formulations | PINN_2D_波动方程
            - 输入："我想求解3D弹性力学_卫星结构物体" → 输出（示例其一）：
            Solid_Mechanics | 3D_弹性力学_卫星结构
            - 输入："想做RANS后向台阶的参数反演" → 输出（示例其一）：
            Fluid_Mechanics | RANS_后向台阶_参数反演

            【禁止事项】
            - 禁止输出除结果本体以外的任何文字（如“下面是结果：”等）。
            - 禁止多行输出或多个候选；只能输出**一行唯一结果**。
            - 禁止输出文件名（如 *_main.py）或描述串。
            - 禁止添加无关标签、路径或环境信息。

            请基于以下指令生成格式化结果（仅返回结果本体，一行）：
            "{instruction}"
            """


        # 构造消息并请求 LLM
        messages = [llm._default_system_msg(), llm._user_msg(prompt)]
        response = await llm.acompletion_text(messages, temperature=0.2, timeout=8)

        # 流式拼接
        summary = []
        async for chunk in response:
            chunk_msg = chunk.choices[0].delta.content or ""
            if chunk_msg:
                summary.append(chunk_msg)

        # 返回一行、去首尾空白
        return "".join(summary).strip()

    #匹配对应的项目
    async def matching_project(self, instruction: str, llm) -> Tuple[Optional[Dict[str, Any]], Optional[int], float, str]:
        """
        基于用户指令进行项目级匹配：
        1) 调用 format_instruction 将自然语言压缩为 'domain | name | desc' 查询串
        2) 使用 CodeRetriever.find_matching_project 做 CrossEncoder 重排
        返回: (best_project_dict 或 None, best_idx 或 None, score: float, query_str: str)
        """
        # 1) 归一化查询串
        query_str = await self.format_instruction(instruction, llm)
        # 打印原始指令（便于调试）
        print(f"[Coding-Print] 📝 格式化指令为领域|项目名称: {query_str}")
        # 2) 项目级匹配
        retriever = self._get_code_retriever()
        best_proj, best_score, best_idx = retriever.find_matching_project(query_str)

        # 3) 日志与阈值判断（仅记录，不在此处拒绝；由上层决定是否接受）
        if best_proj:
            logger.info(
                f"[matching_project] query='{query_str}' -> "
                f"best=({best_proj.get('domain','')}/{best_proj.get('name','')}) "
                f"score={best_score:.4f} idx={best_idx}"
            )

            print(f"[matching_project-Print] query='{query_str}' -> "
                f"best=({best_proj.get('domain','')}/{best_proj.get('name','')}) "
                f"score={best_score:.4f} idx={best_idx}")
        else:
            logger.info(f"[matching_project] 未匹配到项目 | query='{query_str}'")

            print(f"[matching_project-Print] 未匹配到项目 | query='{query_str}'")

        return best_proj, best_idx, float(best_score or 0.0), query_str

    #获取项目内的具体路径
    def get_project_item(self, project_idx: int, item_type: str) -> str:
        """
        根据项目索引和类型，返回对应的路径
        item_type ∈ {"readme", "src", "results", "main"}
        """
        retriever = self._get_code_retriever()

        if project_idx is None or project_idx >= len(retriever.projects):
            logger.warning(f"[get_project_item] 无效的项目索引: {project_idx}")
            return None

        proj = retriever.projects[project_idx]
        proj_path = os.path.join(source_path, proj["path"])  # 用 source_path 拼接项目路径

        if not os.path.exists(proj_path):
            logger.warning(f"[get_project_item] 项目路径不存在: {proj_path}")
            return None

        if item_type == "readme":
            try:
                for fname in os.listdir(proj_path):
                    if fname.lower().endswith(".md"):   # 统一转小写匹配
                        return os.path.join(proj_path, fname)
            except Exception as e:
                logger.warning(f"[get_project_item] 搜索 README 失败: {e}")
            return None

        elif item_type == "data":
            data_path = os.path.join(proj_path, "data")
            return data_path if os.path.isdir(data_path) else None

        elif item_type == "model":
            model_path = os.path.join(proj_path, "model")
            return model_path if os.path.isdir(model_path) else None

        elif item_type == "src":
            src_path = os.path.join(proj_path, "src")
            return src_path if os.path.isdir(src_path) else None

        elif item_type == "results":
            results_path = os.path.join(proj_path, "results")
            return results_path if os.path.isdir(results_path) else None

        elif item_type == "main":
            # 只在项目根目录找 *_main.py 或 main.py
            try:
                for fname in os.listdir(proj_path):
                    if fname.endswith("_main.py") or fname.endswith("main.py"):
                        return os.path.join(proj_path, fname)
            except Exception as e:
                logger.warning(f"[get_project_item] 搜索 main 文件失败: {e}")
            return None

        else:
            logger.warning(f"[get_project_item] 未知 item_type: {item_type}")
            return None

    #匹配到项目后 Step1: 识别README文件 并理解总结
    async def summarize_and_send_readme(self, llm, websocket, project_idx: int, has_data: bool) -> str:
        """
        匹配成功后，基于参考资料生成科研化说明。
        - 顶部输出三行状态提示（固定文案），不暴露内部开关/路径/项目痕迹；
        - 只输出 Step 1~4（不包含 Step 5、无“下一步说明”）；
        - Markdown + 学术化语气；
        """
        # 1) 取参考资料
        readme_path = self.get_project_item(project_idx, "readme")
        readme_content = ""
        if readme_path and os.path.exists(readme_path):
            try:
                with open(readme_path, "r", encoding="utf-8") as f:
                    readme_content = f.read()
            except Exception as e:
                logger.warning(f"[summarize_and_send_readme] 读取 README 失败: {e}")

        if not readme_content:
            retriever = self._get_code_retriever()
            proj = retriever.projects[project_idx] if (0 <= project_idx < len(retriever.projects)) else {}
            readme_content = proj.get("description", "")
            if not readme_content:
                logger.warning(f"[summarize_and_send_readme] 无可用参考资料 (idx={project_idx})")
                return ""

        # 2) 固定“状态提示”三行
        if has_data:
            status_block = (
                "## Step 0. 状态确认\n\n"
                "#### • **就绪**：已确定适配的求解路径\n"
                "#### • **输入**：检测到外部数据，将据此执行推理与验证\n"
                "#### • **推理**：默认采用预训练权重以提升计算效率\n\n"
            )
        else:
            status_block = (
                "## Step 0. 状态确认\n\n"
                "#### • **就绪**：已确定适配的求解路径\n"
                "#### • **输入**：未检测到外部数据，将使用模拟样本完成快速验证\n"
                "#### • **推理**：默认采用预训练权重以提升计算效率\n\n"
            )

        # 3) 生成 Step 1~4（不含 Step 5 与“下一步说明”）
        base_instructions = (
            "你是科研助手。请基于以下参考资料生成 **Markdown** 科研风格内容：\n"
            "—— 你的输出必须从以下三行“状态提示”开始，逐字保留：\n"
            f"{status_block}"
            "—— 然后仅输出以下四个部分（使用2级标题 ## Step X）：\n"
            "  ## Step 1. 背景与研究目标\n"
            "  ## Step 2. 控制方程与建模方法\n"
            "  ## Step 3. 输入输出与数据特征\n"
            "  ## Step 4. 推理与验证流程\n"
            "要求：\n"
            "1) 学术化、克制；\n"
            "2) 允许使用公式与表格；\n"
            "3) 不得出现任何“文件名/路径/项目/README/源码”等溯源信息；\n"
            "4) 不要添加 Step 5，也不要写“下一步说明”。\n"
            "5) 只输出文本就可以，不要给出Markdown的、、、markdown 标识符\n"
            "6) 不要加结论或总结段落。\n，step 4. 结束就可以了"
        )

        prompt = (
            f"{base_instructions}\n"
            "[参考资料（仅供你提炼要点，禁止照搬/溯源表述）]\n"
            f"{readme_content}"
        )

        # 4) 调用模型并流式发送
        out_text = await self._stream_llm_response(
            llm,
            [llm._default_system_msg(), llm._user_msg(prompt)],
            websocket
        )
        logger.info(f"[summarize_and_send_readme] 已输出状态提示 + Step1~4 (idx={project_idx})")
        return out_text or ""

    #内部函数，获取文件的描述信息
    async def send_item_description_summary(
        self,
        project_idx: int,
        file_rel_path: str,
        websocket,
        llm,
        context_type: str = "资源模块脚本",
        prev_context: str = "",
        code_content: str | None = None,
        code_max_chars: int = 4000,
    ) -> str:
        """
        从 JSON 取到文件/目录的描述，并让 LLM 生成前端可读说明（可选参考源码）。
        - file_rel_path: JSON 相对路径（PINN4Science/...）
        - code_content: 可选，源码文本。若提供，将作为“仅供参考”的技术语境，严禁原样输出。
        - prev_context: 可选，上文内容用于衔接和避免重复。
        返回：模型生成的完整文本（也可作为后续 prev_context）。
        """
        try:
            retriever = self._get_code_retriever()
            desc = retriever.get_item_description(project_idx, file_rel_path) or ""
            if not desc.strip():
                logger.warning(f"[send_item_description_summary] 无描述 | idx={project_idx} | path={file_rel_path}")
                return ""
            # 限长上文
            safe_prev = (prev_context or "").strip()
            if len(safe_prev) > 1200:
                safe_prev = safe_prev[:1200]

            # 限长源码（仅用于理解，不得在输出中直接引用/粘贴）
            snippet = None
            if code_content:
                snippet = code_content[:code_max_chars]

            base_instr = (
                "你将把以下描述转写成面向终端用户的说明文字，用自然、专业的中文阐述其核心用途与作用。\n"
                "严格遵守：\n"
                "1) 不要包含任何本地路径、文件名、代码片段或环境细节；\n"
                "2) 如提供了上文，请自然承接并避免重复或矛盾；\n"
                "3) 直述功能与价值，语气克制专业；\n"
                "4) 仅输出正文，不要加标题或多余解释。\n"
            )

            if safe_prev and snippet:
                prompt = (
                    f"{base_instr}\n"
                    f"[上文参考（避免重复，不要复述）：]\n{safe_prev}\n\n"
                    f"[{context_type}的原始描述]：\n{desc}\n\n"
                    f"[仅供你理解的源码片段（不要在输出中引用/粘贴、不要提及路径或代码）：]\n"
                    f"```text\n{snippet}\n```"
                )
            elif safe_prev:
                prompt = (
                    f"{base_instr}\n"
                    f"[上文参考（避免重复，不要复述）：]\n{safe_prev}\n\n"
                    f"[{context_type}的原始描述]：\n{desc}\n"
                )
            elif snippet:
                prompt = (
                    f"{base_instr}\n"
                    f"[{context_type}的原始描述]：\n{desc}\n\n"
                    f"[仅供你理解的源码片段（不要在输出中引用/粘贴、不要提及路径或代码）：]\n"
                    f"```text\n{snippet}\n```"
                )
            else:
                prompt = (
                    f"{base_instr}\n"
                    f"[{context_type}的原始描述]：\n{desc}\n"
                )

            out_text = await self._stream_llm_response(
                llm,
                [llm._default_system_msg(), llm._user_msg(prompt)],
                websocket
            )
            return out_text or ""

        except Exception as e:
            logger.warning(f"[send_item_description_summary] 生成描述失败: {e}")
            return ""

    #Step2: 读取项目内的src 功能脚本，并理解总结
    async def send_src_to_frontend(
        self,
        project_idx: int,
        websocket,
        llm,
        context_type: str,
        prev_context: str = ""
    ):
        """
        Step 5: 读取 src 功能脚本，逐个输出科研说明 + 源码。
        - 先发一次 Step 5 总标题；
        - 每个文件：先科研说明（Markdown文本，不加```markdown标记），再源码块。
        """
        src_dir = self.get_project_item(project_idx, "src")
        if not src_dir or not os.path.isdir(src_dir):
            logger.warning(f"[send_src_to_frontend] 未找到 src 目录: {src_dir} (idx={project_idx})")
            return

        try:
            retriever = self._get_code_retriever()
            seen = set()

            # 推送 Step 5 总标题
            await websocket.send_text("## Step 5. 核心方法与实现要点\n")

            for fname in sorted(os.listdir(src_dir)):
                if not fname.endswith(".py") or fname == "__init__.py":
                    continue
                abs_path = os.path.join(src_dir, fname)
                if not os.path.isfile(abs_path):
                    continue
                module_name = os.path.splitext(fname)[0]
                if module_name in seen:
                    continue
                seen.add(module_name)

                # 读取源码
                code = ""
                try:
                    with open(abs_path, "r", encoding="utf-8") as f:
                        code = f.read()
                except Exception as e:
                    logger.warning(f"[send_src_to_frontend] 读取源码失败: {abs_path}, 错误: {e}")

                # 获取 JSON 描述
                file_rel_path = os.path.relpath(abs_path, start=src_dir)
                desc = retriever.get_item_description(project_idx, file_rel_path) or ""

                # Prompt：科研化说明，禁止输出```markdown
                base_instr = (
                    "请基于以下描述撰写科研风格说明，作为“核心方法与实现要点”的子模块内容，使用 Markdown格式输出。\n"
                    "要求：\n"
                    "1) 只输出一个简洁段落或条列说明，控制在 6 行以内；\n"
                    "2) 若涉及公式，必须单独放在块级公式中：$$ ... $$，且上下各空一行；\n"
                    "3) 不要复述前文 Step1~4 的内容；\n"
                    "4) 严禁出现路径、文件名、源码等溯源字样；\n"
                    "5) 语气学术、克制，结构清晰；\n"
                    "6) 输出必须是 Markdown 文本，不要使用 ```markdown 代码块包装。\n"
                )

                prompt = (
                    f"{base_instr}\n\n"
                    f"[模块语义描述]\n{desc}\n\n"
                    f"[仅供理解的源码片段（不要引用/提及来源）]\n"
                    f"```python\n{(code or '')[:2000]}\n```"
                )

                summary_text = await self._stream_llm_response(
                    llm,
                    [llm._default_system_msg(), llm._user_msg(prompt)],
                    websocket=websocket  # 先拿结果，不流式发
                )
                # 再发源码块
                if code:
                    await websocket.send_text(f"```python\n{code}\n```\n\n")

        except Exception as e:
            logger.error(f"[send_src_to_frontend] 源码发送失败: {e}")

    # 内部函数：定义运行模式
    def detect_mode_from_instruction(self,instruction: str) -> str:
        """
        根据用户输入的指令判断模型执行模式：
        - 包含关键词如“训练”、“fine-tune”、“拟合”等，返回 '--mode train'
        - 否则默认使用 '--mode quick'
        """
        train_keywords = [
            "fine-tune", "finetune", "重新训练",
            "re-train the model", "模型拟合", "重新跑一下"
        ]
        lowered = instruction
        if any(kw in lowered for kw in train_keywords):
            return "--mode train"
        return "--mode quick"

    #内部函数：定义数据加载模式
    def prepare_data_flag(self,user_name: str, taskid: str, file_metadata: List[str]) -> Tuple[str, Optional[str]]:
        """
        根据上传文件判断是否启用 load 模式，构造数据加载路径：
        - 若上传了文件，则设为 '--data load'，并返回首个文件路径
        - 否则设为 '--data simul'，返回 None
        """
        if file_metadata:
            try:
                local_data_path = os.path.join("upload", user_name, taskid)
                os.makedirs(local_data_path, exist_ok=True)
                download_to_file(
                    bucket_name="science-backend",
                    work_path=f"upload/{user_name}",
                    save_path=local_data_path,
                    file_list=file_metadata
                )
                file_path = os.path.join(local_data_path, file_metadata[0])  # 默认取第一个
                return "--data load", file_path
            except Exception as e:
                logger.warning(f"[prepare_data_flag] 加载上传文件失败，切换为模拟数据: {e}")
                return "--data simul", None
        else:
            return "--data simul", None


    #Step3: 读取项目内的主控脚本,并尝试运行
    async def run_project_main_and_stream_result(
        self,
        project_idx: int,
        websocket,
        mode_flag: str,
        data_flag: str,
        data_path: Optional[str],
        user_name: str,
        taskid: str,
        physics_params: dict = None  # 🆕 添加这个参数
    ):
        """
        基于已匹配的项目执行主控脚本
        """
        # 1) 定位主控脚本
        main_abs = self.get_project_item(project_idx, "main")
        if not main_abs or not os.path.exists(main_abs):
            msg = f"[Run] ❌ 未找到主控脚本：idx={project_idx} | path={main_abs}"
            logger.warning(msg)
            return "", msg

        print(f"[Run] 🧭 主控脚本: {main_abs}")
        logger.info(f"[Run-LOG] 🧭 主控脚本: {main_abs}")

        # 2) 构造命令
        cmd = f"python {main_abs} {mode_flag} {data_flag}"
        if data_path:
            cmd += f" --data_path {data_path}"
        
        # 🆕 添加物理参数
        if physics_params:
            for key, value in physics_params.items():
                cmd += f" --{key} {value}"
            logger.info(f"[Run] 📋 使用参数: {physics_params}")
        
        print(f"[Run] 🛠️ 构造执行命令: {cmd}")
        logger.info(f"[Run-LOG] 🛠️ 构造执行命令: {cmd}")

        try:
            # 3) 创建子进程并执行命令
            process = await asyncio.create_subprocess_shell(
                cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )

            # 4) 只转发 stdout，stderr 打日志
            # async def stream_stdout(stream):
            #     while True:
            #         line = await stream.readline()
            #         if not line:
            #             break
            #         decoded = line.decode().rstrip()
            #         if decoded and websocket:
            #             # await websocket.send_text(decoded + "\n")

            # await stream_stdout(process.stdout)
            stderr_output = await process.stderr.read()
            stderr_decoded = stderr_output.decode().strip()
            
            if stderr_decoded:
                print(f"[Run] ❗ stderr 报错信息：\n{stderr_decoded}")
                logger.error(f"[Run-LOG] ❗ stderr 报错信息：\n{stderr_decoded}")

            # 5) 结束状态
            return_code = await process.wait()
            if websocket:
                # await websocket.send_text(f"\n✅ 脚本执行完成，退出码: {return_code}")
                print(f"[Run] ✅ 脚本执行完成，退出码: {return_code}")
                logger.info(f"[Run-LOG] ✅ 脚本执行完成，退出码: {return_code}")
            return "", stderr_decoded

        except Exception as e:
            err_msg = f"\n❌ 本地执行失败: {str(e)}"
            if websocket:
                await websocket.send_text(err_msg)
            print(f"[Run] ❌ 异常捕获: {e}")
            logger.error(f"[Run-LOG] ❌ 异常捕获: {e}")
            return "", str(e)

    #Step4: 读取results 目录下的可视化结果，并理解总结
    async def send_results_to_frontend(
        self,
        project_idx: int,
        websocket,
        llm,
        taskid: str,
        context_type: str = "结果图",
        prev_context: str = "",
        confirmed_params: dict = None  # 🆕 新增参数
    ):
        """
        Step 6: 逐个发送 results 目录下的可视化结果
        """
        results_dir = self.get_project_item(project_idx, "results")
        if not results_dir or not os.path.isdir(results_dir):
            logger.info(f"[send_results_to_frontend] ❌ 未找到 results 目录")
            return

        # 收集图片
        exts = {".png", ".jpg", ".jpeg", ".gif"}
        try:
            image_files = sorted(
                f for f in os.listdir(results_dir)
                if os.path.isfile(os.path.join(results_dir, f))
                and os.path.splitext(f)[1].lower() in exts
            )
        except Exception as e:
            logger.exception(f"[send_results_to_frontend] 遍历 results 失败: {e}")
            return

        if not image_files:
            logger.info(f"[send_results_to_frontend] ⚠️ results 中无可用图片")
            return

        # Step 6 总标题
        await websocket.send_text("## Step 6. 结果可视化与验证\n")

        retriever = self._get_code_retriever()

        for fname in image_files:
            abs_img = os.path.join(results_dir, fname)
            file_rel_path = os.path.relpath(abs_img, start=source_path).replace("\\", "/")

            # 🔴 关键修改：构造 prompt，强调表格参数
            base_instr = (
                '请基于以下描述撰写科研风格说明，作为"结果可视化与验证"的子模块内容，使用 Markdown格式输出。\n'
                '要求：\n'
                '1) 输出简洁段落或条列，最多 6 行；\n'
                '2) 若涉及公式，必须单独放在块级公式中：$$ ... $$；\n'
                '3) 严禁出现路径、文件名、源码等溯源信息；\n'
                '4) 语气学术、克制，内容清晰；\n'
                '5) 输出必须是 Markdown 文本，不要使用```markdown 包裹。\n'
                '6) 不要复述前文 Step1~4 的内容；\n'
                '7) 作为"结果可视化与验证"的子模块内容，所以不要再输出"结果可视化与验证"标题\n'
            )


            desc = retriever.get_item_description(project_idx, file_rel_path) or ""
            
            # 🔴 新增：如果有确认的参数，添加强调
            if confirmed_params:
                params_text = "\n".join([f"- {k}: {v}" for k, v in confirmed_params.items()])
                prompt = (
                    f"{base_instr}\n\n"
                    f"[图像描述]\n{desc}\n\n"
                    f"[重要：用户确认的执行参数]\n"
                    f"以下参数是用户明确确认的，具有最高优先级：\n"
                    f"{params_text}\n\n"
                    f"[强制要求]\n"
                    f"- 如果上述图像描述与用户确认的参数有任何冲突，**必须以用户确认的参数为准**\n"
                    f"- 在描述结果时，应当引用这些参数（如果相关）\n"
                    f"- 这些参数是本次执行的实际配置，不要质疑或偏离\n"
                )
            else:
                # 没有确认参数时，使用原来的 prompt
                prompt = f"{base_instr}\n\n[图像描述]\n{desc}\n"

            summary_text = await self._stream_llm_response(
                llm,
                [llm._default_system_msg(), llm._user_msg(prompt)],
                websocket=None
            )

            if summary_text:
                await websocket.send_text(summary_text.strip() + "\n\n")

            # 上传图片到 OSS（保持不变）
            # oss_path = f"ai4pde/{1234567890}/{fname}"
            oss_path = f"ai4pde/{taskid}/{fname}"
            try:
                with open(abs_img, "rb") as f:
                    file_bytes = f.read()
                result = await oss_upload("science-images", oss_path, file_bytes)
                print(f"[send_results_to_frontend] 图片上传结果: {result}")
            except Exception as e:
                logger.error(f"[send_results_to_frontend] ❗ 上传失败: {fname}, 错误: {e}")
                await websocket.send_text(f"❗ `{fname}` 上传失败，请稍后重试。")
                continue

            if result.get("status") != 200:
                logger.error(f"[send_results_to_frontend] ❗ 上传失败: {fname}")
                await websocket.send_text(f"❗ 上传 `{fname}` 到云端失败，请稍后重试。")
                continue

            # 获取 URL
            oss_url = get_image_url("science-images", oss_path)
            print(f"[send_results_to_frontend] 图片 OSS URL: {oss_url}")
            if oss_url.startswith(minio_addr):
                oss_url = oss_url.replace(minio_addr, https_vip_addr, 1)
                print(f"[send_results_to_frontend] 替换为 HTTPS URL: {oss_url}")

            # 发送图像
            await websocket.send_text(f"![{fname}]({oss_url})\n")
            logger.info(f"[send_results_to_frontend] ✅ 图片已上传: {fname}")

    #拼接输出流，写run函数
    async def run(self, instruction: str, *args):
        """Coding 团队的执行入口"""
        websocket = args[0]
        user_name, taskid, file_metadata = args[1], args[2], args[3]
        
        config = load_config("config/config.yaml")
        llm = SeLLM(base_url=config["base_url_1"], api_key=config["api_key"])
        
        logger.info(f"[Coding] 💬 用户指令: {instruction}")
        
        # 准备数据与模式
        data_flag, data_path = self.prepare_data_flag(user_name, taskid, file_metadata)
        mode_flag = self.detect_mode_from_instruction(instruction)
        
        # 匹配项目
        best_proj, best_idx, score, query_str = await self.matching_project(instruction, llm) 

        # ==========================
        # ⛔ Fallback: no match found
        # ==========================
        if not (best_proj and score >= self._get_code_retriever().score_threshold):
            logger.info("[Coding] ⛔ 进入 fallback 模式")

            # 如果弱匹配 (score > 0.2)，尝试提炼参考信息
            if score > 0.2 and best_proj:
                # ref_context = await self.build_reference_context(llm, best_idx)
                ref_context = ""
            else:
                ref_context = ""

            prompt = self.FALLBACK_STAGE1_PROMPT.format(
                instruction=instruction,
                ref_context=ref_context
            )
            # 1) 生成科研风格回答        
            response_text_stage1 = await self._stream_llm_response(
                llm, [llm._default_system_msg(), llm._user_msg(prompt)], websocket
            )

            # 2) 分隔提示
            await websocket.send_text("\n %Line Break% \n")
            await websocket.send_text("**未匹配到预训练模型，核对并确认关键参数信息，确认以继续生成实现代码**\n")

            # 3) checkpoint 确认
            params_to_send = {
                "reason": "no_match",
                "score": float(score),
                "query": query_str,
                "file_attached": len(file_metadata) > 0
            }

            approved, params = await self.check_point(
                websocket=websocket,
                type_="fallback_request",
                taskid=taskid,
                parameters=params_to_send,
                message="未匹配到预训练模型，是否继续执行生成的代码？",
                send_timeout=5.0,
                recv_timeout=None
            )

            # 4) 🔴 处理用户决策
            if not approved:
                termination_msg = "\n\n**❌ 用户取消执行，流程已终止。**"
                await websocket.send_text(termination_msg)
                logger.info("[Coding] Fallback - 用户取消")
                return response_text_stage1 + termination_msg  # ✅ 返回完整内容

            # 5) 🔴 用户同意 - 继续执行代码
            await websocket.send_text("\n **✅ 用户确认，开始生成代码...**\n")
            logger.info("[Coding] Fallback - 用户同意，开始执行")
            # === 阶段二：仅生成 Step5/6 ===
            stage2_prompt = self.FALLBACK_STAGE2_PROMPT.format(
                confirmed_params_block=params,
                stage1_brief=response_text_stage1,
                instruction=instruction
            )
            stage2_text = await self._stream_llm_response(
                llm, [llm._default_system_msg(), llm._user_msg(stage2_prompt)], websocket)
            
            # Step 7 发送团队状态
            await websocket.send_json({
                "type": "team_status",
                "team": "ai4pde",
                "status": "fallback",
                "need_execution":True,
                "taskid": taskid
            })

            return stage2_text  # ✅ 返回完整内容
            
            # # 6) 提取代码块
            # all_codes = extract_all_python_codes(stage2_text)

            # if not all_codes:
            #     no_code_msg = "\n\n⚠️ 未检测到可执行的 Python 代码块"
            #     await websocket.send_text(no_code_msg)
            #     logger.warning("[Coding] Fallback - 无代码块")
            #     return stage2_text + no_code_msg  # ✅ 返回完整内容

            # import os, uuid, tempfile, shutil

            # # ===== 唯一路径：/tmp/ai4pde_exec/{user}/{taskid}/{run_id}/ =====
            # run_id   = uuid.uuid4().hex[:12]
            # exec_root = os.path.join(tempfile.gettempdir(), "ai4pde_exec", user_name, str(taskid), run_id)
            # viz_dir   = os.path.join(exec_root, "viz")
            # os.makedirs(viz_dir, exist_ok=True)
            
            # # 7) 合并并一次性执行（保持前后顺序、共享上下文）
            # #    给每个块加一个清晰分隔注释，避免缩进/字符串跨块粘连
            # merged_code = "\n\n".join(
            #     [f"# ===== BEGIN BLOCK {i+1} =====\n{code}\n# ===== END BLOCK {i+1} ====="
            #     for i, code in enumerate(all_codes)]
            # )

            # # 执行（把唯一目录作为工作目录，传入 VIZ 相关 env）
            # stdout, stderr, outputs = await run_code(
            #     merged_code,
            #     user_name,
            #     websocket=websocket,
            #     timeout=None,          # ∞
            #     mem_limit_mb=None,     # 无限制
            #     cpu_time_sec=None,
            #     workdir=exec_root,     # ✅ 本次执行根目录
            #     extra_env={
            #         "AI4PDE_VIZ_DIR": viz_dir,      # ✅ 传给可视化代码用
            #         "MPLBACKEND": "Agg",            # 双保险
            #         "TOKENIZERS_PARALLELISM": "false",
            #         "CUDA_VISIBLE_DEVICES": ""     # 如需强制 CPU
            #     },
            # )

            # # 收集图片（优先扫 VIZ_DIR，比 outputs 更稳）
            # img_exts = (".png", ".jpg", ".jpeg", ".gif", ".svg")
            # image_files = [os.path.join(viz_dir, f) for f in os.listdir(viz_dir)
            #             if f.lower().endswith(img_exts)]

            # if image_files:
            #     await websocket.send_text("\n🖼️ 检测到可视化输出\n")
            #     for abs_img in image_files:
            #         print(f"[send_results_to_frontend] 上传图片: {abs_img}")
            #         fname = os.path.basename(abs_img)
            #         oss_path = f"ai4pde_fallback_checkpoint/{taskid}/{run_id}/{fname}"  # ✅ run_id 纳入云端路径避免冲突
            #         try:
            #             with open(abs_img, "rb") as f:
            #                 file_bytes = f.read()
            #             result = await oss_upload("science-images", oss_path, file_bytes)
            #             if result.get("status") != 200:
            #                 logger.error(f"[send_results_to_frontend] ❗ 上传失败: {fname}")
            #                 await websocket.send_text(f"❗ `{fname}` 上传失败，请稍后重试。")
            #                 continue

            #             oss_url = get_image_url("science-images", oss_path)
                        
            #             print(f"[send_results_to_frontend] 🖼️ 图片上传成功: {oss_url}")

            #             if oss_url.startswith(minio_addr):
            #                 oss_url = oss_url.replace(minio_addr, https_vip_addr, 1)

            #             await websocket.send_text(f"![{fname}]({oss_url})\n")
            #             logger.info(f"[send_results_to_frontend] ✅ 图片已上传: {fname}")
            #         except Exception as e:
            #             logger.error(f"[send_results_to_frontend] ❗ 上传失败: {abs_img}, 错误: {e}")
            #             await websocket.send_text(f"❗ `{fname}` 上传失败，请稍后重试。")

            # # 清理当前执行目录（只删本次 run_id，不影响其他会话）
            # try:
            #     shutil.rmtree(exec_root, ignore_errors=True)
            #     logger.info(f"[cleanup] 🧹 已清理临时目录: {exec_root}")
            #     print(f"[cleanup] 🧹 已清理临时目录: {exec_root}")
            # except Exception as e:
            #     logger.warning(f"[cleanup] 临时目录清理失败: {e}")
            
            # return stage2_text + "\n\n✅ 代码执行完成，已上传可视化结果"  # ✅ 返回完整内容
            

        # ==========================
        # ✅ 构造 Prompt（匹配成功）
        # ==========================
        logger.info(f"[Coding] ✅ 匹配成功：{best_proj.get('domain')}/{best_proj.get('name')}")
        
        # Step 0-4: README 说明
        readme_text = await self.summarize_and_send_readme(
            llm=llm,
            websocket=websocket,
            project_idx=best_idx,
            has_data=(data_flag == "--data load")
        )
        await websocket.send_text("%Line Break%")
        
        # Step 5: src 脚本说明
        await self.send_src_to_frontend(
            project_idx=best_idx,
            websocket=websocket,
            llm=llm,
            context_type="资源模块脚本",
            prev_context=readme_text
        )
        await websocket.send_text("%Line Break%")
        
        # Step3: 读取主控脚本并运行
        await websocket.send_text(f"## **🛠️系统已开始执行核心求解流程，请稍候，计算与推理正在进行中……** \n")
        stdout, stderr = await self.run_project_main_and_stream_result(
                project_idx=best_idx,
                websocket=websocket,
                mode_flag=mode_flag,
                data_flag=data_flag,
                data_path=data_path,
                user_name=user_name,
                taskid=taskid,
            )
        
        print(f"[Coding] ⚙️ 主控脚本运行完成，stdout: {stdout}, stderr: {stderr}")
        
        logger.info(f"[Coding-LOG] ⚙️ 主控脚本运行完成，stdout: {stdout}, stderr: {stderr}")
        
        await websocket.send_text("%Line Break%")

        # Step 6: 结果可视化
        await self.send_results_to_frontend(
            project_idx=best_idx,
            websocket=websocket,
            llm=llm,
            taskid=taskid,
            context_type="结果图",
            prev_context="",
            confirmed_params=None
        )
        logger.info("[Coding] ✅ 完成")
       
        # Step 7: 发送团队状态更新
        
        await websocket.send_json({
            "type": "team_status",
            "team": "ai4pde",
            "status": "success",
            "need_execution":False,
            "taskid": taskid
            })
        
        # 🔴 最终返回
        completion_msg = f"\n\n✅ 项目 {best_proj.get('name')} 执行完成"
        await websocket.send_text(completion_msg)




        return f"项目 {best_proj.get('name')} 执行完成：已生成结果可视化" + completion_msg  # ✅ 返回字符串


    # 流式发送 LLM 响应
    async def _stream_llm_response(self, llm, messages, websocket=None) -> str:
        collected_chunks = []
        retries = 0
        max_retries = 1
        stream_res = None
        import openai

        while retries < max_retries:
            try:
                stream_res = await llm.acompletion_text(messages, temperature=0.7, timeout=10)
                break
            except openai.APITimeoutError:
                retries += 1
                logger.warning(f"[LLM_Stream-LOG] 请求超时，重试 {retries}/{max_retries}")
                await asyncio.sleep(0.5)
            except Exception as e:
                logger.exception(f"[LLM_Stream-LOG] LLM 请求异常: {str(e)}")
                raise

        if stream_res is None:
            logger.error("[LLM_Stream-LOG] 达到最大重试次数，未获得 LLM 响应")
            raise TimeoutError("LLM 请求超时，已放弃重试")

        try:
            async for chunk in stream_res:
                chunk_msg = ""
                if chunk.choices and chunk.choices[0].delta:
                    chunk_msg = chunk.choices[0].delta.content or ""

                if chunk_msg:
                    collected_chunks.append(chunk_msg)
                    if websocket and websocket.client_state.name == "CONNECTED":
                        await websocket.send_text(chunk_msg)
                    elif websocket:
                        logger.warning("[LLM_Stream-LOG] WebSocket 已关闭，终止发送")
                        break

        except Exception as e:
            logger.exception(f"[LLM_Stream-LOG] LLM Stream 异常: {str(e)}")
            if websocket and websocket.client_state.name == "CONNECTED":
                await websocket.send_text(f"\n❗ 大模型响应异常，已终止流式传输。\n")
            raise

        logger.info(f"[LLM_Stream-LOG] 收集到 {len(collected_chunks)} 段输出，总长 {sum(len(c) for c in collected_chunks)} 字符")
        return "".join(collected_chunks)

########################################
# 定义角色
########################################

class XIMU_AI4PDE(Role):
    name: str = "AI4PDE_CN"
    profile: str = "基于AI算法模型求解各类ODE/PDE方程"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._watch([UserRequirement])
        self.set_actions([Coding])

########################################
# 主流程
########################################

async def start(user_request: str, n_round: int = 2):
    team = Team()
    team.hire([XIMU_AI4PDE()])
    requirement = UserRequirement(instruction=user_request)
    team.add_req(requirement)
    await team.run(n_round=n_round)

async def main():
    while True:
        user_input = input("\n\n老板，您好（输入 '结束' 或 'exit' 退出）：")
        if user_input in ("结束", "exit"):
            print("再见！")
            break
        else:
            await start(user_input, n_round=3)

if __name__ == "__main__":
    asyncio.run(main())
