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
from typing import Union, Any
import datetime
from fastapi import FastAPI, WebSocket, HTTPException, WebSocketDisconnect, File, UploadFile, Form
import asyncio, json, sys
from starlette.websockets import WebSocketDisconnect
import torch
from src.GlobalRerankerManager import GlobalRerankerManager
load_dotenv()
today = datetime.datetime.now().strftime("%Y%m%d")
logger.configure(handlers=[
    {"sink": sys.stdout, "level": "INFO"},
    {"sink": f"logs/{today}.txt", "level": "INFO", "enqueue": True}
])
from alpha.schema import Message
# from src.oss_utils import download_to_file, oss_upload_by_path, get_image_url
from src.storage_utils import oss_upload, download_to_file, get_image_url, get_storage_client

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:10240"

# 读取环境变量
server_base = os.getenv('server_base')
config = load_config("config/config.yaml")
backend_url = config["BACKEND_URL"]
source_path = config['SOURCE_CODE_PATH']
reranker_model_path = config["reranker_model_path"]
model_name=config["model_name"]
minio_addr = "http://36.103.203.113:2300"
# https_vip_addr = "http://36.103.203.113:2300"
https_vip_addr = "https://www.science42.tech"

# base_dir = '/data/AI4PDE_CN/src'
# base_dir = '/data/sdc/science_project/AI4PDE_CN/src'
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
        websocket=None,  # 传入则边跑边推送日志
        on_stdout: Optional[Callable[[str], None]] = None,
        on_stderr: Optional[Callable[[str], None]] = None,
        timeout: Optional[float] = None,  # ✅ None = 不限时
        mem_limit_mb: Optional[int] = None,  # ✅ None = 不限地址空间
        cpu_time_sec: Optional[int] = None,  # ✅ None = 不限 CPU 时间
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
########################################
import os
import json
from typing import List, Dict, Any
from alpha.logs import logger  # 你现有的日志工具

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
                 # reranker_model_path: str = "/mnt/sdb/bge/bge-reranker-large",
                 reranker_model_path: str = reranker_model_path,
                 score_threshold: float = 0.75):

        self.json_file_path = json_file_path
        self.reranker_model_path = reranker_model_path
        self.score_threshold = score_threshold

        # 项目存储
        self.projects: List[Dict[str, Any]] = []

        # 建立索引
        self.path_desc_cache: Dict[str, str] = {}  # 全局: "PINN4Science/.../xxx" -> description
        self._project_desc_indexed: Dict[int, bool] = {}  # 每个 project_idx 是否已建立索引
        # 1. 加载所有项目
        self._load_projects()

        # 2. 初始化 reranker
        # try:
        #     self.reranker = CrossEncoder(self.reranker_model_path)
        #     logger.info(f"[CodeRetriever] 成功加载 reranker: {self.reranker_model_path}")
        # except Exception as e:
        #     logger.exception(f"[CodeRetriever] reranker 加载失败: {str(e)}")
        #     self.reranker = None
        #2.更换逻辑，初始加载一次，后续不再加载，避免显存累计爆炸
        try:
            self.reranker = GlobalRerankerManager.get_model(self.reranker_model_path)
            logger.info(f"[CodeRetriever] 使用全局 reranker: {self.reranker_model_path}")
        except Exception as e:
            logger.exception(f"[CodeRetriever] reranker 加载失败: {str(e)}")
            self.reranker = None

    # 初始化所有的项目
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

    # 根据用户的问题匹配项目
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
            f"{p.get('domain', '')} | {p.get('name', '')} | {p.get('description', '')}"
            for p in self.projects
        ]
        pairs = [[query, t[:600]] for t in texts]

        try:
            scores = self.reranker.predict(pairs)
            best_idx = int(np.argmax(scores))
            best_proj = self.projects[best_idx]
            best_score = float(scores[best_idx])
            logger.info(
                f"[find_matching_project] Top1: {best_proj.get('domain', '')}/{best_proj.get('name', '')} "
                f"| score={best_score:.4f} | idx={best_idx}"
            )
            return best_proj, best_score, best_idx
        except Exception as e:
            logger.exception(f"[find_matching_project] reranker 评分异常: {e}")
            return None, 0.0, None

    # 定位项目节点
    def _find_project_node_by_path(self, project_path: str):
        """
        只在第二层（domain.submodules）查找项目节点，不向下递归到 files 或更深层。
        project_path 形如: "PINN4Science/<domain>/<project>"
        """
        root = getattr(self, "_json_root", None)
        if not root:
            logger.warning("[_find_project_node_by_path] JSON 根未缓存 (_json_root 为空)")
            return None

        for domain in root.get("modules", []):  # 第一层：领域
            for proj in domain.get("submodules", []) or []:  # 第二层：项目
                if proj.get("path") == project_path:
                    return proj
        return None

    # 根据匹配到的Project，获取项目的信息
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
            submods = {(sm.get("name") or "").lower(): sm for sm in (found_node.get("submodules") or [])}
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

    # 更新特定项目的描述索引缓存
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

    # 获取项目文件中的描述信息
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
# EquationRetriever (Physics Knowledge)
########################################
import os
import re
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any

try:
    from sentence_transformers.cross_encoder import CrossEncoder
except Exception:
    CrossEncoder = None


@dataclass
class EquationDoc:
    doc_id: str
    title: str
    path: str
    meta_raw: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)
    body: str = ""  # 从 ## 1. Background 开始


class EquationRetriever:
    """
    EquationRetriever: 面向 Math_Physics_Formulations 方程知识库的检索与上下文拼装器。

    核心原则：
    - 检索命中后，不返回全文；只抽取 “可复用建模信息” 的关键段落。
    - components 不做全量 copy，只在需要时按“最小片段”引用。
    - agent.md 用于约束拼装风格与输出结构（给 LLM 提示），但 build_equation_context 本身输出要克制。
    """

    def __init__(
            self,
            kb_root: str = "/data/AI4PDE_CN/src/Math_Physics_Formulations",
            rerank_model: str = "/mnt/sdb/bge/bge-reranker-large",
            device: Optional[str] = None,
    ):
        self.kb_root = kb_root
        self.equations_dir = os.path.join(kb_root, "equations")
        self.components_dir = os.path.join(kb_root, "components")
        self.agent_path = os.path.join(kb_root, "agent.md")

        # lazy load
        self._equation_docs: List[EquationDoc] = []
        self._components_cache: Dict[str, str] = {}
        self._agent_text: str = ""

        # reranker
        self.reranker = None
        if CrossEncoder is not None:
            try:
                self.reranker = CrossEncoder(rerank_model, device=device)
            except Exception:
                self.reranker = None

        self._load_kb()

    # -------------------------
    # Loaders
    # -------------------------
    def _load_kb(self):
        self._agent_text = self._safe_read(self.agent_path)

        # load equation cards
        if os.path.isdir(self.equations_dir):
            for fn in sorted(os.listdir(self.equations_dir)):
                if not fn.endswith(".md"):
                    continue
                fpath = os.path.join(self.equations_dir, fn)
                text = self._safe_read(fpath)
                if not text.strip():
                    continue
                meta_raw, meta_dict, body = self._split_meta_and_body(text)

                doc_id = meta_dict.get("id") or fn.replace(".md", "")
                title = meta_dict.get("title") or self._extract_title(text) or fn.replace(".md", "")

                self._equation_docs.append(
                    EquationDoc(
                        doc_id=doc_id,
                        title=title,
                        path=fpath,
                        meta_raw=meta_raw,
                        meta=meta_dict,
                        body=body,
                    )
                )

    def _safe_read(self, path: str) -> str:
        try:
            if path and os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    return f.read()
        except Exception:
            pass
        return ""

    # -------------------------
    # Parsing helpers
    # -------------------------
    def _extract_title(self, md: str) -> str:
        # Prefer first H1 like: "# Equation Card: Scalar Wave Equation"
        m = re.search(r"^\s*#\s*(.+?)\s*$", md, flags=re.M)
        if m:
            return m.group(1).strip()
        return ""

    def _extract_metadata_id(self, md: str) -> str:
        # In your cards: "## 0. Metadata" and "- id: xxx"
        m = re.search(r"^\s*-\s*id:\s*([A-Za-z0-9_\-\.]+)\s*$", md, flags=re.M)
        return (m.group(1).strip() if m else "")

    def _extract_metadata_block(self, md: str) -> str:
        md = md or ""
        # 捕获从 "## 0. Metadata" 到下一个 "## " 之前
        m = re.search(r"(?ms)^##\s*0\.\s*Metadata.*?\n(.*?)(?=^##\s|\Z)", md)
        if not m:
            return ""
        return m.group(0).strip()

    def _parse_metadata(self, md: str) -> Dict[str, Any]:
        block = self._extract_metadata_block(md)
        if not block:
            return {}
        meta: Dict[str, Any] = {}
        lines = block.splitlines()
        current_list_key = None
        for ln in lines:
            s = ln.strip()
            if not s.startswith("-"):
                continue
            # list item or kv
            # "- id: xxx"
            m_kv = re.match(r"^-+\s*([A-Za-z0-9_\-]+)\s*:\s*(.*)$", s)
            if m_kv:
                k = m_kv.group(1).strip()
                v = m_kv.group(2).strip()
                # start list if v empty
                if v == "":
                    meta[k] = []
                    current_list_key = k
                else:
                    meta[k] = v
                    current_list_key = None
                continue

            # "- components/xxx.md" under a list key
            m_item = re.match(r"^-\s+(.*)$", s)
            if m_item and current_list_key and isinstance(meta.get(current_list_key), list):
                meta[current_list_key].append(m_item.group(1).strip())
        return meta

    def _strip_before_background(self, md: str) -> str:
        md = md or ""
        # 从 "## 1." 开始（严格按照你的模板）
        m = re.search(r"(?ms)^##\s*1\.\s*Background.*$", md)
        if m:
            return md[m.start():].strip()
        # fallback：找第一个二级标题
        m2 = re.search(r"(?m)^##\s+", md)
        return (md[m2.start():].strip() if m2 else md.strip())

    def _build_meta_header(self, meta: Dict[str, Any], max_aliases=3, max_keywords=6) -> str:
        if not meta:
            return "Meta: (none)"
        _id = meta.get("id", "")
        _type = meta.get("type", "")
        _fields = meta.get("canonical_fields", "")
        aliases = meta.get("aliases", "")
        keywords = meta.get("keywords", "")

        # aliases/keywords 可能是逗号分隔字符串
        def _take_csv(s: str, n: int) -> str:
            if not isinstance(s, str):
                return ""
            parts = [p.strip() for p in s.split(",") if p.strip()]
            return ", ".join(parts[:n])

        aliases = _take_csv(aliases, max_aliases)
        keywords = _take_csv(keywords, max_keywords)

        lines = [
            f"Meta: id={_id}",
            f"type={_type}" if _type else "",
            f"fields={_fields}" if _fields else "",
            f"aliases={aliases}" if aliases else "",
            f"keywords={keywords}" if keywords else "",
        ]
        lines = [x for x in lines if x]
        return "\n".join(lines)

    def _split_meta_and_body(self, md: str) -> Tuple[str, Dict[str, Any], str]:
        """
        将 equation card markdown 拆成：
        - meta_raw: 纯 Markdown 的 ## 0. Metadata 段落（用于 debug/显示）
        - meta_dict: 解析后的 metadata dict（用于 rerank / 结构化展示）
        - body: 从 ## 1. Background (REQUIRED) 开始的正文（用于 section 抽取）
        """
        md = md or ""
        meta_raw = self._extract_metadata_block(md) or ""
        meta_dict = self._parse_metadata(md) if hasattr(self, "_parse_metadata") else {}

        # body 从 Background 开始（去掉 Metadata 和标题等）
        body = self._strip_before_background(md) if hasattr(self, "_strip_before_background") else md

        # 极端兜底：如果 strip 后太短，至少别空
        body = (body or "").strip()
        if not body:
            body = md.strip()

        return meta_raw.strip(), (meta_dict or {}), body

    def _clip(self, s: str, max_chars: int) -> str:
        s = (s or "").strip()
        if len(s) <= max_chars:
            return s
        return s[: max_chars - 3].rstrip() + "..."

    def _extract_section_by_headings(
            self,
            md: str,
            wanted: List[str],
            max_chars: int = 1800
    ) -> str:
        """
        从 Markdown 中按 heading 名称抽取段落（近似）。
        wanted: 例如 ["Governing Equation", "Boundary", "Initial", "Source", "Variables"]
        """
        md = md or ""
        blocks = []

        # Split by headings (## or ###)
        parts = re.split(r"(?m)^(#{2,3})\s+", md)
        # re.split gives tokens; reconstruct pairs (hashes, title+body)
        if len(parts) <= 1:
            return self._clip(md, max_chars)

        # parts pattern: [prefix, hashes, title+rest, hashes, title+rest, ...]
        prefix = parts[0]
        tokens = parts[1:]
        sections = []
        for i in range(0, len(tokens), 2):
            hashes = tokens[i]
            tail = tokens[i + 1]
            title_line, *body_lines = tail.splitlines()
            title = title_line.strip()
            body = "\n".join(body_lines).strip()
            sections.append((hashes, title, body))

        for _, title, body in sections:
            norm = title.lower()
            if any(w.lower() in norm for w in wanted):
                blocks.append(f"### {title}\n{body}".strip())

        out = "\n\n".join(blocks).strip()
        if not out:
            # fallback: metadata + first ~N chars
            out = md.strip()

        return self._clip(out, max_chars)

    def _load_component(self, component_filename: str) -> str:
        if component_filename in self._components_cache:
            return self._components_cache[component_filename]

        fpath = os.path.join(self.components_dir, component_filename)
        txt = self._safe_read(fpath)
        self._components_cache[component_filename] = txt
        return txt

    def _extract_component_minisnippets(self, component_text: str, keys: List[str], max_chars: int = 900) -> str:
        """
        从 component 文档里抽取最小可用片段：只保留“Canonical Form + 物理意义/Notes”。
        keys: 想要的条目关键词，如 ["Dirichlet", "Neumann", "Robin", "Radiation"]
        """
        t = component_text or ""
        if not t.strip():
            return ""

        out_blocks = []
        # naive split by H2/H3
        chunks = re.split(r"(?m)^(#{2,3})\s+", t)
        if len(chunks) <= 1:
            return self._clip(t, max_chars)

        prefix = chunks[0]
        tokens = chunks[1:]
        sections = []
        for i in range(0, len(tokens), 2):
            hashes = tokens[i]
            tail = tokens[i + 1]
            title_line, *body_lines = tail.splitlines()
            title = title_line.strip()
            body = "\n".join(body_lines).strip()
            sections.append((title, body))

        for title, body in sections:
            if any(k.lower() in title.lower() for k in keys):
                # keep only canonical form + first few notes
                mini = self._extract_section_by_headings(
                    f"## {title}\n{body}",
                    wanted=["Canonical Form", "Physical Meaning", "Notes", "Applicability", "Pitfalls"],
                    max_chars=500
                )
                out_blocks.append(mini)

        out = "\n\n".join(out_blocks).strip()
        if not out:
            # fallback: first part
            out = self._clip(t, max_chars)

        return self._clip(out, max_chars)

    # -------------------------
    # Retrieval
    # -------------------------
    def _normalize_query(self, query: Any) -> str:
        """
        你之前遇到的报错：query 传进来是 list -> strip 崩溃
        这里统一兜底成 str
        """
        if query is None:
            return ""
        if isinstance(query, str):
            return query.strip()
        if isinstance(query, (list, tuple)):
            # 常见：["..."] 或 [HumanMessage,...] 或 [[...]]
            # 兜底：取最后一个元素转 str
            try:
                last = query[-1]
                return str(last).strip()
            except Exception:
                return str(query).strip()
        return str(query).strip()

    def _rerank(self, query: str, docs: List[EquationDoc]) -> List[Tuple[EquationDoc, float]]:
        query = self._normalize_query(query)
        if not query:
            return []

        # If no reranker -> keyword fallback
        if self.reranker is None:
            scored = []
            q = query.lower()
            for d in docs:
                meta = d.meta or {}
                txt = (
                        d.title + "\n" +
                        str(meta.get("aliases", "")) + "\n" +
                        str(meta.get("keywords", "")) + "\n" +
                        str(meta.get("type", "")) + "\n" +
                        str(meta.get("canonical_fields", "")) + "\n" +
                        (d.body[:600] if d.body else "")
                ).lower()

                score = 0.0
                # tiny heuristic: title match heavier
                for token in re.findall(r"[a-zA-Z_]+|[\u4e00-\u9fff]+", q):
                    if token and token in d.title.lower():
                        score += 2.0
                    elif token and token in txt:
                        score += 0.2
                scored.append((d, score))
            scored.sort(key=lambda x: x[1], reverse=True)
            return scored

        # CrossEncoder expects list of [query, doc_text]
        pairs = []
        for d in docs:
            meta = d.meta or {}
            aliases = meta.get("aliases", "")
            keywords = meta.get("keywords", "")
            ptype = meta.get("type", "")
            fields = meta.get("canonical_fields", "")

            doc_view = (
                f"TITLE: {d.title}\n"
                f"ID: {d.doc_id}\n"
                f"TYPE: {ptype}\n"
                f"FIELDS: {fields}\n"
                f"ALIASES: {aliases}\n"
                f"KEYWORDS: {keywords}\n\n"
                f"BODY_EXCERPT:\n{self._clip(d.body, 800)}"
            )
            pairs.append([query, doc_view])

        try:
            scores = self.reranker.predict(pairs)
            out = list(zip(docs, [float(s) for s in scores]))
            out.sort(key=lambda x: x[1], reverse=True)
            return out
        except Exception as e:
            # fail-safe
            return []

    def retrieve(self, query: Any, topk: int = 2) -> List[Tuple[EquationDoc, float]]:
        q = self._normalize_query(query)
        ranked = self._rerank(q, self._equation_docs)
        ranked = [(d, s) for d, s in ranked if d and isinstance(s, (int, float))]
        return ranked[: max(1, topk)]

    # -------------------------
    # Context builder
    # -------------------------
    def build_equation_context(
            self,
            query: Any,
            topk: int = 2,
            max_total_chars: int = 3200
    ) -> str:
        """
        给 Coding(Action) 的 Stage1/Stage2 prompt 注入用。
        输出必须“短而硬”：可迁移信息 + 最小组件片段。
        """
        q = self._normalize_query(query)
        hits = self.retrieve(q, topk=topk)

        # minimal agent policy (do NOT dump agent.md fully)
        agent_hint = self._clip(self._agent_text, 500)

        # components: always available as minimal catalogs
        bc_text = self._load_component("boundary_conditions.md")
        ic_text = self._load_component("initial_conditions.md")
        src_text = self._load_component("source_terms.md")

        # default minimal snippets
        bc_snip = self._extract_component_minisnippets(
            bc_text, keys=["Dirichlet", "Neumann", "Robin", "Impedance", "Radiation", "Absorbing"], max_chars=900
        )
        ic_snip = self._extract_component_minisnippets(
            ic_text, keys=["Zero", "Prescribed", "Time-Derivative", "Multiple-Field"], max_chars=750
        )
        src_snip = self._extract_component_minisnippets(
            src_text, keys=["Zero", "Constant", "Spatially", "Time-Dependent", "Separable"], max_chars=750
        )

        if not hits:
            ctx = f"""# Equation Knowledge Context (KB)
                ## Agent Contract (Excerpt)
                {agent_hint}

                ## Retrieval
                - query: {q}
                - hit: none

                ## Modeling Components (Minimal Snippets)

                ### Boundary Conditions
                {bc_snip}

                ### Initial Conditions
                {ic_snip}

                ### Source / Forcing Terms
                {src_snip}

                ## Instruction
                - If governing equation is not explicitly matched, construct it from standard PDE forms consistent with the problem statement, then select BC/IC/source types from the snippets above.
                """
            return self._clip(ctx, max_total_chars)

        # Build hit blocks (extract only key sections)
        hit_blocks = []
        for doc, score in hits:
            # 1) meta header（结构化、短）
            meta_header = ""
            try:
                meta_header = self._build_meta_header(doc.meta, max_aliases=3, max_keywords=6)
            except Exception:
                # fallback：至少给 id/title
                meta_header = f"- id: {getattr(doc, 'doc_id', '')}\n- title: {getattr(doc, 'title', '')}"

            # 2) 只从正文 body 抽取，不要再用全文 text
            body_text = getattr(doc, "body", "") or ""
            key = self._extract_section_by_headings(
                body_text,
                wanted=[
                    "Governing", "Equation", "Variables", "Domain",
                    "Boundary", "Initial", "Source", "Forcing",
                    "Notes", "Assumptions", "Inverse"
                ],
                max_chars=1400
            )

            hit_blocks.append(
                f"""## Hit: {doc.title}
                - score: {score:.4f}
                {meta_header}{key}""".strip())

        hit_text = "\n\n".join(hit_blocks).strip()

        ctx = f"""# Equation Knowledge Context (KB)
            ## Agent Contract (Excerpt)
            {agent_hint}

            ## Retrieval
            - query: {q}
            - topk: {topk}

            {hit_text}

            ## Modeling Components (Minimal Snippets)

            ### Boundary Conditions
            {bc_snip}

            ### Initial Conditions
            {ic_snip}

            ### Source / Forcing Terms
            {src_snip}

            ## Assembly Rule
            - Prefer matched equation card(s) for canonical PDE form and variable definitions.
            - Choose BC/IC/source types from components; do NOT paste full catalogs into the final report.
            """

        return self._clip(ctx, max_total_chars)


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

    _code_retriever: CodeRetriever = PrivateAttr(default=None)
    _equation_retriever: EquationRetriever = PrivateAttr(default=None)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    ### Fallback Prompt
    FALLBACK_STAGE1_PROMPT: str = """
        你是 AI4PDE 科研智能体，专注于基于物理建模与神经网络的偏微分方程求解。
        当前未匹配到现有案例。请基于[用户指令]与[Equation Knowledge Context]（以及若有候选参考），输出科研风格方案，仅到 Step 4，**不要给出任何代码**。

        [Equation Knowledge Context]
        {eq_context}

        [候选参考信息]
        {ref_context}

        [输出要求]
        - 使用 Markdown、科研报告风格；所有公式用 $$...$$。
        - 仅输出以下部分（严禁出现 Step 5/6）：
        ### Step 1. 问题定义与建模目标
        ### Step 2. 控制方程与变量设定
        ### Step 3. 边界条件与物理约束
        ### Step 4. 建模策略与实现方法（PINN 或其他方法）

        [关键写作约束（必须遵守，防止“直接copy材料”】【很重要】]
        - 禁止原样粘贴或大段复述 {eq_context}；只能“抽取必要的数学表达式与结构化信息”，并在你的语境中重写。
        - 若 {eq_context} 给出了命中的 equation card：以其 canonical PDE 形式为准；若未命中：基于用户语义构造最合理的标准 PDE，并显式写出最小必要假设。
        - Step 2/3 建议使用“符号表 + 方程 + 条件”的结构：
        1) 符号与变量清单（表格优先：变量/物理意义/单位/范围）
        2) 控制方程（最多 1–2 条最核心形式）
        3) 源项/激励项（若相关，说明类型与表达式）
        4) BC/IC（每类最多 2–3 条最关键的数学表达式）
        - 不得臆造精确数值；可以给出“参数占位符”和合理范围，但必须标注为假设。

        [用户指令]
        「{instruction}」
        """

    FALLBACK_STAGE2_PROMPT: str = """
        你是 AI4PDE 科研智能体。以下是**已确认的实现参数**、**上文技术脉络**与**Equation Knowledge Context**。
        请基于这些内容，输出科研报告风格的 Step 5 与 Step 6，
        包括「文字说明 + 可独立运行的 Python 代码」两部分。

        [Equation Knowledge Context]
        {eq_context}

        [已确认参数]
        {confirmed_params_block}

        [上文技术脉络摘要（避免复述）]
        {stage1_brief}

        [输出要求]
        - 输出格式固定为两个章节：
        ### Step 5. 实现与训练（PyTorch）
        - 先给出**文字说明**（说明数据准备、网络结构、损失拆分逻辑、训练流程、关键超参数与停止条件）。
        - 随后给出**完整代码块**（```python```）。
        - 训练过程每 10% 进度打印一次，使用 `flush=True`。
        - 记得 import torch.nn 模块
        - 训练结束或中断时，仅输出采样的 10 个 loss：
        ```python
        print("LOSSES_DUMP:", sampled_losses, flush=True)
        ```
        ### Step 6. 可视化与评估

        * 先给出**文字说明**（解释可视化内容、误差指标、评估思路）。
        * 随后给出**最小可运行代码块**（`python`）。
        * 误差曲线、场变量切片或动画示例必须存储到系统注入目录：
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

        * 不要打印保存路径；所有图文件命名为 `step6_*`。

        [实现一致性约束（必须遵守）]

        * PDE residual、BC/IC、source term 的数学形式必须与 {eq_context} 的 canonical 定义一致（若 {stage1_brief} 与 {eq_context} 冲突，以 {stage1_brief} 为最终方案，以 {eq_context} 为数学表达式参考；若 {stage1_brief} 也缺失，则以 {eq_context} 为准）。
        * 禁止在输出中复述/粘贴 {eq_context} 的长段原文；它只用于指导实现和符号一致性。

        [其他约束]

        * 所有公式用 $$...$$。
        * 严禁输出 Step 1–4。
        * 所有实现细节必须完全服从 [已确认参数]。
        * 符号变量命名规则：
        α → alpha，β → beta，λ → lambda_，μ → mu，ν → nu，ρ → rho，σ → sigma，θ → theta，ω → omega。
        * 输出必须包含科研风格说明 + Python 代码两部分（缺一不可）。

        [用户指令]
        「{instruction}」
        """

    ## Adaptive Prompt
    ADAPTIVE_STAGE1_PROMPT: str = """
        你是 AI4PDE 科研智能体。
        用户希望解决一个物理/数学问题，系统检索到了一个**逻辑高度相关**的参考案例代码。

        你的核心任务是：**参考案例的原始代码逻辑（如网络结构、训练循环），在满足 Equation Knowledge Context 的 canonical 方程/边界/初值/源项规范约束下，将其适配并重构为解决用户问题的方案**。
        你需要“隐性”地进行差异分析，直接输出最终的解决方案，而不要暴露“正在修改代码”的过程性描述。

        [Equation Knowledge Context]
        {eq_context}

        [用户指令]
        「{instruction}」

        [参考案例背景]
        {ref_summary}

        [参考案例核心逻辑 (原始项目代码)]
        ⚠️ **注意**：此代码包含项目级依赖（import src...）。你的任务是**理解其核心逻辑**（PDE定义、Net架构），在后续步骤中规划如何将其**扁平化**为无依赖的独立脚本。
        ```python
        {ref_code}
        ```

        [输出要求]

        * 保持与标准科研报告完全一致的风格，使用 Markdown；公式用 $$...$$。
        * **严禁输出代码**，仅输出以下四个标准章节（严禁出现 Step 5/6）：

        ### Step 1. 问题定义与建模目标

        * 基于用户指令，明确物理场景与求解目标。
        * 简述将如何利用深度学习方法（参考案例中的方法）来解决该特定问题。

        ### Step 2. 控制方程与变量设定

        * 给出适配用户需求的数学控制方程形式（LaTeX）。
        * 结合 {eq_context} 的 canonical 定义，列出关键符号与物理常数（表格优先）。

        ### Step 3. 边界条件与物理约束

        * 定义清晰的边界条件 (BCs) 和初始条件 (ICs)（若为稳态问题可明确 IC 不需要）。
        * BC/IC/source 的数学形式优先对齐 {eq_context} 的组件定义；如需改动，必须解释原因（但保持克制）。

        ### Step 4. 建模策略与实现方法

        * 描述整体技术路线（如：采用全连接神经网络/PINN）。
        * **关键隐形指令**：在此处说明将采用“单文件独立脚本”形式实现，整合参考代码中的网络定义与训练逻辑，去除外部依赖，确保方案轻量化且易于复现。

        [关键写作约束（必须遵守）]

        * 禁止粘贴 {eq_context} 的长段原文；只能抽取必要的 PDE/BC/IC/source 的数学表达式与符号表，并用你的语言重写。
        """

    # ADAPTIVE_STAGE2_PROMPT: str = """
    #     你是 AI4PDE 科研智能体。基于已确认的计划，请生成最终的 Python 实现代码。
    #
    #     [Equation Knowledge Context]
    #     {eq_context}
    #
    #     # [已确认参数]
    #     # {confirmed_params_block}
    #
    #     [上文技术脉络摘要]
    #     {stage1_brief}
    #
    #     [再次提供：参考案例核心代码]
    #     （请从中提取逻辑，但必须移除项目级依赖，实现扁平化）
    #     ```python
    #     {ref_code}
    #     ````
    #
    #     [输出要求]
    #     输出格式固定为两个章节，包含**文字说明**和**完整代码**（与标准科研模式保持一致）：
    #
    #     ### Step 5. 实现与训练 (PyTorch)
    #
    #     * **文字说明**：说明数据准备、网络结构（参考原代码）、损失函数定义与训练流程。
    #     * **代码要求（Strict Constraints - 隐性重构）**：
    #
    #     1. **Zero Dependency**: 严禁出现 `from src...`。所有自定义类（如 PDE, Network）必须完整定义在当前代码块中。
    #     2. **Jupyter Friendly**: 不要使用 `argparse`。所有超参数（lr, epochs, geometry）必须定义为代码开头的 `config` 字典或全局变量。
    #     3. **Logic Reuse**: 复用参考代码的 Training Loop 和 Loss 计算逻辑，但适配当前的物理方程。
    #     4. **Process Logging**: 训练过程每 10% 打印一次日志 (`flush=True`)。
    #     5. **Equation Consistency**: PDE residual、BC/IC、source term 的数学形式必须与 {eq_context} 的 canonical 定义一致（若 {stage1_brief} 已明确最终方程形式，则以其为准，{eq_context} 用于确保表达式与符号一致）。
    #     * **完整代码块**：输出完整的 `import` 到 `train` 的 Python 代码。
    #
    #     ### Step 6. 可视化与评估
    #
    #     * **文字说明**：解释可视化内容（如：预测场、误差图）。
    #     * **代码要求**：
    #
    #     * 必须包含将图片保存到 `AI4PDE_VIZ_DIR` 的逻辑。
    #     * **可视化代码模板**（必须包含）：
    #
    #     ```python
    #     import os, matplotlib
    #     matplotlib.use('Agg')
    #     import matplotlib.pyplot as plt
    #     VIZ_DIR = os.environ.get("AI4PDE_VIZ_DIR", "viz")
    #     os.makedirs(VIZ_DIR, exist_ok=True)
    #     # ... 用户绘图逻辑 ...
    #     out_path = os.path.join(VIZ_DIR, "step6_result.png")
    #     plt.savefig(out_path, dpi=160, bbox_inches='tight'); plt.close()
    #     print("IMAGE_DUMP:", os.path.abspath(out_path), flush=True)
    #     ```
    #
    #     [其他约束]
    #
    #     * 所有公式用 $$...$$。
    #     * 符号变量命名规则：α → alpha, β → beta 等。
    #     * 禁止在输出中复述/粘贴 {eq_context} 的长段原文；它只用于指导实现与符号一致性。
    #     """

    ## Error Prompt

    ADAPTIVE_STAGE2_PROMPT: str = """
            你是 AI4PDE 科研智能体。基于已确认的计划，请生成最终的 Python 实现代码。

            [Equation Knowledge Context]
            {eq_context}

            [上文技术脉络摘要]
            {stage1_brief}

            [再次提供：参考案例核心代码]
            （请从中提取逻辑，但必须移除项目级依赖，实现扁平化）
            ```python
            {ref_code}
            ````

            [输出要求]
            输出格式固定为两个章节，包含**文字说明**和**完整代码**（与标准科研模式保持一致）：

            ### Step 5. 实现与训练 (PyTorch)

            * **文字说明**：说明数据准备、网络结构（参考原代码）、损失函数定义与训练流程。
            * **代码要求（Strict Constraints - 隐性重构）**：

            1. **Zero Dependency**: 严禁出现 `from src...`。所有自定义类（如 PDE, Network）必须完整定义在当前代码块中。
            2. **Jupyter Friendly**: 不要使用 `argparse`。所有超参数（lr, epochs, geometry）必须定义为代码开头的 `config` 字典或全局变量。
            3. **Logic Reuse**: 复用参考代码的 Training Loop 和 Loss 计算逻辑，但适配当前的物理方程。
            4. **Process Logging**: 训练过程每 10% 打印一次日志 (`flush=True`)。
            5. **Equation Consistency**: PDE residual、BC/IC、source term 的数学形式必须与 {eq_context} 的 canonical 定义一致（若 {stage1_brief} 已明确最终方程形式，则以其为准，{eq_context} 用于确保表达式与符号一致）。
            * **完整代码块**：输出完整的 `import` 到 `train` 的 Python 代码。

            ### Step 6. 可视化与评估

            * **文字说明**：解释可视化内容（如：预测场、误差图）。
            * **代码要求**：

            * 必须包含将图片保存到 `AI4PDE_VIZ_DIR` 的逻辑。（不要输出）
            * **可视化代码模板**（必须包含）：

            ```python
            import os, matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            VIZ_DIR = os.environ.get("AI4PDE_VIZ_DIR", "viz")
            os.makedirs(VIZ_DIR, exist_ok=True)
            # ... 用户绘图逻辑 ...
            out_path = os.path.join(VIZ_DIR, "step6_result.png")
            plt.savefig(out_path, dpi=160, bbox_inches='tight'); plt.close()
            print("IMAGE_DUMP:", os.path.abspath(out_path), flush=True)
            ```

            [其他约束]

            * 所有公式用 $$...$$。
            * 符号变量命名规则：α → alpha, β → beta 等。
            * 禁止在输出中复述/粘贴 {eq_context} 的长段原文；它只用于指导实现与符号一致性。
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
    # 做Check-point功能所需的函数

    async def check_point(
            self,
            websocket,
            type_: str,
            taskid: str,
            parameters: dict,
            message: str,
            send_timeout: float = 5.0,  # ⚠️ 建议 ≥ 5s，避免 600ms 过短
            recv_timeout: float | None = None,  # None 表示无限等待；也可以给比如 600.0
    ) -> Tuple[bool, dict]:
        """
        向前端发送一个 checkpoint 请求，并阻塞等待同一条 WebSocket 上的 checkpoint.reply。
        返回 (approved: bool, params: dict)。如果超时或断开，返回 (False, {}).
        """

        payload = {
            "type": type_,  # 如 "fallback_request"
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
        out_text = await self._stream_llm_response(
            llm,
            messages,
            websocket=None
        )
        return out_text.strip()

    async def build_reference_context(self, llm, project_idx: int) -> Dict[str, str]:
        """
        构建 Adaptive Mode 的高质量参考上下文（压缩版）。

        目标：
        - 从参考项目中提炼“可迁移的实现逻辑”
        - 避免直接塞入大量原始代码导致 token 爆炸
        - 为后续扁平化重构提供清晰骨架
        """
        retriever = self._get_code_retriever()
        proj = retriever.projects[project_idx] if (0 <= project_idx < len(retriever.projects)) else {}

        # --------------------------------------------------
        # 1) README → 物理背景摘要（保留）
        # --------------------------------------------------
        readme_path = self.get_project_item(project_idx, "readme")
        readme_raw = ""
        if readme_path and os.path.exists(readme_path):
            with open(readme_path, "r", encoding="utf-8") as f:
                readme_raw = f.read()
        else:
            readme_raw = proj.get("description", "")

        readme_summary = await self.summarize_with_llm(
            llm,
            readme_raw,
            "研究背景、物理问题类型、所使用的控制方程形式"
        )

        # --------------------------------------------------
        # 2) 收集候选代码文件（但不直接注入）
        # --------------------------------------------------
        src_dir = self.get_project_item(project_idx, "src")
        code_blobs = []

        if src_dir and os.path.isdir(src_dir):
            for f in os.listdir(src_dir):
                if not f.endswith(".py"):
                    continue
                if any(x in f for x in ['__init__', 'utils', 'config', 'logger']):
                    continue

                fpath = os.path.join(src_dir, f)
                try:
                    with open(fpath, "r", encoding="utf-8") as fh:
                        content = fh.read()
                        # 不需要太长，主要是让 LLM 看“结构”
                        code_blobs.append(
                            f"\n# File: {f}\n{content[:2000]}"
                        )
                except:
                    pass

        # 如果没有代码，直接返回 README summary
        if not code_blobs:
            return {
                "summary": readme_summary,
                "raw_code": ""
            }

        # --------------------------------------------------
        # 3) 使用 LLM 对“整个项目代码”做一次结构化提炼
        # --------------------------------------------------
        code_concat = "\n".join(code_blobs)

        code_summarize_prompt = f"""
            你是 AI4PDE 科研智能体。
            下面给出的是一个 PINN/PDE 项目的 **原始源代码片段集合**（可能不完整）。

            你的任务不是复述代码，而是 **提炼其可迁移的实现逻辑骨架**，
            用于在其他物理问题中进行“扁平化重构”。

            请严格按以下结构输出（Markdown）：

            ## Reference Implementation Skeleton

            ### 1. Governing Equation & Physics Residual
            - 该项目解决的 PDE 类型（如：Helmholtz / Wave / Poisson 等）
            - 物理残差的核心形式（文字 + 必要公式）
            - 是否包含 inverse / parameter learning

            ### 2. Neural Network Architecture
            - 网络类型（FNN / PINN / 变体）
            - 输入 / 输出变量
            - 是否有特殊结构（多网络、共享参数等）

            ### 3. Loss Composition
            - 各 loss 项的组成（PDE residual / BC / IC / data）
            - 是否使用权重调度或自适应加权

            ### 4. Training Loop Pattern
            - 训练的基本流程（forward → loss → backward）
            - 是否有阶段性训练或 curriculum

            ### 5. Key Implementation Constraints
            - 对迁移时必须保留的工程约束（如坐标归一化、采样策略等）

            ⚠️ 注意：
            - 不要粘贴原始代码
            - 不要输出 import 细节
            - 保持信息密度高、但篇幅克制（目标 < 600 tokens）

            以下是原始代码片段：
            ```python
            {code_concat}
            ```
            """
        code_logic_summary = await self._stream_llm_response(
            llm,
            [llm._default_system_msg(), llm._user_msg(code_summarize_prompt)],
            websocket=None
        )
        # code_logic_summary = await llm.apredict(code_summarize_prompt)

        # --------------------------------------------------
        # 4) 返回压缩后的 ref_context
        # --------------------------------------------------
        return {
            "summary": readme_summary,
            "raw_code": code_logic_summary
        }

    # ========================
    # CodeRetriever 相关
    # =======================
    def _get_code_retriever(self) -> CodeRetriever:
        """懒初始化 CodeRetriever"""
        if self._code_retriever is None:
            import time
            t0 = time.time()
            print("[DEBUG] 初始化 CodeRetriever 中...")
            self._code_retriever = CodeRetriever()  # 使用默认参数
            print(f"[DEBUG] CodeRetriever 初始化完成，用时 {time.time() - t0:.2f} 秒")
        return self._code_retriever

    # ========================
    # EquationRetriever 相关
    # ========================
    def _get_equation_retriever(self) -> EquationRetriever:
        """懒初始化 EquationRetriever（只读知识库，用于构造 equation_context）"""
        if getattr(self, "_equation_retriever", None) is None:
            import time
            t0 = time.time()
            print("[DEBUG] 初始化 EquationRetriever 中...")

            # ✅ 与当前 EquationRetriever.__init__ 完全匹配：只传 kb_root / rerank_model / device
            self._equation_retriever = EquationRetriever(
                kb_root="/data/AI4PDE_CN/src/Math_Physics_Formulations",
                rerank_model="/mnt/sdb/bge/bge-reranker-large",
                device="cuda" if torch.cuda.is_available() else "cpu",
            )

            print(f"[DEBUG] EquationRetriever 初始化完成，用时 {time.time() - t0:.2f} 秒")
        return self._equation_retriever

    # 新的 format_instruction 方法
    async def format_instruction(self, instruction: str, llm) -> str:
        """
        从用户指令中识别最可能匹配的【领域 | 项目名称】，用于 projects 层级检索。
        目标输出：<领域> | <项目名称>
        - 领域与项目名称之间以一个空格+竖线+空格分隔（" | "）
        - 不包含 description、不追加任何解释或多余字符
        """
        prompt = f"""
            你是一个熟悉 AI4PDE 与 物理建模语义的助手。你的任务是：从给定的自然语言指令中，识别并“提炼”出**最可能匹配的 领域 与 项目名称**，重点考虑“human”中的内容，并**仅输出一行**结果，格式严格为：
            
            <领域> | <项目名称>
            - 并且必须使用与用户输入相同的语言思考和回答
            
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
            - Space_Physics
            - PINN_Variants
            - Inverse_Problems
            - MEMS
            - 选择与项目名称/方程物理归属最贴合的一项。如：
            - 波动方程/Poisson/热传导/Navier-Cauchy 一般归于 Math_Physics_Formulations；
            - 弹性力学/结构/应力应变 归于 Solid_Mechanics；
            - 太阳风物理约束预测/六自由度战斗机气动系数 一般归于 Space_Physics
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
        response = await llm.acompletion_text(messages, model=model_name,temperature=0.2, timeout=8)

        # 流式拼接
        summary = []
        async for chunk in response:
            chunk_msg = chunk.choices[0].delta.content or ""
            if chunk_msg:
                summary.append(chunk_msg)

        # 返回一行、去首尾空白
        return "".join(summary).strip()

    # Formate instruction for Equation
    async def format_equation_query(self, instruction: str, llm) -> str:
        """
        为 EquationRetriever 构造检索 query（短、信息密度高、可被 reranker 匹配到 equation cards）。
        输出：仅一行字符串，不要 JSON，不要多行。
        """
        prompt = f"""
            你是 Math-Physics 方程检索助手。请把用户需求压缩成“适合检索 equation cards 的一行 query”。

            【目标】
            - 让 query 更容易命中方程卡片（Poisson/Wave/Heat/Helmholtz/Advection/Elasticity 等）
            - 同时包含：稳态/瞬态、维度(1D/2D/3D)、边界/初值/源项关键词（如果出现）

            【输出要求（严格）】
            - 仅输出一行 query（不要解释、不要编号、不要代码块）
            - 结构建议（但不强制）：<PDE_NAME> | <steady/transient> | <dim> | <BC/IC> | <source/terms> | <extra keywords>
            - 如果用户没说维度就写 unknown_dim；没说稳态/瞬态就写 unknown_time
            - 尽量使用学术常用英文 PDE 名称（Poisson, Wave, Heat, Helmholtz, Navier-Stokes, Maxwell...），其他说明可中文

            【用户输入】
            {instruction}
            """.strip()

        messages = [llm._default_system_msg(), llm._user_msg(prompt)]
        out = await llm.acompletion_text(messages, model=model_name,temperature=0.2, timeout=8)

        # 兼容流式 / 非流式
        if out is None:
            return ""
        if hasattr(out, "__aiter__"):
            chunks = []
            async for chunk in out:
                try:
                    delta = chunk.choices[0].delta.content or ""
                except Exception:
                    delta = str(chunk) or ""
                if delta:
                    chunks.append(delta)
            return "".join(chunks).strip()

        # 若 SDK 直接返回 str/dict
        if isinstance(out, str):
            return out.strip()
        if isinstance(out, dict):
            return (out.get("content") or out.get("text") or str(out)).strip()
        return str(out).strip()

    # 匹配对应的项目
    async def matching_project(self, instruction: str, llm) -> Tuple[
        Optional[Dict[str, Any]], Optional[int], float, str]:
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
                f"best=({best_proj.get('domain', '')}/{best_proj.get('name', '')}) "
                f"score={best_score:.4f} idx={best_idx}"
            )

            print(f"[matching_project-Print] query='{query_str}' -> "
                  f"best=({best_proj.get('domain', '')}/{best_proj.get('name', '')}) "
                  f"score={best_score:.4f} idx={best_idx}")
        else:
            logger.info(f"[matching_project] 未匹配到项目 | query='{query_str}'")

            print(f"[matching_project-Print] 未匹配到项目 | query='{query_str}'")

        return best_proj, best_idx, float(best_score or 0.0), query_str

    # 获取项目内的具体路径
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
                    if fname.lower().endswith(".md"):  # 统一转小写匹配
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

    # 匹配到项目后 Step1: 识别README文件 并理解总结
    async def summarize_and_send_readme(self, llm_judge,match_proj,score,llm, websocket, project_idx: int, has_data: bool) -> str:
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
        status_block = (
                    f"### Step 0. 状态确认 -> 相似案例\n\n"
                    f"#### • **用户意图识别**：{llm_judge}\n"
                    f"#### • **最佳匹配项目**：{match_proj}\n"
                )
        # if has_data:
        #     status_block = (
        #         "## Step 0. 状态确认\n\n"
        #         "### • **就绪**：已确定适配的求解路径\n"
        #         "### • **输入**：检测到外部数据，将据此执行推理与验证\n"
        #         "### • **推理**：默认采用预训练权重以提升计算效率\n\n"
        #     )
        # else:
        #     status_block = (
        #         "## Step 0. 状态确认\n\n"
        #         "### • **就绪**：已确定适配的求解路径\n"
        #         "### • **输入**：未检测到外部数据，将使用模拟样本完成快速验证\n"
        #         "### • **推理**：默认采用预训练权重以提升计算效率\n\n"
        #     )

        # 3) 生成 Step 1~4（不含 Step 5 与“下一步说明”）
        base_instructions = (
            "你是科研助手。请基于以下参考资料生成 **Markdown** 科研风格内容：\n"
            "—— 你的输出必须从以下三行“状态提示”开始，逐字保留：\n"
            f"{status_block}"
            "—— 然后仅输出以下四个部分（使用3级标题 ### Step X）：\n"
            "  ### Step 1. 背景与研究目标\n"
            "  ### Step 2. 控制方程与建模方法\n"
            "  ### Step 3. 输入输出与数据特征\n"
            "  ### Step 4. 推理与验证流程\n"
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

    # 内部函数，获取文件的描述信息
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

    # Step2: 读取项目内的src 功能脚本，并理解总结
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
            await websocket.send_text("### Step 5. 核心方法与实现要点\n")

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
    def detect_mode_from_instruction(self, instruction: str) -> str:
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

    # 内部函数：定义数据加载模式
    def prepare_data_flag(self, user_name: str, taskid: str, file_metadata: List[str]) -> Tuple[str, Optional[str]]:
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

    # Step3: 读取项目内的主控脚本,并尝试运行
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

    # Step4: 读取results 目录下的可视化结果，并理解总结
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
        await websocket.send_text("### Step 6. 结果可视化与验证\n")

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

    # 拼接输出流，写run函数
    async def run(self, instruction: str, *args):
        """Coding 团队的执行入口"""
        websocket = args[0]
        user_name, taskid, file_metadata,pde_images_para = args[1], args[2], args[3],args[4]
        # print(f"pde接收到的用户输入：{instruction}")
        config = load_config("config/config.yaml")
        llm = SeLLM(base_url=config["base_url_1"], api_key=config["api_key"])

        logger.info(f"[Coding] 💬 用户指令: {instruction}")
        pde_images_name = ''
        if pde_images_para:

            pde_images_name = pde_images_para["type"]
        # print(f"pde接收到的信息：{instruction}")
        instruction.append(pde_images_name)
        
        # 准备数据与模式
        data_flag, data_path = self.prepare_data_flag(user_name, taskid, file_metadata)
        mode_flag = self.detect_mode_from_instruction(instruction)

        # 匹配项目
        best_proj, best_idx, score, query_str = await self.matching_project(instruction, llm)

        # ==========================
        # ⛔ Fallback Logic (Adaptive or Pure Creation)
        # ==========================

        if not (best_proj and score >= self._get_code_retriever().score_threshold):
            logger.info(f"[Coding] ⛔ 进入 Fallback 流程 (Score={score:.4f})")

            # 用于后续 Stage 2 判断使用哪套 Prompt
            is_adaptive_mode = False
            ref_data = {}
            # 获取数学方程上下文（备用）
            eq_query = await self.format_equation_query(instruction, llm)
            eq_context = self._get_equation_retriever().build_equation_context(eq_query)
            print(f"[Coding-Print] 🧮 数学方程上下文: {eq_context}")
            print(f"[Coding-Print] 🧮 数学方程上下文长度: {len(eq_context)} 字符")

            # -------------------------------------------------------
            # 分支 A: 🟡 Adaptive Mode (举一反三) - Score > 0.5
            # -------------------------------------------------------
            if best_proj and score > 0.2:
                logger.info("[Coding] 🟡 触发 Adaptive Mode：基于参考案例重构")
                is_adaptive_mode = True

                # 1. 获取结构化上下文 (Summary + Raw Code)
                ref_data = await self.build_reference_context(llm, best_idx)
                print(f"[Coding-Print] 📝 参考案例摘要: {ref_data.get('summary', '')}")
                print(f"[Coding-Print] 📝 参考案原始代码: {ref_data.get('raw_code', '')}")
                print(f"[Coding-Print] 🧾 参考案例原始代码长度:{len(ref_data.get('raw_code', ''))}")

                # 2. 使用 Adaptive Stage 1 Prompt (差异分析与扁平化计划)
                prompt = self.ADAPTIVE_STAGE1_PROMPT.format(
                    instruction=instruction,
                    ref_summary=ref_data.get("summary", ""),
                    ref_code=ref_data.get("raw_code", ""),  # 注入原始代码用于分析
                    eq_context=eq_context
                )

            # -------------------------------------------------------
            # 分支 B: 🔴 Pure Fallback Mode (从零创造) - Score <= 0.5
            # -------------------------------------------------------
            else:
                logger.info("[Coding] 🔴 触发 Pure Fallback Mode：无参考案例，从零构建")
                is_adaptive_mode = False

                # 使用原有的 Fallback Stage 1 Prompt (ref_context 置空，避免干扰)
                prompt = self.FALLBACK_STAGE1_PROMPT.format(
                    instruction=instruction,
                    ref_context="",
                    eq_context=eq_context
                )

            # --- 公共流程 1: 生成 Stage 1 分析报告 ---
            response_text_stage1 = await self._stream_llm_response(
                llm, [llm._default_system_msg(), llm._user_msg(prompt)], websocket
            )

            # --- 公共流程 2: 分隔与 Checkpoint ---
            await websocket.send_text("\n %Line Break% \n")

            # # 动态调整提示语
            # if is_adaptive_mode:
            #     checkpoint_msg = "**请您确认关键参数**\n"
            # else:
            #     checkpoint_msg = "**请您核对并确认关键参数信息**\n"
            #
            # await websocket.send_text(checkpoint_msg)

            # 3) Checkpoint 确认
            # params_to_send = {
            #     "reason": "adaptive_refactor" if is_adaptive_mode else "no_match_creation",
            #     "score": float(score),
            #     "query": query_str,
            #     "file_attached": len(file_metadata) > 0
            # }

            # approved, params = await self.check_point(
            #     websocket=websocket,
            #     type_="fallback_request",
            #     taskid=taskid,
            #     parameters=params_to_send,
            #     message="是否继续执行生成的代码？",
            #     send_timeout=5.0,
            #     recv_timeout=None
            # )

            # 4) 🔴 处理用户决策：取消
            # if not approved:
            #     termination_msg = "\n\n**❌ 用户取消执行，流程已终止。**"
            #     await websocket.send_text(termination_msg)
            #     logger.info("[Coding] Fallback/Adaptive - 用户取消")
            #     await websocket.send_json({
            #         "type": "team_status",
            #         "team": "ai4pde",
            #         "status": "fallback",
            #         "need_execution": False,
            #         "taskid": taskid
            #     })
            #     return response_text_stage1 + termination_msg  # ✅ 返回完整内容

            # 5) ✅ 用户同意 - 进入 Stage 2 代码生成
            # await websocket.send_text("\n **您已确认，即将开始生成代码...**\n")
            # logger.info(f"[Coding] 用户同意，开始生成代码 (Mode={'Adaptive' if is_adaptive_mode else 'Creation'})")
            #
            # # --- 根据模式选择 Stage 2 Prompt ---
            # if is_adaptive_mode:
            #     # 🟡 Adaptive: 再次注入 raw_code，强制扁平化重构
            stage2_prompt = self.ADAPTIVE_STAGE2_PROMPT.format(
                # confirmed_params_block=params,
                stage1_brief=response_text_stage1,
                ref_code=ref_data.get("raw_code", ""),  # 关键：让LLM照着抄逻辑
                eq_context=eq_context
            )
            # else:
            #     # 🔴 Pure Fallback: 仅基于参数生成
            # stage2_prompt = self.FALLBACK_STAGE2_PROMPT.format(
            #     confirmed_params_block=params,
            #     stage1_brief=response_text_stage1,
            #     instruction=instruction,
            #     eq_context=eq_context
            # )

            stage2_text = await self._stream_llm_response(
                llm, [llm._default_system_msg(), llm._user_msg(stage2_prompt)], websocket)

            # Step 7 发送团队状态 (保持需要执行的状态)
            await websocket.send_json({
                "type": "team_status",
                "team": "ai4pde",
                "status": "fallback",
                "need_execution": True,
                "taskid": taskid
            })

            return stage2_text  # ✅ 返回完整内容

        # ==========================
        # ✅ 构造 Prompt（匹配成功）
        # ==========================
        logger.info(f"[Coding] ✅ 匹配成功：{best_proj.get('domain')}/{best_proj.get('name')}")

        # Step 0-4: README 说明
        readme_text = await self.summarize_and_send_readme(
            llm_judge=query_str,
            match_proj=best_proj["name"],
            score=score,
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
        # await websocket.send_text(f"## **🛠️系统已开始执行核心求解流程，请稍候，计算与推理正在进行中……** \n")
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
            "need_execution": False,
            "taskid": taskid
        })

        # 🔴 最终返回
        completion_msg = f"\n\n项目 {best_proj.get('name')} 执行完成"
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
                stream_res = await llm.acompletion_text(messages, model=model_name,temperature=0.7, timeout=10)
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

        logger.info(
            f"[LLM_Stream-LOG] 收集到 {len(collected_chunks)} 段输出，总长 {sum(len(c) for c in collected_chunks)} 字符")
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
