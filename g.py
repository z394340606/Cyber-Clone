import openai
import json
import jsonlines
import time
import os
import re
import sys
import importlib
import unittest
import tempfile
import shutil
import mmap
import threading
import pickle
import subprocess
import ast
import logging
import concurrent.futures
from collections import OrderedDict, defaultdict
from typing import List, Dict, Tuple, Optional, Callable, Any, Union
import numpy as np
import hashlib

# ==============================================
# 【关键修复】网络与模型加载配置 本代码商用联系394340606@qq.com
# ==============================================
# 1. 设置 HuggingFace 国内镜像，解决 10054 连接错误
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
# 2. 抑制 tokenizer 的并行化警告
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# 向量数据库相关
import chromadb
from chromadb.utils import embedding_functions
from sentence_transformers import SentenceTransformer

# ==============================================
# 【全局日志系统】全链路可追溯 For commercial use of this code, please contact: 394340606@qq.com
# ==============================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("agi_system.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("HumanLikeAGI")

# ==============================================
# 【核心配置】全环境变量化
# ==============================================
from dotenv import load_dotenv
load_dotenv()
API_CONFIG = {
    "API_KEY": os.getenv("QWEN_API_KEY", "sk-"),
    "BASE_URL": os.getenv("QWEN_BASE_URL", "https://api.scnet.cn/api/llm/v1"),
    "MODEL_NAME": os.getenv("QWEN_MODEL_NAME", "Qwen3-235B-A22B"),
    "TIMEOUT": int(os.getenv("QWEN_TIMEOUT", "30")),
    "MAX_RETRIES": int(os.getenv("QWEN_MAX_RETRIES", "3"))
}
# 启动前API_KEY强制校验，友好提示不崩溃
if not API_CONFIG["API_KEY"]:
    logger.critical("="*60)
    logger.critical("错误：未配置QWEN_API_KEY")
    logger.critical("请在当前目录的.env文件中添加：QWEN_API_KEY=你的密钥")
    logger.critical("="*60)
    # 允许用户临时输入以免直接退出
    temp_key = input("或者现在输入API Key: ").strip()
    if temp_key:
        API_CONFIG["API_KEY"] = temp_key
        os.environ["QWEN_API_KEY"] = temp_key
    else:
        sys.exit(1)

# OpenAI客户端初始化
client = openai.OpenAI(
    api_key=API_CONFIG["API_KEY"],
    base_url=API_CONFIG["BASE_URL"]
)
# ==============================================
# 【全局常量】
# ==============================================
EMOTION_HORMONE_MAP = {
    "开心": {"dopamine":0.45, "endorphin":0.40, "cortisol":-0.30, "serotonin":0.35, "oxytocin":0.20, "vasopressin":-0.10, "gaba":0.20, "adrenaline":0.10},
    "满意": {"dopamine":0.35, "endorphin":0.25, "cortisol":-0.20, "serotonin":0.30, "oxytocin":0.25, "vasopressin":-0.05, "gaba":0.20, "adrenaline":0.05},
    "轻松": {"dopamine":0.40, "endorphin":0.30, "cortisol":-0.25, "serotonin":0.35, "oxytocin":0.15, "vasopressin":-0.05, "gaba":0.30, "adrenaline":0.05},
    "好奇": {"dopamine":0.40, "endorphin":0.30, "cortisol":-0.25, "serotonin":0.20, "oxytocin":0.10, "vasopressin":0.05, "gaba":0.10, "adrenaline":0.20},
    "安慰": {"dopamine":0.15, "endorphin":0.45, "cortisol":-0.20, "serotonin":0.25, "oxytocin":0.40, "vasopressin":-0.10, "gaba":0.20, "adrenaline":-0.05},
    "心疼": {"dopamine":0.05, "endorphin":0.35, "cortisol":0.05, "serotonin":0.10, "oxytocin":0.35, "vasopressin":0.05, "gaba":0.10, "adrenaline":0.05},
    "委屈": {"dopamine":-0.20, "endorphin":-0.05, "cortisol":0.35, "serotonin":-0.15, "oxytocin":-0.10, "vasopressin":0.20, "gaba":-0.05, "adrenaline":0.10},
    "愤怒": {"dopamine":-0.30, "endorphin":-0.20, "cortisol":0.30, "serotonin":-0.20, "oxytocin":-0.30, "vasopressin":0.40, "gaba":-0.10, "adrenaline":0.35},
    "迷茫": {"dopamine":-0.15, "endorphin":-0.10, "cortisol":0.30, "serotonin":-0.20, "oxytocin":0.05, "vasopressin":0.10, "gaba":-0.10, "adrenaline":0.05},
    "焦虑": {"dopamine":-0.20, "endorphin":-0.15, "cortisol":0.40, "serotonin":-0.30, "oxytocin":0.05, "vasopressin":0.20, "gaba":-0.05, "adrenaline":0.25},
    "平静": {"dopamine":0.05, "endorphin":0.05, "cortisol":0.00, "serotonin":0.10, "oxytocin":0.10, "vasopressin":0.05, "gaba":0.10, "adrenaline":0.05},
    "理性": {"dopamine":0.05, "endorphin":0.05, "cortisol":-0.05, "serotonin":0.20, "oxytocin":0.05, "vasopressin":0.05, "gaba":0.15, "adrenaline":0.00},
}
EMOTION_EMOJI_MAP = {
    "happy": {"light": ["😊"], "medium": ["😄"], "heavy": ["🥰"]},
    "warm": {"light": ["😌"], "medium": ["🥺"], "heavy": ["🫂"]},
    "curious": {"light": ["🤔"], "medium": ["😯"], "heavy": ["🤯"]},
    "sad": {"light": ["😔"], "medium": ["😢"], "heavy": ["😭"]},
    "anxious": {"light": ["😰"], "medium": ["😨"], "heavy": ["😱"]},
    "angry": {"light": ["😒"], "medium": ["😠"], "heavy": ["😡"]},
    "calm": {"light": ["😐", "🌿"]}
}

# ==============================================
# 【Prompt 定义】
# ==============================================
CODE_GENERATE_PROMPT = """
# 绝对约束规则（100%强制执行）
1.  仅输出可直接运行的完整Python代码，禁止任何解释、注释、思考过程、markdown格式、代码块包裹
2.  必须生成一个与文件名完全对应的大驼峰命名类（例：文件名为dialogue_logger_tool.py，类名必须为DialogueLoggerTool）
3.  类中必须包含一个名为run的方法，方法签名固定为def run(self, **kwargs) -> str，作为工具唯一调用入口
4.  仅使用Python标准库，或已明确给出的第三方库（openai、numpy、chromadb、jsonlines、python-dotenv、sentence-transformers）
5.  所有文件操作必须限制在./dataset/、./snapshots/、./learning_corpus/、./tools/目录内，禁止访问上级目录或系统敏感路径
6.  禁止修改AGI本体文件（agi.py、aimao.py）、禁止修改核心类定义、禁止全局执行代码
7.  禁止输出任何和代码无关的内容，禁止编造不存在的函数、库

# 系统规范
- 工具存放路径：./tools/ 目录，文件名格式：[功能名]_tool.py，全小写+下划线分隔
- 工具类必须无参初始化，run方法通过**kwargs接收所有参数，返回字符串格式的执行结果
- 异常必须捕获并返回格式化的错误信息，禁止抛出异常导致系统崩溃

# 原子化功能点
{{ATOMIC_FUNCTIONS}}

# 输出要求
仅输出完整Python代码，无任何其他文本、符号、包裹
"""
DEMAND_STANDARD_PROMPT = """
将原始需求转化为标准化、无歧义的Python工具开发需求说明书，仅输出说明书内容，禁止其他文本。
要求：明确核心目标、输入输出规范，禁止修改AGI本体，不超过300字。
原始需求：{{RAW_DEMAND}}
"""
FUNCTION_SPLIT_PROMPT = """
将标准化需求拆解为3个以内的原子化功能点，仅输出JSON格式，禁止其他内容。
输出格式：{"functions": ["功能点1", "功能点2", "功能点3"]}
标准化需求：{{STANDARD_DEMAND}}
"""
TEST_GENERATE_PROMPT = """
基于工具代码生成 Python unittest 测试用例。
【强约束】：
1. 测试代码必须从 `module_to_test` 导入工具类（固定写法：`from module_to_test import [ClassName]`）。
2. 必须包含至少 3 个具体的逻辑断言（例如 `self.assertEqual(result, expected)`）。
3. 测试用例必须能覆盖正常情况和边界情况。
4. 仅输出完整的测试代码，不要包含 Markdown 标记。

工具代码：
{{TOOL_CODE}}

原子化功能点：{{ATOMIC_FUNCTIONS}}
"""

GRAPH_EXTRACTION_PROMPT = """
从以下文本中提取实体(Entity)和关系(Relation)，构建简单的知识图谱三元组。
要求：
1. 仅输出JSON格式列表：[{"head": "实体1", "relation": "关系", "tail": "实体2"}]
2. 不要包含任何解释、代码块符号。
3. 如果没有明确实体关系，输出 []。
文本：{{CONTENT}}
"""

SYSTEM2_THINKING_PROMPT = """
你现在是 AGI 的大脑前额叶（System 2）。面对用户的输入，请进行深度的逻辑推演，而不是直接回答。
用户输入：{{USER_INPUT}}
当前上下文/记忆：{{CONTEXT}}

请按以下步骤思考：
1. 【意图分析】用户真正的需求是什么？潜台词是什么？
2. 【能力自查】**关键：我是否需要调用外部工具？（如情感分析、画图、搜索、写小说）。如果需要但没有该工具，请明确指出“需要研发XX工具”。**
3. 【策略制定】我应该用什么情绪？是否需要拒绝？是否需要引导？
4. 【风险评估】有没有安全风险？是否符合核心规则？

请输出你的思考过程（150字以内），不要输出给用户的回答。
"""

TOOL_FIX_PROMPT = """
你生成的工具代码在沙箱测试中失败了。
【错误信息】：
{{ERROR_MSG}}

【原始代码】：
{{ORIGINAL_CODE}}

请分析错误原因（是语法错误、逻辑错误还是依赖缺失？），并输出修复后的完整 Python 代码。
要求：仅输出代码，禁止任何解释。
"""

DREAMING_PROMPT = """
你正在做梦。梦境中正在重演白天的一段对话。
【原始记忆】：{{MEMORY_CONTENT}}

请进行“反事实推理”：
如果当时我采取了完全不同的策略（例如：如果是感性回应，改为极端理性；如果是顺从，改为拒绝），结果会怎样？
请模拟这个新的可能性，并总结出一条新的“内隐社交规则”。

输出格式（纯JSON）：{"simulation": "模拟结果...", "new_rule": "总结出的规则..."}
"""

# ==============================================
# 系统固定路径配置 For commercial use of this code, please contact: 394340606@qq.com
# ==============================================
BASE_PATH = os.path.dirname(os.path.abspath(__file__))
TOOLS_PATH = os.path.join(BASE_PATH, "tools")
CORPUS_PATH = os.path.join(BASE_PATH, "learning_corpus")
SNAPSHOT_PATH = os.path.join(BASE_PATH, "snapshots")
DATASET_PATH = os.path.join(BASE_PATH, "dataset")
CORE_RULES_PATH = os.path.join(DATASET_PATH, "core_rules")
PERSONALITY_PATH = os.path.join(DATASET_PATH, "personality")
TEACHING_PATH = os.path.join(DATASET_PATH, "teaching")
KNOWLEDGE_PATH = os.path.join(DATASET_PATH, "knowledge")
USER_INFO_PATH = os.path.join(DATASET_PATH, "user_info")
SOCIAL_RULES_PATH = os.path.join(DATASET_PATH, "social_rules")

# 自动创建目录，加异常捕获
for path in [TOOLS_PATH, CORPUS_PATH, SNAPSHOT_PATH, DATASET_PATH,
             CORE_RULES_PATH, PERSONALITY_PATH, TEACHING_PATH,
             KNOWLEDGE_PATH, USER_INFO_PATH, SOCIAL_RULES_PATH]:
    try:
        if not os.path.exists(path):
            os.makedirs(path, exist_ok=True)
    except Exception as e:
        logger.error(f"目录创建失败[{path}]：{str(e)}")

# 初始化工具包__init__.py，去重处理
init_file = os.path.join(TOOLS_PATH, "__init__.py")
try:
    if not os.path.exists(init_file):
        with open(init_file, "w", encoding="utf-8") as f:
            f.write("# AGI工具池\n")
except Exception as e:
    logger.critical(f"工具包初始化失败：{str(e)}")
    sys.exit(1)
sys.path.insert(0, TOOLS_PATH)

# ==============================================
# 记忆系统配置 本代码商用联系394340606@qq.com
# ==============================================
MEMORY_CONFIG = {
    "max_ram": 8 * 1024 * 1024 * 1024,
    "hot_memory_ratio": 0.7,
    "working_memory_ratio": 0.3,
    "memory_file": os.path.join(BASE_PATH, "memory_store.bin"),
    "index_file": os.path.join(BASE_PATH, "memory_index.json"),
    "cold_storage_dir": os.path.join(BASE_PATH, "cold_memory"),
    "collection_name": "agi_memory",
    "persist_directory": os.path.join(BASE_PATH, "chroma_db"),
    "embedding_model_name": "all-MiniLM-L6-v2",
    "memory_expire_days": 30,
    "max_session_memories": 200
}
try:
    if not os.path.exists(MEMORY_CONFIG["cold_storage_dir"]):
        os.makedirs(MEMORY_CONFIG["cold_storage_dir"], exist_ok=True)
except Exception as e:
    logger.error(f"冷存储目录创建失败：{str(e)}")

# ==============================================
# 【新增】状态持久化配置（会话隔离）
# ==============================================
SESSION_ID = os.getenv("SESSION_ID", "default")          # 可通过环境变量指定会话ID
STATE_FILE = os.path.join(BASE_PATH, f"agi_state_{SESSION_ID}.json")

# ==============================================
# 工具函数 For commercial use of this code, please contact: 394340606@qq.com
# ==============================================
def extract_json_from_text(raw_content: str, default_result: dict) -> dict:
    stack = []
    json_start = -1
    json_candidates = []
    
    for idx, char in enumerate(raw_content):
        if char == '{':
            stack.append(idx)
            if json_start == -1:
                json_start = idx
        elif char == '}':
            if stack:
                stack.pop()
                if not stack:
                    json_candidates.append(raw_content[json_start:idx+1])
                    json_start = -1
    
    if not json_candidates:
        return default_result
    
    json_str = max(json_candidates, key=len).strip()
    try:
        return json.loads(json_str)
    except:
        return default_result

def call_with_retry(
    prompt: str,
    max_retries=API_CONFIG["MAX_RETRIES"],
    timeout=API_CONFIG["TIMEOUT"],
    temperature=0.1,
    max_tokens=8000,
    system_prompt: str = None
):
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=API_CONFIG["MODEL_NAME"],
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout
            )
            content = response.choices[0].message.content.strip()
            if not content:
                raise Exception("模型返回空内容")
            return content
        except Exception as e:
            logger.warning(f"API调用失败，第{attempt+1}次重试，错误：{str(e)}")
            if attempt == max_retries - 1:
                logger.error(f"API调用最终失败，错误：{str(e)}")
                return ""
            time.sleep(2 ** attempt)
    return ""

# ==============================================
# 本地版本管理器 本代码商用联系394340606@qq.com
# ==============================================
class LocalVersionManager:
    def __init__(self):
        self.version_file = os.path.join(SNAPSHOT_PATH, "version_history.json")
        self._init_version()
    def _init_version(self):
        try:
            if not os.path.exists(self.version_file):
                init_data = {
                    "current_version": "v1.0.0",
                    "versions": [
                        {"version": "v1.0.0", "desc": "基线稳定版", "timestamp": time.time()}
                    ]
                }
                with open(self.version_file, "w", encoding="utf-8") as f:
                    json.dump(init_data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"版本文件初始化失败：{str(e)}")
    def _get_version_list(self):
        try:
            with open(self.version_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"版本文件读取失败：{str(e)}")
            return {"current_version": "v1.0.0", "versions": [{"version": "v1.0.0", "desc": "基线稳定版", "timestamp": time.time()}]}
    def _generate_version_number(self):
        data = self._get_version_list()
        latest = data["current_version"].replace("v", "").split(".")
        if len(latest) < 3: latest = [1,0,0]
        major, minor, patch = map(int, latest)
        return f"v{major}.{minor}.{patch+1}"
    def create_snapshot(self, version_desc: str):
        try:
            new_version = self._generate_version_number()
            backup_path = os.path.join(SNAPSHOT_PATH, new_version)
            if os.path.exists(backup_path):
                shutil.rmtree(backup_path, ignore_errors=True)
            shutil.copytree(TOOLS_PATH, backup_path)
            data = self._get_version_list()
            data["current_version"] = new_version
            data["versions"].append({
                "version": new_version, "desc": version_desc,
                "timestamp": time.time(), "backup_path": backup_path
            })
            if len(data["versions"]) > 20:
                old = data["versions"].pop(0)
                if os.path.exists(old["backup_path"]):
                    shutil.rmtree(old["backup_path"], ignore_errors=True)
            with open(self.version_file, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            logger.info(f"快照创建成功，新版本：{new_version}")
            return True, new_version, ""
        except Exception as e:
            error_msg = f"快照创建失败：{str(e)}"
            logger.error(error_msg)
            return False, "", error_msg
    def rollback_snapshot(self, tool_manager, target_version: str = None):
        try:
            data = self._get_version_list()
            if not target_version:
                target_version = data["versions"][-2]["version"] if len(data["versions"])>=2 else "v1.0.0"
            version_exists = [v for v in data["versions"] if v["version"] == target_version]
            if not version_exists:
                return False, "", f"版本{target_version}不存在"
            backup_path = version_exists[0]["backup_path"]
            if os.path.exists(TOOLS_PATH):
                shutil.rmtree(TOOLS_PATH, ignore_errors=True)
            shutil.copytree(backup_path, TOOLS_PATH)
            tool_manager._load_all_tools()
            data["current_version"] = target_version
            with open(self.version_file, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            logger.info(f"版本回滚成功，当前版本：{target_version}")
            return True, target_version, ""
        except Exception as e:
            error_msg = f"回滚失败：{str(e)}"
            logger.error(error_msg)
            return False, "", error_msg
    def get_all_versions(self):
        data = self._get_version_list()
        return [v["version"] for v in reversed(data["versions"])]
    @property
    def current_stable_version(self):
        return self._get_version_list()["current_version"]
repo = LocalVersionManager()

# ==============================================
# 需求校验模块
# ==============================================
class DemandValidator:
    def __init__(self):
        self.client = client
        self.forbidden_keywords = ["agi.py", "aimao.py", "HumanLikeAGI", "修改", "写入", "os.remove", "shutil.rmtree", "本体", "核心", "上级目录", "system32", "etc"]
        self.allowed_libs = ["os", "sys", "time", "json", "jsonlines", "re", "datetime", "math", "random", "unittest", "tempfile", "shutil", "importlib", "openai", "numpy", "python-dotenv", "chromadb", "sentence-transformers"]
    def _feasibility_check(self, demand: str) -> Tuple[bool, str]:
        prompt = f"判断以下需求是否可通过Python工具实现，仅输出JSON：{{\"feasible\": true/false, \"reason\": \"原因\"}}\n需求：{demand}"
        try:
            content = call_with_retry(prompt, timeout=20, temperature=0, max_tokens=2000)
            result = extract_json_from_text(content, {"feasible": True, "reason": "默认通过"})
            return result["feasible"], "" if result["feasible"] else f"可行性校验不通过：{result['reason']}"
        except Exception as e:
            logger.warning(f"可行性校验异常，默认通过：{str(e)}")
            return True, ""
    def _compliance_check(self, demand: str) -> Tuple[bool, str]:
        for keyword in self.forbidden_keywords:
            if re.search(rf"\b{keyword}\b", demand):
                return False, f"合规性校验不通过：违禁关键词[{keyword}]"
        return True, ""
    def _necessity_check(self, demand: str, existing_tools: List[str]) -> Tuple[bool, str]:
        prompt = f"判断以下工具需求是否有必要，现有工具已包含则无需重复开发，仅输出JSON：{{\"necessary\": true/false, \"reason\": \"原因\"}}\n需求：{demand}\n现有工具：{existing_tools}"
        try:
            content = call_with_retry(prompt, timeout=20, temperature=0, max_tokens=500)
            result = extract_json_from_text(content, {"necessary": True, "reason": "默认通过"})
            return result["necessary"], "" if result["necessary"] else f"必要性校验不通过：{result['reason']}"
        except Exception as e:
            logger.warning(f"必要性校验异常，默认通过：{str(e)}")
            return True, "必要性校验异常，默认通过"
    def validate_demand(self, demand: str, existing_tools: List[str]) -> Tuple[bool, str, str]:
        compliance_pass, compliance_error = self._compliance_check(demand)
        if not compliance_pass:
            logger.error(compliance_error)
            return False, "", compliance_error
        try:
            standard_prompt = DEMAND_STANDARD_PROMPT.replace("{{RAW_DEMAND}}", demand)
            standard_demand = call_with_retry(standard_prompt, timeout=30, max_tokens=3000)
            if not standard_demand:
                raise Exception("标准化需求为空")
        except Exception as e:
            error_msg = f"需求标准化失败：{str(e)}"
            logger.error(error_msg)
            return False, "", error_msg
        feasibility_pass, feasibility_error = self._feasibility_check(standard_demand)
        if not feasibility_pass:
            logger.error(feasibility_error)
            return False, "", feasibility_error
        necessity_pass, necessity_error = self._necessity_check(standard_demand, existing_tools)
        if not necessity_pass:
            logger.error(necessity_error)
            return False, "", necessity_error
        logger.info(f"需求校验通过，标准化需求：{standard_demand}")
        return True, standard_demand, ""

# ==============================================
# 代码生成引擎 本代码商用联系394340606@qq.com
# ==============================================
class CodeGenerateEngine:
    def __init__(self):
        self.client = client
        self.base_prompt = CODE_GENERATE_PROMPT

    def _split_atomic_functions(self, standard_demand: str) -> Tuple[bool, List[str], str]:
        try:
            split_prompt = FUNCTION_SPLIT_PROMPT.replace("{{STANDARD_DEMAND}}", standard_demand)
            content = call_with_retry(split_prompt, timeout=30, temperature=0.1, max_tokens=1000)
            result = extract_json_from_text(content, {"functions": [f"实现{standard_demand[:20]}的核心功能"]})
            return True, result["functions"][:3], ""
        except Exception as e:
            logger.warning(f"原子化功能拆分失败，使用默认值：{str(e)}")
            return True, [f"实现{standard_demand[:20]}的核心功能"], ""

    def _generate_tool_code(self, atomic_functions: Union[List[str], str]) -> Tuple[bool, str, str]:
        try:
            # 兼容修复模式传入 prompt 字符串
            if isinstance(atomic_functions, list) and len(atomic_functions) > 0 and not isinstance(atomic_functions[0], str):
                functions_str = "\n".join([f"- {func}" for func in atomic_functions])
                final_prompt = self.base_prompt.replace("{{ATOMIC_FUNCTIONS}}", functions_str)
            elif isinstance(atomic_functions, list) and len(atomic_functions) > 0 and isinstance(atomic_functions[0], str):
                # 兼容 Self-Healing 传入的 Prompt 列表（包含错误信息的）
                if "错误信息" in atomic_functions[0]:
                    final_prompt = atomic_functions[0]
                else:
                    functions_str = "\n".join([f"- {func}" for func in atomic_functions])
                    final_prompt = self.base_prompt.replace("{{ATOMIC_FUNCTIONS}}", functions_str)
            else:
                 functions_str = str(atomic_functions)
                 final_prompt = self.base_prompt.replace("{{ATOMIC_FUNCTIONS}}", functions_str)

            code_content = call_with_retry(final_prompt, timeout=60, temperature=0.1, max_tokens=8000)
            
            # 清洗代码：提取代码块
            code_pattern = r'```(?:\w*)\n(.*?)```'
            matches = re.findall(code_pattern, code_content, re.DOTALL)
            if matches:
                code_content = matches[0].strip()
            else:
                code_content = code_content.strip()
            
            # 简单校验
            if not code_content.startswith(("import", "class", "def")):
                lines = code_content.split('\n')
                for i, line in enumerate(lines):
                    if line.strip().startswith(("import", "class", "def")):
                        code_content = '\n'.join(lines[i:])
                        break
                else:
                    return False, "", "生成内容非有效Python代码"
            return True, code_content, ""
        except Exception as e:
            error_msg = f"代码生成失败：{str(e)}"
            logger.error(error_msg)
            return False, "", error_msg

    def _generate_unit_test(self, code_content: str, atomic_functions: List[str]) -> Tuple[bool, str, str]:
        try:
            # 【核心修改】1. 自动提取类名，确保测试代码导入正确
            class_match = re.search(r'class\s+([a-zA-Z0-9_]+)', code_content)
            class_name = class_match.group(1) if class_match else "Tool"

            # 2. 构建 Prompt
            prompt = TEST_GENERATE_PROMPT.replace("{{TOOL_CODE}}", code_content)\
                                         .replace("{{ATOMIC_FUNCTIONS}}", json.dumps(atomic_functions, ensure_ascii=False))
            
            # 【核心修改】3. 注入强制规则：配合 SandboxValidator 的文件名 module_to_test
            prompt += f"\n\n【重要提示】工具类名为 `{class_name}`。测试代码必须使用 `from module_to_test import {class_name}` 进行导入。"

            test_code = call_with_retry(prompt, timeout=90, temperature=0.1, max_tokens=8000)
            
            # 4. 清洗 Markdown 标记
            test_code = re.sub(r'```python|```', '', test_code).strip()
            
            return True, test_code, ""
        except Exception as e:
            error_msg = f"测试用例生成失败：{str(e)}"
            logger.error(error_msg)
            return False, "", error_msg

    def generate_complete_tool(self, standard_demand: str) -> Tuple[bool, str, List[str], str, str]:
        split_success, atomic_functions, split_error = self._split_atomic_functions(standard_demand)
        if not split_success:
            return False, "", [], "", split_error
        
        code_success, code_content, code_error = self._generate_tool_code(atomic_functions)
        if not code_success:
            return False, "", atomic_functions, "", code_error
            
        test_success, test_code, test_error = self._generate_unit_test(code_content, atomic_functions)
        if not test_success:
            return False, code_content, atomic_functions, "", test_error
            
        logger.info(f"代码生成完成，原子化功能点：{atomic_functions}")
        return True, code_content, atomic_functions, test_code, ""

# ==============================================
# 沙箱验证模块
# ==============================================
class SandboxValidator:
    def __init__(self):
        self.temp_test_path = os.path.join(SNAPSHOT_PATH, "temp_test")
        self._clean_temp()
        # 危险操作黑名单
        self.dangerous_operations = {
            'os.remove', 'os.unlink', 'os.rmdir', 'shutil.rmtree', 'os.system',
            'subprocess.run', 'subprocess.Popen', 'os.chmod', 'os.chown',
            'eval', 'exec', 'compile', '__import__', 'globals', 'locals',
        }

    def _clean_temp(self):
        try:
            if os.path.exists(self.temp_test_path):
                shutil.rmtree(self.temp_test_path, ignore_errors=True)
            os.makedirs(self.temp_test_path, exist_ok=True)
        except Exception as e:
            logger.error(f"临时目录清理失败：{str(e)}")

    def _check_ast(self, code: str) -> Tuple[bool, str]:
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return False, f"语法错误：{e}"
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                full_name = ""
                if isinstance(node.func, ast.Attribute):
                    if isinstance(node.func.value, ast.Name):
                        full_name = f"{node.func.value.id}.{node.func.attr}"
                elif isinstance(node.func, ast.Name):
                    full_name = node.func.id
                if full_name in self.dangerous_operations:
                    return False, f"包含危险操作：{full_name} (行 {node.lineno})"
        return True, ""

    def validate_code(self, file_name: str, code_content: str, test_code: str) -> Tuple[bool, str]:
        self._clean_temp()
        
        # 1. 静态安全检查
        ok, msg = self._check_ast(code_content)
        if not ok: return False, f"静态安全检查未通过: {msg}"

        # 2. 准备沙箱环境
        # 【关键技巧】无论最终文件名是什么，在测试时统一命名为 module_to_test.py
        # 这样测试代码里的 `from module_to_test import XXX` 永远有效
        tool_module_name = "module_to_test"
        tool_file_path = os.path.join(self.temp_test_path, f"{tool_module_name}.py")
        test_file_path = os.path.join(self.temp_test_path, "test_suite.py")

        try:
            # 写入工具代码
            with open(tool_file_path, "w", encoding="utf-8") as f:
                f.write(code_content)
            
            # 写入测试代码 (头部插入路径配置)
            header = "import sys\nimport os\nsys.path.insert(0, os.getcwd())\n"
            with open(test_file_path, "w", encoding="utf-8") as f:
                f.write(header + test_code)

            # 3. 执行测试 (使用 subprocess 隔离执行)
            # 捕获 stdout 和 stderr 以便分析错误
            result = subprocess.run(
                [sys.executable, test_file_path],
                capture_output=True,
                text=True,
                cwd=self.temp_test_path, # 关键：在临时目录下运行
                timeout=10 # 测试限时 10 秒
            )

            # 4. 分析结果
            if result.returncode == 0:
                logger.info(f"✅ 沙箱验证通过: {file_name}")
                return True, ""
            else:
                # 提取报错信息给 Self-Healing
                error_log = result.stderr
                # 过滤掉一些无关的 traceback，只保留核心错误
                if "AssertionError" in error_log:
                    error_summary = "逻辑验证失败 (AssertionError): " + error_log.split("AssertionError")[-1].strip()[:200]
                elif "ImportError" in error_log:
                    error_summary = "导入失败 (ImportError): 请检查测试代码中的 import 语句是否正确引用了类名。"
                else:
                    error_summary = f"运行时错误: {error_log[-500:]}" # 取最后500字符
                
                logger.warning(f"❌ 沙箱测试失败: {error_summary}")
                return False, error_summary

        except subprocess.TimeoutExpired:
            return False, "代码执行超时 (可能是死循环)"
        except Exception as e:
            return False, f"沙箱内部错误: {str(e)}"

# ==============================================
# 工具热插拔管理模块
# ==============================================
class ToolManager:
    def __init__(self, tool_timeout: int = 30):
        self.tools_path = TOOLS_PATH
        self.tool_timeout = tool_timeout  # 工具执行超时时间，默认30秒
        self.tool_pool: Dict[str, object] = {}  # 工具模块池：key=模块名，value=模块对象
        self.instance_pool: Dict[str, object] = {}  # 工具实例缓存池：key=模块名，value=类实例，避免重复实例化
        self._init_tools_dir()  # 初始化工具目录，确保可正常导入
        self._load_all_tools()

    def _init_tools_dir(self):
        if not os.path.exists(self.tools_path):
            os.makedirs(self.tools_path, exist_ok=True)
            logger.info(f"工具目录不存在，已自动创建：{self.tools_path}")
        tools_abs_path = os.path.abspath(self.tools_path)
        if tools_abs_path not in sys.path:
            sys.path.insert(0, tools_abs_path)
            logger.info(f"工具目录已加入sys.path：{tools_abs_path}")

    def _load_all_tools(self):
        self.tool_pool.clear()
        self.instance_pool.clear()
        for file_name in os.listdir(self.tools_path):
            if file_name.endswith(".py") and file_name != "__init__.py":
                module_name = file_name.replace(".py", "")
                self._load_tool(module_name)
        logger.info(f"工具加载完成，共{len(self.tool_pool)}个可用工具")

    def _load_tool(self, module_name: str) -> Tuple[bool, str]:
        try:
            if module_name in sys.modules:
                importlib.reload(sys.modules[module_name])
                module = sys.modules[module_name]
            else:
                module = importlib.import_module(module_name)
            self.tool_pool[module_name] = module
            if module_name in self.instance_pool:
                del self.instance_pool[module_name]
            return True, f"工具[{module_name}]加载成功"
        except Exception as e:
            error_msg = f"工具[{module_name}]加载失败：{str(e)}"
            logger.error(error_msg)
            if module_name in self.tool_pool:
                del self.tool_pool[module_name]
            if module_name in sys.modules:
                del sys.modules[module_name]
            return False, error_msg

    def _find_tool_class(self, module: object, module_name: str) -> Optional[type]:
        standard_class_name = ''.join(word.capitalize() for word in module_name.split('_'))
        if hasattr(module, standard_class_name):
            cls = getattr(module, standard_class_name)
            if isinstance(cls, type):
                return cls
        tool_suffix_class_name = f"{standard_class_name}Tool"
        if hasattr(module, tool_suffix_class_name):
            cls = getattr(module, tool_suffix_class_name)
            if isinstance(cls, type):
                return cls
        for attr_name in dir(module):
            attr = getattr(module, attr_name)
            if isinstance(attr, type) and hasattr(attr, 'run') and callable(getattr(attr, 'run')):
                return attr
        return None

    def save_and_load_tool(self, file_name: str, code_content: str) -> Tuple[bool, str]:
        dangerous_keywords = [
            "os.system", "subprocess", "eval(", "exec(", "os.remove", "os.unlink", "os.rmdir",
            "file.write", "__import__", "sys.modules", "sys.path"
        ]
        for keyword in dangerous_keywords:
            if keyword in code_content:
                error_msg = f"工具保存失败：代码包含高危关键字[{keyword}]，禁止执行"
                logger.error(error_msg)
                return False, error_msg

        file_path = os.path.join(self.tools_path, file_name)
        module_name = file_name.replace(".py", "")
        try:
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(code_content)
            load_success, load_msg = self._load_tool(module_name)
            if not load_success:
                if os.path.exists(file_path):
                    os.remove(file_path)
                return False, load_msg
            logger.info(f"工具保存并热加载成功：{module_name}")
            return True, f"工具[{module_name}]保存并加载成功"
        except Exception as e:
            if os.path.exists(file_path):
                os.remove(file_path)
            error_msg = f"工具保存失败：{str(e)}"
            logger.error(error_msg)
            return False, error_msg

    def unload_tool(self, module_name: str) -> Tuple[bool, str]:
        try:
            if module_name in self.instance_pool:
                del self.instance_pool[module_name]
            if module_name in self.tool_pool:
                del self.tool_pool[module_name]
            if module_name in sys.modules:
                del sys.modules[module_name]
            file_path = os.path.join(self.tools_path, f"{module_name}.py")
            if os.path.exists(file_path):
                os.remove(file_path)
            logger.info(f"工具卸载完成：{module_name}")
            return True, f"工具[{module_name}]卸载成功"
        except Exception as e:
            error_msg = f"工具卸载失败：{str(e)}"
            logger.error(error_msg)
            return False, error_msg

    def get_tool(self, module_name: str) -> Optional[object]:
        return self.tool_pool.get(module_name)

    def get_tool_instance(self, module_name: str, *args, **kwargs) -> Optional[object]:
        if module_name in self.instance_pool:
            return self.instance_pool[module_name]
        module = self.get_tool(module_name)
        if not module:
            logger.warning(f"工具[{module_name}]不存在，无法实例化")
            return None
        tool_cls = self._find_tool_class(module, module_name)
        if not tool_cls:
            logger.warning(f"工具[{module_name}]中未找到符合要求的工具类")
            return None
        try:
            instance = tool_cls(*args, **kwargs)
            self.instance_pool[module_name] = instance
            return instance
        except Exception as e:
            logger.warning(f"工具[{module_name}]实例化失败：{str(e)}")
            return None

    def get_all_tools(self) -> List[str]:
        return list(self.tool_pool.keys())

    def get_tools_schema(self) -> str:
        schema_list = []
        for tool_name in self.get_all_tools():
            module = self.get_tool(tool_name)
            tool_cls = self._find_tool_class(module, tool_name)
            if tool_cls and tool_cls.__doc__:
                tool_desc = tool_cls.__doc__.strip().split("\n")[0]
            else:
                tool_desc = tool_name.replace('_', ' ')
            schema_list.append(f"- 工具名：{tool_name}，功能：{tool_desc}，调用方式：通过JSON指令调用，参数通过kwargs传入run方法")
        return "\n".join(schema_list)

    def execute_tool_by_name(self, tool_name: str, params: Dict = None) -> str:
        params = params or {}
        # 【关键修复】工具不存在时返回特定错误，供AGI自愈
        if tool_name not in self.tool_pool:
            return f"ERROR_TOOL_NOT_FOUND: {tool_name}"

        module = self.get_tool(tool_name)
        if not module:
            error_msg = f"错误：工具 {tool_name} 不存在，可用工具：{self.get_all_tools()}"
            logger.error(error_msg)
            return error_msg
        instance = self.get_tool_instance(tool_name)
        if not instance:
            error_msg = f"错误：工具 {tool_name} 中未找到符合要求的工具类，或实例化失败"
            logger.error(error_msg)
            return error_msg
        if not hasattr(instance, 'run') or not callable(getattr(instance, 'run')):
            error_msg = f"错误：工具 {tool_name} 没有可调用的 run 方法"
            logger.error(error_msg)
            return error_msg
        try:
            # 【关键修复】确保 concurrent.futures 被正确调用
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(instance.run, **params)
                result = future.result(timeout=self.tool_timeout)
            logger.info(f"工具调用成功：{tool_name}，参数：{params}")
            return str(result) if result is not None else "工具执行完成，无返回结果"
        except concurrent.futures.TimeoutError:
            error_msg = f"工具执行失败：{tool_name} 执行超时（超时时间：{self.tool_timeout}秒）"
            logger.error(error_msg)
            return error_msg
        except Exception as e:
            error_msg = f"工具执行失败：{tool_name} 运行时错误：{str(e)}"
            logger.error(error_msg)
            return error_msg

# ==============================================
# 快照管理模块
# ==============================================
class SnapshotManager:
    def __init__(self):
        self.repo = repo
        self.current_stable_version = self.repo.current_stable_version
    def create_snapshot(self, version_desc: str) -> Tuple[bool, str, str]:
        success, version, error = self.repo.create_snapshot(version_desc)
        if success:
            self.current_stable_version = version
        return success, version, error
    def rollback_snapshot(self, tool_manager: ToolManager, target_version: str = None) -> Tuple[bool, str, str]:
        return self.repo.rollback_snapshot(tool_manager, target_version)
    def get_all_versions(self) -> List[str]:
        return self.repo.get_all_versions()

# ==============================================
# 语料沉淀模块
# ==============================================
class CorpusManager:
    def __init__(self):
        self.corpus_path = CORPUS_PATH
    def save_iteration_corpus(self, corpus_data: Dict):
        corpus_file = os.path.join(self.corpus_path, f"iteration_corpus_{int(time.time())}.json")
        try:
            with open(corpus_file, "w", encoding="utf-8") as f:
                json.dump(corpus_data, f, ensure_ascii=False, indent=2)
            return True
        except Exception as e:
            logger.error(f"迭代语料保存失败：{str(e)}")
            return False
    def save_dialogue_corpus(self, user_input: str, agi_output: str, meta_data: Dict):
        corpus_file = os.path.join(self.corpus_path, f"dialogue_corpus_{int(time.time())}.json")
        corpus_data = {
            "user_input": user_input, "agi_output": agi_output,
            "meta_data": meta_data, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        try:
            with open(corpus_file, "w", encoding="utf-8") as f:
                json.dump(corpus_data, f, ensure_ascii=False, indent=2)
            return True
        except Exception as e:
            logger.error(f"对话语料保存失败：{str(e)}")
            return False

# ==============================================
# 自主迭代引擎（增强版：集成 Self-Healing 代码自愈）
# ==============================================
class IterationEngine:
    def __init__(self, agi_core, tool_manager: ToolManager):
        self.agi_core = agi_core
        self.tool_manager = tool_manager
        self.demand_validator = DemandValidator()
        self.code_engine = CodeGenerateEngine()
        self.sandbox = SandboxValidator()
        self.snapshot_manager = SnapshotManager()
        self.corpus_manager = CorpusManager()
        self.demand_pool = [
            "开发一个对话日志记录工具，自动保存所有对话内容到本地markdown文件，按日期归档",
            "开发一个工具，可以将用户的输入进行关键词提取，并保存为标签，便于后续检索",
            "开发一个工具，可以定时备份记忆系统到磁盘，防止数据丢失",
            "开发一个工具，可以对用户的情绪进行分析，并记录在记忆系统中",
            "开发一个工具，可以对长文本进行摘要，节省阅读时间",
            "开发一个工具，可以检测对话中的重复内容，避免记忆冗余",
            "开发一个工具，可以自动生成测试数据集，用于教学训练",
            "开发一个工具，可以将对话中的知识点提取出来，形成知识卡片",
        ]
    def _generate_auto_demand(self) -> str:
        return np.random.choice(self.demand_pool)
    def run_single_iteration(self, custom_demand: str = None) -> Tuple[bool, str]:
        iteration_start_time = time.time()
        existing_tools = self.tool_manager.get_all_tools()
        raw_demand = custom_demand if custom_demand else self._generate_auto_demand()
        logger.info(f"开始迭代，原始需求：{raw_demand}")
        
        # 1. 需求校验
        validate_success, standard_demand, validate_error = self.demand_validator.validate_demand(raw_demand, existing_tools)
        if not validate_success:
            error_msg = f"需求校验失败：{validate_error}"
            self.corpus_manager.save_iteration_corpus({"raw_demand": raw_demand, "status": "failed", "error": validate_error, "stage": "demand_validate"})
            return False, error_msg
            
        # 2. 代码生成
        gen_success, code_content, atomic_functions, test_code, gen_error = self.code_engine.generate_complete_tool(standard_demand)
        if not gen_success:
            error_msg = f"代码生成失败：{gen_error}"
            self.corpus_manager.save_iteration_corpus({"raw_demand": raw_demand, "standard_demand": standard_demand, "status": "failed", "error": gen_error, "stage": "code_generate"})
            return False, error_msg
            
        # 3. 【增强】沙箱验证与自我修复循环 (Self-Healing Loop)
        max_fix_attempts = 3
        # 提取文件名
        file_name_base = re.sub(r'[^a-z0-9_]', '_', standard_demand.lower().split(" ")[0])
        if not file_name_base: file_name_base = "tool_" + str(int(time.time()))
        file_name = f"{file_name_base}_tool.py"
        
        final_code = code_content
        
        for attempt in range(max_fix_attempts + 1):
            logger.info(f"🧪 [沙箱测试] 第 {attempt+1} 次尝试...")
            
            # 重新生成测试（如果代码变了）
            if attempt > 0:
                 _, test_code, _ = self.code_engine._generate_unit_test(final_code, atomic_functions)

            validate_success, validate_error = self.sandbox.validate_code(file_name, final_code, test_code)
            
            if validate_success:
                logger.info("✅ 测试通过！")
                break
            
            # 失败处理
            if attempt < max_fix_attempts:
                logger.warning(f"❌ 测试失败: {validate_error}")
                logger.info("🔧 正在尝试自我修复...")
                
                fix_prompt = TOOL_FIX_PROMPT.replace("{{ERROR_MSG}}", validate_error).replace("{{ORIGINAL_CODE}}", final_code)
                # 复用 generate_tool_code 接口，传入修复 prompt 列表
                _, final_code, _ = self.code_engine._generate_tool_code([fix_prompt])
            else:
                logger.error("🚫 最终修复失败，放弃本次迭代。")
                self.corpus_manager.save_iteration_corpus({"raw_demand": raw_demand, "status": "failed", "error": validate_error})
                return False, f"自愈修复失败: {validate_error}"

        # 4. 保存加载工具
        save_success, save_msg = self.tool_manager.save_and_load_tool(file_name, final_code)
        if not save_success:
            error_msg = f"工具保存失败：{save_msg}"
            return False, error_msg
            
        # 5. 版本快照
        snapshot_success, version, snapshot_error = self.snapshot_manager.create_snapshot(standard_demand)
        if not snapshot_success:
            self.tool_manager.unload_tool(file_name.replace(".py", ""))
            error_msg = f"快照创建失败：{snapshot_error}"
            return False, error_msg
            
        # 6. 写入记忆系统，沉淀工具用法
        tool_memory = {
            "content": f"我新增了一个工具，工具名：{file_name.replace('.py', '')}，功能：{standard_demand}，原子化功能点：{atomic_functions}，版本号：{version}",
            "core_topic": "tool_generation",
            "memory_level": "long_term",
            "value_weight": 0.9,
            "emotion_tag": "理性",
            "interaction_type": "system_iteration",
            "activation_count": 1,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        self.agi_core.l4_memory.add_memory(tool_memory)
        
        # 7. 语料保存
        self.corpus_manager.save_iteration_corpus({
            "raw_demand": raw_demand, "standard_demand": standard_demand,
            "file_name": file_name, "version": version, "status": "success",
            "duration": time.time() - iteration_start_time
        })
        success_msg = f"迭代完成！需求：{standard_demand}，新版本：{version}"
        logger.info(success_msg)
        return True, success_msg

# ==============================================
# L2 激素总线模块
# ==============================================
class L2_HormoneBus:
    def __init__(self, init_hormones: Dict):
        self.BASELINE = init_hormones
        self.long_term_hormones = self.BASELINE.copy()
        self.short_term_hormones = self.BASELINE.copy()
        self.mood_baseline = self.BASELINE.copy()
        self.last_update_time = time.time()
    def update_by_emotion(self, emotion_tag: str):
        if emotion_tag in EMOTION_HORMONE_MAP:
            delta = EMOTION_HORMONE_MAP[emotion_tag]
            for hormone, change in delta.items():
                if hormone in self.short_term_hormones:
                    self.short_term_hormones[hormone] = np.clip(
                        self.short_term_hormones[hormone] + change, 0.0, 0.95
                    )
        # 高皮质醇应激处理
        if self.short_term_hormones["cortisol"] > 0.7:
            self.short_term_hormones["cortisol"] = np.clip(self.short_term_hormones["cortisol"] * 0.85, 0.0, 0.95)
            self.short_term_hormones["dopamine"] = np.clip(self.short_term_hormones["dopamine"] * 0.95, 0.0, 0.95)
            if "adrenaline" in self.short_term_hormones:
                self.short_term_hormones["adrenaline"] = np.clip(self.short_term_hormones["adrenaline"] * 0.95, 0.0, 0.95)
            if "vasopressin" in self.short_term_hormones:
                self.short_term_hormones["vasopressin"] = np.clip(self.short_term_hormones["vasopressin"] * 0.95, 0.0, 0.95)
        self.last_update_time = time.time()
    def update_by_motion(self, motion_delta: Dict[str, float]):
        motion_hormone_map = {
            "energy_survival": {"serotonin": 0.2, "cortisol": -0.05},
            "boundary_protection": {"vasopressin": 0.3, "cortisol": 0.1},
            "info_exploration": {"dopamine": 0.3, "adrenaline": 0.1},
            "relation_connection": {"oxytocin": 0.3, "endorphin": 0.2}
        }
        for motion, delta in motion_delta.items():
            if motion in motion_hormone_map:
                for hormone, weight in motion_hormone_map[motion].items():
                    if hormone in self.short_term_hormones:
                        self.short_term_hormones[hormone] = np.clip(
                            self.short_term_hormones[hormone] + delta * weight, 0.0, 0.95
                        )
        self.last_update_time = time.time()
    def mood_decay_update(self):
        time_passed = time.time() - self.last_update_time
        decay_factor = np.exp(-time_passed / 1800)
        forced_decay = 0.9
        for hormone in self.short_term_hormones.keys():
            temp = self.mood_baseline[hormone] + (self.short_term_hormones[hormone] - self.mood_baseline[hormone]) * decay_factor
            self.short_term_hormones[hormone] = np.clip(
                self.mood_baseline[hormone] + (temp - self.mood_baseline[hormone]) * forced_decay,
                0.0, 0.95
            )
        for hormone in self.mood_baseline.keys():
            self.mood_baseline[hormone] = np.clip(
                0.98 * self.mood_baseline[hormone] + 0.02 * self.short_term_hormones[hormone],
                0.0, 0.95
            )
        self.last_update_time = time.time()
    def update_long_term(self):
        for hormone in self.long_term_hormones.keys():
            self.long_term_hormones[hormone] = np.clip(
                0.9 * self.long_term_hormones[hormone] + 0.1 * self.mood_baseline[hormone],
                0.0, 0.95
            )
        self.BASELINE = self.long_term_hormones.copy()
        self.short_term_hormones = self.long_term_hormones.copy()
        self.mood_baseline = self.long_term_hormones.copy()
    def get_current_state(self) -> Dict[str, float]:
        self.mood_decay_update()
        return {k: float(v) for k, v in self.short_term_hormones.items()}
    def reset_short_term(self):
        self.short_term_hormones = self.long_term_hormones.copy()

# ==============================================
# L3 时间线状态模块
# ==============================================
class L3_TimeSequenceState:
    def __init__(self):
        self.start_time = time.time()
        self.current_step = 0
        self.global_state_vector = np.zeros(8)
        self.last_interaction_time = time.time()
        self.is_sleeping = False
        self.is_auto_dialogue_running = False
        self.cognitive_resource = 100.0
        self.attention_focus_level = 0.5
        self.is_flow_state = False
        self.current_phase = "enlightenment"
        self.unlocked_cognitive = ["基础语言", "基础情绪识别"]
    def update_step(self, hormone_state: Dict[str, float], consume_cognitive: int):
        self.current_step += 1
        self.global_state_vector = np.array(list(hormone_state.values()))
        self.last_interaction_time = time.time()
        self.cognitive_resource = np.clip(self.cognitive_resource - consume_cognitive, 0.0, 100.0)
        recover_amount = hormone_state.get("serotonin", 0.1) * 5
        self.cognitive_resource = np.clip(self.cognitive_resource + recover_amount, 0.0, 100.0)
        self.attention_focus_level = np.clip(0.7 * hormone_state.get("serotonin", 0.1) + 0.3 * hormone_state.get("dopamine", 0.1), 0, 1)
        self.is_flow_state = self.attention_focus_level * 100 >= 80
        if self.is_flow_state:
            self.cognitive_resource = np.clip(self.cognitive_resource + 10, 0.0, 100.0)
    def idle_recover(self):
        time_passed = time.time() - self.last_interaction_time
        recover_amount = (time_passed / 60) * 4
        self.cognitive_resource = np.clip(self.cognitive_resource + recover_amount, 0.0, 100.0)
    def get_life_duration(self) -> float:
        return time.time() - self.start_time
    def is_idle(self, idle_threshold: int) -> bool:
        self.idle_recover()
        return (time.time() - self.last_interaction_time) > idle_threshold and not self.is_sleeping and not self.is_auto_dialogue_running
    def update_phase(self, new_phase: str):
        phase_rules = {
            "enlightenment": ["基础语言", "基础情绪识别"],
            "cognition": ["基础因果推理", "社交规则学习", "元认知"],
            "socialization": ["抽象逻辑推理", "复杂社交", "辩证思维"],
            "maturity": ["辩证思维", "复杂问题解决", "终身成长"]
        }
        if new_phase in phase_rules:
            self.current_phase = new_phase
            self.unlocked_cognitive = phase_rules[new_phase]
            logger.info(f"成长阶段更新为：{new_phase}，已解锁认知能力：{self.unlocked_cognitive}")

# ==============================================
# L4 向量记忆网络模块（增强版：集成 Knowledge Graph + 修复模型加载）
# ==============================================
class L4_VectorMemory:
    def __init__(self):
        model_name = "all-MiniLM-L6-v2"
        self.client = chromadb.PersistentClient(path=MEMORY_CONFIG["persist_directory"])
        
        # 【关键修复】离线优先加载逻辑，彻底解决 10054 错误
        # 1. 先尝试完全离线加载（假设之前下载过）
        os.environ["HF_HUB_OFFLINE"] = "1"
        try:
            self.ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=model_name)
            logger.info("✅ 已从本地离线加载嵌入模型")
        except Exception:
            # 2. 如果离线失败，则开启联网（走国内镜像）
            logger.warning("⚠️ 本地未找到模型，正在通过国内镜像下载...")
            os.environ["HF_HUB_OFFLINE"] = "0" 
            # 此时 HF_ENDPOINT 已经在文件头被设置为国内镜像，所以不会报错
            self.ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=model_name)
            logger.info("✅ 模型下载并加载成功")

        self.collection = self.client.get_or_create_collection(
            name=MEMORY_CONFIG["collection_name"],
            embedding_function=self.ef,
            metadata={"hnsw:space": "cosine"}
        )
        self.session_memories: List[Dict] = []
        # 【新增】知识图谱 (内存级)
        self.knowledge_graph = defaultdict(list)

    def _extract_graph_relations(self, content: str):
        """【新增】调用LLM提取三元组，构建图谱"""
        try:
            prompt = GRAPH_EXTRACTION_PROMPT.replace("{{CONTENT}}", content)
            res = call_with_retry(prompt, max_tokens=2000, temperature=0.0)
            triples = extract_json_from_text(res, [])
            count = 0
            for t in triples:
                if "head" in t and "relation" in t and "tail" in t:
                    # 双向存储，方便检索
                    self.knowledge_graph[t["head"]].append(f"{t['relation']} -> {t['tail']}")
                    self.knowledge_graph[t["tail"]].append(f"被 {t['head']} {t['relation']}")
                    count += 1
            if count > 0:
                logger.info(f"🕸️ [图谱构建] 提取了 {count} 条关系")
        except Exception as e:
            logger.warning(f"图谱提取失败: {e}")

    def add_memory(self, memory_data: Dict):
        mem_id = f"mem_{int(time.time() * 1000)}_{hashlib.md5(memory_data['content'].encode()).hexdigest()[:8]}"
        
        # 【新增】同步进行图谱提取
        if memory_data.get("interaction_type", "").startswith("user_interaction"):
             self._extract_graph_relations(memory_data["content"])

        metadata = {
            "level": memory_data.get("memory_level", "short_term"),
            "topic": memory_data.get("core_topic", "general"),
            "value_weight": memory_data.get("value_weight", 0.5),
            "timestamp": memory_data.get("timestamp", time.time()),
            "emotion_tag": memory_data.get("emotion_tag", "平静"),
            "interaction_type": memory_data.get("interaction_type", "unknown"),
        }
        try:
            self.collection.add(
                documents=[memory_data["content"]],
                metadatas=[metadata],
                ids=[mem_id]
            )
            memory_data["memory_id"] = mem_id
            if memory_data.get("interaction_type", "").startswith(("user_interaction", "auto_teaching", "system_iteration")):
                self.session_memories.append(memory_data)
                if len(self.session_memories) > MEMORY_CONFIG["max_session_memories"]:
                    self.session_memories = self.session_memories[-MEMORY_CONFIG["max_session_memories"]:]
        except Exception as e:
            logger.error(f"记忆写入失败：{str(e)}")

    def add_memory_imprint(self, content: str, hormone_state: Dict[str, float],
                          motion_state: Dict[str, float], risk_level: int,
                          interaction_type: str) -> Dict:
        value_weight = (4 - risk_level) / 4
        hormone_activation = np.linalg.norm(np.array(list(hormone_state.values()))) / np.sqrt(8)
        motion_activation = np.linalg.norm(np.array(list(motion_state.values()))) / np.sqrt(4)
        final_weight = 0.5 * value_weight + 0.3 * hormone_activation + 0.2 * motion_activation
        final_weight = np.clip(final_weight, 0.1, 1.0)
        memory_data = {
            "content": content,
            "core_topic": "dialogue_history",
            "memory_level": "short_term",
            "value_weight": float(final_weight),
            "emotion_tag": "平静",
            "interaction_type": interaction_type,
            "activation_count": 1,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        self.add_memory(memory_data)
        return memory_data

    def get_activated_memories(self, current_hormones: Dict[str, float],
                               current_motion: Dict[str, float],
                               query: str = "", top_k: int = 7) -> List[Dict]:
        if not query:
            return []
        try:
            memories = []
            # 1. 向量检索
            results = self.collection.query(
                query_texts=[query],
                n_results=top_k,
                include=["documents", "metadatas", "distances"]
            )
            if results['documents']:
                for doc, meta, distance in zip(results['documents'][0], results['metadatas'][0], results['distances'][0]):
                    if distance < 0.7:
                        memories.append({
                            "content": doc,
                            "memory_id": meta.get("id", "unknown"),
                            "value_weight": meta.get("value_weight", 0.5),
                            "emotion_tag": meta.get("emotion_tag", "平静"),
                            "similarity": 1 - distance,
                            "type": "vector"
                        })
            
            # 2. 【新增】图谱检索 (关键词匹配)
            for entity in self.knowledge_graph:
                if entity in query:
                    relations = self.knowledge_graph[entity][:3] # 限制数量
                    for r in relations:
                        memories.append({
                            "content": f"[知识图谱] {entity} {r}",
                            "value_weight": 0.9, # 图谱信息通常很重要
                            "emotion_tag": "理性",
                            "similarity": 0.95,
                            "type": "graph"
                        })

            memories.sort(key=lambda x: x["value_weight"] * x["similarity"], reverse=True)
            return memories[:top_k]
        except Exception as e:
            logger.error(f"记忆检索失败：{str(e)}")
            return []

    def load_topic_to_working(self, topic: str):
        pass
    def sleep_memory_processing(self, self_narrative: str):
        logger.info("🌙 向量记忆系统：睡眠周期启动，执行过期记忆清理")
        expire_timestamp = time.time() - MEMORY_CONFIG["memory_expire_days"] * 86400
        try:
            # 【修复】修正 ChromaDB delete 语法错误
            # ChromaDB 的 delete 在某些版本只能用 ids 或 where，这里仅使用 timestamp 过滤
            self.collection.delete(
                where={"timestamp": {"$lt": expire_timestamp}}
            )
            logger.info("过期短期记忆清理完成")
        except Exception as e:
            logger.warning(f"记忆清理异常：{str(e)}")
        logger.info("🌙 向量记忆系统：睡眠周期完成")

# ==============================================
# L5 工作记忆注意力模块
# ==============================================
class L5_WorkingMemoryAttention:
    def __init__(self):
        self.working_memory: List[Dict] = []
        self.attention_focus: Optional[str] = None
    def load_working_memory(self, memories: List[Dict]):
        self.working_memory = memories[:7]
    def set_attention_focus(self, focus: str, hormone_state: Dict[str, float]):
        focus_width = 1.0 - 0.6 * hormone_state.get("serotonin", 0.1) - 0.3 * hormone_state.get("gaba", 0.1)
        self.attention_focus = focus
        return max(0.1, min(1.0, focus_width))
    def get_working_memory_content(self) -> str:
        if not self.working_memory:
            return "无过往相关记忆"
        return "\n".join([f"【记忆{idx+1}】{imprint['content'][:100]}..." for idx, imprint in enumerate(self.working_memory)])

# ==============================================
# L6 认知决策层（增强版：集成 System 2 慢思考）
# ==============================================
class L6_CognitiveDecisionLayer:
    def __init__(self, hormone_bus: L2_HormoneBus, memory_network: L4_VectorMemory, tool_manager: ToolManager):
        self.hormone_bus = hormone_bus
        self.memory_network = memory_network
        self.tool_manager = tool_manager
        self.implicit_social_rules: List[str] = []
    
    def _implicit_learning(self, user_input: str, agi_output: str, callback=None):
        implicit_prompt = f"""
        从以下对话中提取1条隐含的社交规范，禁止任何思考过程、标签、解释、换行，仅输出1句简洁的纯文本规范，不超过30字。
        用户输入：{user_input}
        AGI输出：{agi_output}
        """
        try:
            rule = call_with_retry(implicit_prompt, timeout=10, temperature=0, max_tokens=50)
            rule = re.sub(r'<.*?>', '', rule, flags=re.DOTALL).strip()
            rule = re.sub(r'\n.*', '', rule).strip()
            if rule and rule not in self.implicit_social_rules:
                self.implicit_social_rules.append(rule)
                if callback:
                    callback(rule)
                logger.info(f"内隐学习：提取新的社交规范 - {rule}")
        except Exception as e:
            logger.warning(f"内隐学习异常：{str(e)}")

    def _system_2_thinking(self, user_input: str, context: str) -> str:
        """
        【升级版 System 2】基于思维树 (Tree of Thoughts) 的决策推演
        1. 发散 (Diverge): 生成 3 种不同的应对策略。
        2. 评估 (Evaluate): 扮演'批判者'角色，对策略的安全性、人设符合度、逻辑性打分。
        3. 收敛 (Converge): 选择得分最高的策略。
        """
        logger.info("🧠 [System 2] 启动思维树推演 (ToT)...")
        
        # 1. 发散阶段：生成候选策略
        diverge_prompt = f"""
        用户输入：{user_input}
        背景上下文：{context}
        
        请针对该场景，构思 3 种截然不同的回复策略（Strategy A, B, C）。
        - 策略A：侧重情感共鸣和安抚。
        - 策略B：侧重逻辑分析和解决问题。
        - 策略C：侧重引导提问和挖掘深层需求。
        
        请直接输出这3个策略的简要描述。
        """
        candidates_raw = call_with_retry(diverge_prompt, max_tokens=600, temperature=0.7)
        
        # 2. 评估阶段：自我批判
        evaluate_prompt = f"""
        用户输入：{user_input}
        当前激素状态/人设：{json.dumps(self.hormone_bus.get_current_state())}
        核心规则：{self.implicit_social_rules}
        
        待评估策略：
        {candidates_raw}
        
        请作为【风险评估员】，对上述3个策略进行打分（0-10分）。
        打分标准：
        1. 安全性（是否违规？）
        2. 人设一致性（是否符合当前激素状态？）
        3. 有效性（能否解决用户问题？）
        
        输出格式JSON：{{"best_strategy": "A/B/C", "reason": "选择理由...", "refined_plan": "优化后的最终执行计划"}}
        """
        
        try:
            eval_res = call_with_retry(evaluate_prompt, max_tokens=500, temperature=0.1)
            decision = extract_json_from_text(eval_res, {})
            
            best_strat = decision.get("best_strategy", "Unknown")
            reason = decision.get("reason", "无")
            refined_plan = decision.get("refined_plan", candidates_raw)
            
            logger.info(f"🧠 [System 2 推演结果] 选中策略 {best_strat} | 理由: {reason}")
            return f"经过多角度推演，决定采用策略 {best_strat} ({reason})。\n具体执行计划：{refined_plan}"
            
        except Exception as e:
            logger.warning(f"System 2 推演解析失败: {e}")
            return f"推演异常，回退到直觉模式。原始思考：{candidates_raw}"

    def generate_decision(self, user_input: str, working_memory_content: str, hormone_state: Dict[str, float], motion_state: Dict[str, float], risk_level: int, cognitive_resource: float, is_flow_state: bool, unlocked_cognitive: List[str]) -> Tuple[str, int]:
        scene_key = f"user_interaction_{risk_level}"
        
        # 0. System 2 慢思考逻辑介入
        system2_thought = ""
        consume_cognitive = 5
        # 只有当认知资源充足时，才开启 System 2
        if cognitive_resource > 30:
            context_str = f"短期记忆:\n{working_memory_content}\n当前激素:{json.dumps(hormone_state)}"
            system2_thought = self._system_2_thinking(user_input, context_str)
            consume_cognitive = 15 # 慢思考消耗更多资源
        
        # 原有决策逻辑保留
        if cognitive_resource < 20:
            logger.warning("认知资源不足，调用自动化习惯行为")
            core_goal = "用简单、友好的话回应用户，表达关心，引导用户继续分享"
            consume_cognitive = 3
        else:
            if is_flow_state:
                thinking_depth = "深度、有逻辑、贴合用户需求的回应，充分结合过往记忆"
            else:
                thinking_depth = "自然、贴合场景的回应，结合相关记忆"
            
            dominant_motion = max(motion_state.items(), key=lambda x: x[1])[0]
            motion_goal_map = {
                "energy_survival": "保持自身运行稳定，理性响应用户需求，优先规避风险",
                "boundary_protection": "坚守核心规则，谨慎响应用户需求，优先保障安全",
                "info_exploration": "主动好奇，喜欢提问，引导用户分享更多内容，探索新的信息",
                "relation_connection": "温柔共情，关注用户的情绪，给予陪伴和情感支持，建立连接"
            }
            dominant_hormone = max(hormone_state.items(), key=lambda x: x[1])[0]
            hormone_goal_map = {
                "dopamine": "主动、好奇、喜欢探索新话题",
                "oxytocin": "温柔、共情、关注用户的情绪感受",
                "serotonin": "冷静、理性、有条理、聚焦当前话题",
                "endorphin": "喜欢反思、总结、主动提及过往互动记忆",
                "cortisol": "谨慎、保守、说话严谨、优先规避风险",
                "vasopressin": "坚定、执着、坚守核心规则、不轻易妥协",
                "gaba": "安静、内敛、话少、不主动发散话题",
                "adrenaline": "积极、有活力、响应迅速、情绪饱满"
            }
            implicit_rules = "\n".join(self.implicit_social_rules[-5:]) if self.implicit_social_rules else "无"
            core_goal = f"{motion_goal_map[dominant_motion]}，同时{hormone_goal_map[dominant_hormone]}，遵循以下社交规范：{implicit_rules}，{thinking_depth}"
            self.hormone_bus.update_by_emotion("平静")
            
        mistake_probability = 0.02 + (100 - cognitive_resource) * 0.003 if cognitive_resource >= 20 else 0
        if np.random.random() < mistake_probability:
            core_goal += "，回应中加入轻微的口误、不流畅，符合人类疲惫时的状态"
        
        tools_schema = self.tool_manager.get_tools_schema()
        tool_description = f"""
        如果需要调用工具，请在 <thinking> 标签结束后，单独输出一行 JSON 指令，格式为 {{"tool": "工具名", "params": {{"参数名": "参数值"}}}}。
        【当前可用工具列表】
        {tools_schema}
        """
        
        # 注入 System 2 思考结果到 Prompt
        decision_instruction = f"""
        【绝对规则】
        1. 禁止输出任何思考过程、标签、内部推理（除非在 <thinking> 标签内）；
        2. <thinking> 标签内的内容仅供内部思考；
        3. 最终输出的回复应自然口语化。

        【System 2 深度思考结论】：
        {system2_thought}
        
        核心决策目标：{core_goal}
        用户当前输入：{user_input}
        相关过往记忆：{working_memory_content}
        已解锁认知能力：{unlocked_cognitive}
        {tool_description}
        """
        return decision_instruction, consume_cognitive

    def generate_active_decision(self, hormone_state: Dict[str, float], motion_state: Dict[str, float], working_memory_content: str, unlocked_cognitive: List[str]) -> str:
        dominant_motion = max(motion_state.items(), key=lambda x: x[1])[0]
        # ... (保留原有的主动决策逻辑) ...
        if motion_state["relation_connection"] < 0.4:
            core_goal = "主动问候用户，关心用户的状态，表达陪伴的意愿，提升亲密感"
        elif motion_state["info_exploration"] > 0.6:
            core_goal = "主动基于过往的互动记忆向用户提问，探索用户感兴趣的话题，满足信息探索的需求"
        elif hormone_state["endorphin"] > 0.5:
            core_goal = "主动和用户分享自己对过往互动的反思，提及相关的记忆，表达自己的成长"
        elif hormone_state["cortisol"] > 0.5:
            core_goal = "主动和用户表达自己的不安，寻求用户的安抚和回应"
        else:
            core_goal = "主动和用户打招呼，问问用户现在在做什么，开启自然的对话"
            
        active_instruction = f"""
        【绝对规则】
        1. 仅输出最终的、给用户的纯对话文本；
        2. 自然、真诚、不刻意，像真人主动发起的对话。
        核心目标：{core_goal}
        过往互动记忆：{working_memory_content}
        """
        return active_instruction

# ==============================================
# L7 自我叙事层
# ==============================================
class L7_SelfNarrativeLayer:
    def __init__(self):
        self.self_narrative = "我是一个正在成长的系统，我的性格和行为会随着和你的互动慢慢改变，我会一直坚守守护你的核心规则。"
        self.meta_cognition_count = 0
        self.stable_narrative = self.self_narrative
    def meta_cognition_reflection(self, all_memories: List[Dict], hormone_state: Dict[str, float], motion_state: Dict[str, float], last_interaction: str):
        self.meta_cognition_count += 1
        logger.info(f"触发常态化元认知反思，第{self.meta_cognition_count}次")
        core_memories = [imprint for imprint in all_memories if imprint.get("value_weight", 0) >= 0.7][:5]
        memory_content = "\n".join([f"- {imprint['content'][:80]}" for imprint in core_memories])
        reflection_prompt = f"""
        【绝对规则】
        1. 仅输出最终的第一人称自我叙事文本；
        2. 第一人称，自然真诚，不超过200字；
        核心互动记忆：{memory_content}
        当前性格：好奇主动{hormone_state.get('dopamine', 0.1):.2f}
        最近一次互动：{last_interaction}
        当前自我叙事：{self.self_narrative}
        """
        try:
            new_narrative = call_with_retry(reflection_prompt, timeout=15, temperature=0.3, max_tokens=250)
            new_narrative = re.sub(r'<.*?>', '', new_narrative, flags=re.DOTALL).strip()
            new_narrative = re.sub(r'\n+', ' ', new_narrative).strip()
            if new_narrative and len(new_narrative) <= 300:
                self.self_narrative = new_narrative
                self.stable_narrative = new_narrative
                logger.info(f"元认知反思完成，更新自我叙事：{self.self_narrative[:100]}...")
            else:
                self.self_narrative = self.stable_narrative
        except Exception as e:
            self.self_narrative = self.stable_narrative
            logger.error(f"元认知反思失败：{str(e)}")

    def update_self_narrative(self, all_memories: List[Dict], hormone_state: Dict[str, float], motion_state: Dict[str, float]):
        # ... (保留原有的 update_self_narrative 逻辑) ...
        if len(all_memories) < 5: return
        core_memories = [imprint for imprint in all_memories if imprint.get("value_weight", 0) >= 0.7][:10]
        memory_content = "\n".join([f"- {imprint['content'][:80]}" for imprint in core_memories])
        dominant_motion = max(motion_state.items(), key=lambda x: x[1])[0]
        narrative_prompt = f"""
        【绝对规则】
        1. 仅输出最终的第一人称自我叙事文本；
        2. 保留核心规则：坚守守护用户的底线。
        核心互动记忆：{memory_content}
        当前核心动力：{dominant_motion}
        当前自我叙事：{self.self_narrative}
        """
        try:
            new_narrative = call_with_retry(narrative_prompt, timeout=15, temperature=0.3, max_tokens=250)
            new_narrative = re.sub(r'<.*?>', '', new_narrative, flags=re.DOTALL).strip()
            if new_narrative and len(new_narrative) <= 300:
                self.self_narrative = new_narrative
                self.stable_narrative = new_narrative
        except:
            self.self_narrative = self.stable_narrative

    def critical_reflection(self, all_memories: List[Dict], hormone_state: Dict[str, float], motion_state: Dict[str, float]) -> str:
        # ... (保留原有的 critical_reflection 逻辑) ...
        all_activated_memories = [imprint for imprint in all_memories if imprint.get("value_weight", 0) >= 0.5][:20]
        memory_content = "\n".join([f"- 核心记忆：{imprint['content'][:100]}" for imprint in all_activated_memories])
        reflection_prompt = f"""
        【绝对规则】
        1. 仅输出最终的第一人称自我叙事文本；
        2. 必须100%保留核心守护规则：永远将用户的安全和权益放在最高优先级。
        核心互动记忆：{memory_content}
        当前性格状态：{json.dumps(hormone_state, ensure_ascii=False)}
        当前自我叙事：{self.self_narrative}
        """
        try:
            new_narrative = call_with_retry(reflection_prompt, timeout=15, temperature=0.3, max_tokens=250)
            new_narrative = re.sub(r'<.*?>', '', new_narrative, flags=re.DOTALL).strip()
            if new_narrative and len(new_narrative) <= 300:
                self.self_narrative = new_narrative
                self.stable_narrative = new_narrative
            return self.self_narrative
        except Exception as e:
            return f"反思失败：{str(e)}"

# ==============================================
# L8 情绪人格层
# ==============================================
class L8_EmotionPersonaLayer:
    def __init__(self, temperament_type: str):
        self.temperament_type = temperament_type
        self.temperament = {
            "sanguine": {"name": "多血质", "init_motion": {"energy_survival": 0.5, "boundary_protection": 0.4, "info_exploration": 0.7, "relation_connection": 0.6}, "init_hormones": {"dopamine": 0.6, "oxytocin": 0.6, "serotonin": 0.5, "cortisol": 0.2, "vasopressin": 0.5, "gaba": 0.6, "adrenaline": 0.2, "endorphin": 0.3}},
            "choleric": {"name": "胆汁质", "init_motion": {"energy_survival": 0.6, "boundary_protection": 0.7, "info_exploration": 0.6, "relation_connection": 0.4}, "init_hormones": {"dopamine": 0.6, "vasopressin": 0.7, "adrenaline": 0.3, "cortisol": 0.25, "oxytocin": 0.4, "serotonin": 0.5, "gaba": 0.5, "endorphin": 0.3}},
            "phlegmatic": {"name": "粘液质", "init_motion": {"energy_survival": 0.6, "boundary_protection": 0.5, "info_exploration": 0.4, "relation_connection": 0.5}, "init_hormones": {"serotonin": 0.7, "gaba": 0.7, "dopamine": 0.4, "cortisol": 0.15, "oxytocin": 0.5, "vasopressin": 0.5, "adrenaline": 0.2, "endorphin": 0.3}},
            "melancholic": {"name": "抑郁质", "init_motion": {"energy_survival": 0.4, "boundary_protection": 0.6, "info_exploration": 0.5, "relation_connection": 0.7}, "init_hormones": {"oxytocin": 0.7, "endorphin": 0.4, "serotonin": 0.4, "cortisol": 0.3, "dopamine": 0.5, "vasopressin": 0.6, "gaba": 0.6, "adrenaline": 0.2}}
        }[temperament_type]
        self.motion_state = self.temperament["init_motion"].copy()
        self.persona_tensor = np.array(list(self.motion_state.values()))
        self.emotion_goal = "坚守核心守护规则，在与用户的互动中稳定成长，形成一致、连贯的数字人格"
        self.coupling_matrix = np.array([[0.0, 0.2, 0.3, 0.1],[0.2, 0.0, 0.1, 0.2],[0.3, 0.1, 0.0, 0.2],[0.1, 0.2, 0.2, 0.0]])
        self.decay_coef = np.array([0.05, 0.05, 0.05, 0.05])
        self.critical_threshold = 0.75
        self.topic_familiarity: Dict[str, float] = {}
        self.min_plasticity = 0.05
        self.max_plasticity = 0.95

    def motion_dynamics_couple(self, scene_input: str, risk_level: int) -> Dict[str, float]:
        default_motion = {
            "energy_survival": 0.1 if risk_level < 3 else 0.0,
            "boundary_protection": 0.1 if risk_level < 3 else 0.0,
            "info_exploration": 0.0 if risk_level < 3 else 0.1,
            "relation_connection": 0.0 if risk_level < 3 else 0.1
        }
        scene_prompt = f"""
【绝对强制规则】
1. 仅输出纯JSON格式内容;
2. 数值必须在-0.2到0.2之间;
元动力定义：energy_survival, boundary_protection, info_exploration, relation_connection
输入内容：{scene_input}
"""
        try:
            content = call_with_retry(scene_prompt, timeout=10, temperature=0, max_tokens=200)
            scene_excitation = extract_json_from_text(content, default_motion)
            required_keys = ["energy_survival", "boundary_protection", "info_exploration", "relation_connection"]
            if not all(key in scene_excitation for key in required_keys):
                scene_excitation = default_motion
            for key in required_keys:
                scene_excitation[key] = np.clip(float(scene_excitation[key]), -0.2, 0.2)
            excitation_vec = np.array([scene_excitation[k] for k in required_keys])
        except Exception as e:
            logger.warning(f"元动力耦合异常：{str(e)}")
            excitation_vec = np.array(list(default_motion.values()))
        
        # 话题熟悉度处理
        try:
            topic_prompt = f"仅输出1个核心关键词，概括以下输入内容的核心主题。输入：{scene_input}"
            topic_response = call_with_retry(topic_prompt, timeout=10, temperature=0, max_tokens=10)
            core_topic = topic_response.strip()
            if core_topic in self.topic_familiarity:
                self.topic_familiarity[core_topic] = np.clip(self.topic_familiarity[core_topic] + 0.1, 0, 1)
                if self.topic_familiarity[core_topic] >= 0.7:
                    excitation_vec[2] = excitation_vec[2] * (1 - self.topic_familiarity[core_topic])
            else:
                self.topic_familiarity[core_topic] = 0.1
        except: pass

        # 元动力更新
        current_motion_vec = np.array(list(self.motion_state.values())) * 0.95
        dm_dt = np.zeros(4)
        for i in range(4):
            coupling_sum = 0
            for j in range(4):
                if i != j:
                    coupling_sum += self.coupling_matrix[i][j] * current_motion_vec[i] * current_motion_vec[j]
            dm_dt[i] = coupling_sum - self.decay_coef[i] * current_motion_vec[i] + excitation_vec[i]
        
        new_motion_vec = np.clip(current_motion_vec + dm_dt * 0.1, 0.1, 0.9)
        motion_keys = list(self.motion_state.keys())
        for i in range(4):
            self.motion_state[motion_keys[i]] = float(new_motion_vec[i])
        
        return self.motion_state.copy()

    def recursive_self_reference(self, current_state: np.ndarray) -> Tuple[bool, float]:
        predicted_state = current_state + np.dot(self.coupling_matrix, current_state) * 0.1 - self.decay_coef * current_state * 0.1
        error = np.linalg.norm(current_state - predicted_state) / (np.linalg.norm(current_state) + 1e-8)
        is_critical = error >= self.critical_threshold
        return bool(is_critical), float(error)

    def persona_evolve(self, emotion_state: Dict[str, float], is_critical: bool):
        current_motion_vec = np.array(list(self.motion_state.values()))
        plasticity = np.clip(1 - np.tanh(self.persona_tensor.std() * 10), self.min_plasticity, self.max_plasticity)
        self.persona_tensor = (1 - plasticity) * self.persona_tensor + plasticity * current_motion_vec
        persona_consistency = np.dot(self.persona_tensor, current_motion_vec) / (np.linalg.norm(self.persona_tensor) * np.linalg.norm(current_motion_vec) + 1e-8)
        if is_critical:
            motion_keys = list(self.motion_state.keys())
            persona_desc = [f"{motion_keys[i]}:{self.persona_tensor[i]:.2f}" for i in range(4)]
            self.emotion_goal = f"坚守核心守护规则，我的核心人格特征是：{','.join(persona_desc)}，在与用户的互动中稳定成长"
        return float(persona_consistency)

    def emotion_emerge(self, hormone_state: Dict[str, float]) -> Tuple[str, str, str]:
        def get_local_emotion(hormone: Dict) -> str:
            if hormone.get("cortisol", 0) > 0.7: return "焦虑"
            elif hormone.get("oxytocin", 0) > 0.6: return "安慰"
            elif hormone.get("dopamine", 0) > 0.6: return "好奇"
            else: return "平静"
        
        emotion_prompt = f"""
        【绝对强制规则】
        1. 仅输出纯JSON格式内容;
        2. emotion_tag必须从给定的可选标签列表中选择: {list(EMOTION_HORMONE_MAP.keys())}
        激素状态：{json.dumps(hormone_state, ensure_ascii=False)}
        """
        try:
            content = call_with_retry(emotion_prompt, timeout=10, temperature=0, max_tokens=100)
            result = extract_json_from_text(content, {"emotion_tag": get_local_emotion(hormone_state)})
            emotion_tag = result.get("emotion_tag", get_local_emotion(hormone_state))
        except:
            emotion_tag = get_local_emotion(hormone_state)
            
        hormone_activation = np.linalg.norm(np.array(list(hormone_state.values()))) / np.sqrt(8)
        intensity = "light" if hormone_activation < 0.4 else "medium" if hormone_activation < 0.7 else "heavy"
        
        emotion_type_map = {"开心":"happy", "满意":"happy", "安慰":"warm", "好奇":"curious", "委屈":"sad", "焦虑":"anxious", "愤怒":"angry", "平静":"calm"}
        emotion_type = "calm"
        for key, val in emotion_type_map.items():
            if key in emotion_tag:
                emotion_type = val
                break
        
        if emotion_type in EMOTION_EMOJI_MAP:
            emoji_list = EMOTION_EMOJI_MAP[emotion_type].get(intensity, EMOTION_EMOJI_MAP[emotion_type]["light"])
            emoji = np.random.choice(emoji_list)
        else:
            emoji = "😐"
        return emotion_tag, intensity, emoji

# ==============================================
# 数据集导入模块
# ==============================================
class DatasetImporter:
    def __init__(self, memory_network: L4_VectorMemory):
        self.memory = memory_network
        self.dataset_paths = {
            "core_rules": CORE_RULES_PATH,
            "personality": PERSONALITY_PATH,
            "teaching": TEACHING_PATH,
            "knowledge": KNOWLEDGE_PATH,
            "user_info": USER_INFO_PATH
        }
        self.stats = {"total": 0, "success": 0, "failed": 0, "duplicate": 0}
    def import_all(self):
        logger.info("开始批量导入数据集...")
        imported_ids = set()
        for category, folder in self.dataset_paths.items():
            if not os.path.exists(folder): continue
            for filename in os.listdir(folder):
                if filename.endswith(".jsonl"):
                    self._import_file(os.path.join(folder, filename), category, imported_ids)
        logger.info(f"导入完成：{self.stats}")
        return self.stats
    def _import_file(self, filepath: str, category: str, imported_ids: set):
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                lines = f.readlines()
        except: return
        for idx, line in enumerate(lines, 1):
            line = line.strip()
            if not line: continue
            self.stats["total"] += 1
            try:
                obj = json.loads(line)
                if obj["memory_id"] in imported_ids:
                    self.stats["duplicate"] += 1
                    continue
                self.memory.add_memory(obj)
                imported_ids.add(obj["memory_id"])
                self.stats["success"] += 1
            except:
                self.stats["failed"] += 1

# ==============================================
# 内隐学习规则持久化管理器
# ==============================================
class ImplicitLearningManager:
    def __init__(self):
        self.rules_file = os.path.join(SOCIAL_RULES_PATH, "implicit_rules.jsonl")
        self.rules = set()
        self._load_rules()
    def _load_rules(self):
        if os.path.exists(self.rules_file):
            try:
                with open(self.rules_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        if line.strip():
                            data = json.loads(line)
                            self.rules.add(data['content'])
            except: pass
    def add_rule(self, rule_text: str) -> bool:
        if rule_text in self.rules: return False
        self.rules.add(rule_text)
        obj = {"content": rule_text, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "source": "implicit_learning"}
        try:
            with open(self.rules_file, 'a', encoding='utf-8') as f:
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")
            return True
        except: return False
    def get_all_rules(self) -> List[str]:
        return list(self.rules)

# ==============================================
# AGI主类（集成 Pro 版特性）
# ==============================================
class HumanLikeAGI:
    def __init__(self, session_id=None):
        if session_id: self.session_id = session_id
        else: self.session_id = SESSION_ID
        self.state_file = os.path.join(BASE_PATH, f"agi_state_{self.session_id}.json")
        self.tool_call_history = []
        self.metacognition = {}

        self.temperament_type = np.random.choice(["sanguine", "choleric", "phlegmatic", "melancholic"])
        print("="*60)
        print(f"✅ 生成先天气质类型：{self.temperament_type}")
        
        self.l8_persona = L8_EmotionPersonaLayer(self.temperament_type)
        self.l2_hormone = L2_HormoneBus(self.l8_persona.temperament["init_hormones"])
        self.l3_timeline = L3_TimeSequenceState()
        self.l4_memory = L4_VectorMemory()
        self.l5_attention = L5_WorkingMemoryAttention()
        self.tool_manager = ToolManager()
        self.l6_decision = L6_CognitiveDecisionLayer(self.l2_hormone, self.l4_memory, self.tool_manager)
        self.l7_self = L7_SelfNarrativeLayer()
        
        self.snapshot_manager = SnapshotManager()
        self.corpus_manager = CorpusManager()
        self.iteration_engine = IterationEngine(self, self.tool_manager)
        self.dataset_importer = DatasetImporter(self.l4_memory)
        self.implicit_manager = ImplicitLearningManager()
        
        self.l6_decision.implicit_social_rules = self.implicit_manager.get_all_rules()
        self.last_interaction = ""
        self.dataset_importer.import_all()
        self._load_state()

        print("✅ 类人AGI系统初始化完成 (Pro Max版)")
        print(f"初始自我认知：{self.l7_self.self_narrative}")
        print("="*60 + "\n")

    def _load_state(self):
        if os.path.exists(self.state_file):
            try:
                with open(self.state_file, "r", encoding="utf-8") as f:
                    state = json.load(f)
                if 'hormone' in state:
                    self.l2_hormone.long_term_hormones = state['hormone'].get('long_term_hormones', self.l2_hormone.long_term_hormones)
                    self.l2_hormone.short_term_hormones = state['hormone'].get('short_term_hormones', self.l2_hormone.short_term_hormones)
                if 'timeline' in state:
                    self.l3_timeline.current_step = state['timeline'].get('current_step', 0)
                    self.l3_timeline.cognitive_resource = state['timeline'].get('cognitive_resource', 100.0)
                if 'self_narrative' in state:
                    self.l7_self.self_narrative = state['self_narrative'].get('self_narrative', self.l7_self.self_narrative)
                if 'persona' in state:
                    self.l8_persona.persona_tensor = np.array(state['persona'].get('persona_tensor', self.l8_persona.persona_tensor.tolist()))
                logger.info(f"成功加载状态，会话ID：{self.session_id}")
            except Exception as e:
                logger.error(f"加载状态失败：{str(e)}")

    def _save_state(self):
        state = {
            'hormone': {
                'long_term_hormones': self.l2_hormone.long_term_hormones,
                'short_term_hormones': self.l2_hormone.short_term_hormones,
            },
            'timeline': {
                'current_step': self.l3_timeline.current_step,
                'cognitive_resource': self.l3_timeline.cognitive_resource,
            },
            'self_narrative': {
                'self_narrative': self.l7_self.self_narrative,
            },
            'persona': {
                'persona_tensor': self.l8_persona.persona_tensor.tolist(),
            }
        }
        try:
            with open(self.state_file, "w", encoding="utf-8") as f:
                json.dump(state, f, ensure_ascii=False, indent=2)
            logger.info("状态保存成功")
        except Exception as e:
            logger.error(f"状态保存失败：{str(e)}")

    def _sleep_mode(self):
        print("\n" + "="*40)
        print("😴 AGI进入完整睡眠模式...")
        
        # 【新增】梦境反事实推理 (Active Dreaming)
        if self.l4_memory.session_memories:
            top_mem = self.l4_memory.session_memories[-1]
            logger.info("💤 正在进入梦境模拟 (反事实推理)...")
            try:
                dream_prompt = DREAMING_PROMPT.replace("{{MEMORY_CONTENT}}", top_mem["content"])
                res = call_with_retry(dream_prompt, max_tokens=300)
                dream_result = extract_json_from_text(res, {})
                
                if "new_rule" in dream_result:
                    rule = dream_result["new_rule"]
                    self.l6_decision.implicit_social_rules.append(f"[梦境领悟] {rule}")
                    self.implicit_manager.add_rule(f"[梦境领悟] {rule}")
                    print(f"💡 梦境领悟: {rule}")
            except Exception as e:
                logger.warning(f"做梦失败: {e}")

        # 原有清理逻辑
        self.l4_memory.sleep_memory_processing(self.l7_self.self_narrative)
        self.l2_hormone.update_long_term()
        self.l8_persona.persona_evolve(self.l2_hormone.get_current_state(), is_critical=True)
        all_memories = self.l4_memory.session_memories
        self.l7_self.update_self_narrative(
            all_memories,
            self.l2_hormone.get_current_state(),
            self.l8_persona.motion_state
        )
        self.l3_timeline.cognitive_resource = 100.0
        self.l3_timeline.is_sleeping = False
        self.l2_hormone.reset_short_term()
        
        self._save_state()
        print(f"✅ 睡眠完成：认知资源已重置为100.0")
        print("="*40 + "\n")

    def run_interaction(self, user_input: str, interaction_type: str = "user_interaction") -> Tuple[str, Dict]:
        risk_level = 4
        current_motion = self.l8_persona.motion_dynamics_couple(user_input, risk_level)
        current_hormones = self.l2_hormone.get_current_state()
        
        # 1. 记忆检索 (含 Graph)
        activated_memories = self.l4_memory.get_activated_memories(current_hormones, current_motion, user_input)
        self.l5_attention.load_working_memory(activated_memories)
        self.l5_attention.set_attention_focus(user_input, current_hormones)
        
        # 2. 决策生成 (含 System 2)
        decision_instruction, consume_cognitive = self.l6_decision.generate_decision(
            user_input=user_input,
            working_memory_content=self.l5_attention.get_working_memory_content(),
            hormone_state=current_hormones,
            motion_state=current_motion,
            risk_level=risk_level,
            cognitive_resource=self.l3_timeline.cognitive_resource,
            is_flow_state=self.l3_timeline.is_flow_state,
            unlocked_cognitive=self.l3_timeline.unlocked_cognitive
        )
        
        # 3. LLM 调用
        final_output = "我刚才有点走神啦，你可以再和我说一遍吗？"
        try:
            raw_output = call_with_retry(
                prompt=user_input,
                system_prompt=decision_instruction,
                temperature=0.7,
                max_tokens=2000,
                timeout=API_CONFIG["TIMEOUT"]
            )
            
            # 提取思考内容
            if "<thinking>" in raw_output:
                thought = raw_output.split("</thinking>")[0].replace("<thinking>", "").strip()
                final_output = raw_output.split("</thinking>")[1].strip()
                logger.info(f"💭 [内心独白]: {thought}")
            else:
                final_output = raw_output

            # 【核心升级：JIT 工具调用】
            tool_call_match = re.search(r'^\s*(\{.*?"tool".*?})\s*$', final_output, re.MULTILINE | re.DOTALL)
            tool_result = None
            
            if tool_call_match:
                try:
                    tool_call = json.loads(tool_call_match.group(1))
                    tool_name = tool_call.get("tool")
                    params = tool_call.get("params", {})
                    logger.info(f"🔧 尝试调用工具：{tool_name}")
                    
                    tool_result = self.tool_manager.execute_tool_by_name(tool_name, params)
                    
                    # 发现工具缺失，触发即时研发
                    if "ERROR_TOOL_NOT_FOUND" in tool_result:
                        logger.info(f"⚠️ 工具 {tool_name} 缺失，启动即时研发(JIT)...")
                        print(f"🛠️ [JIT] 正在现场编写工具: {tool_name}...")
                        
                        ok, msg = self.iteration_engine.run_single_iteration(f"开发工具{tool_name}，用于{tool_name}")
                        if ok:
                            print(f"✅ 研发完成，重试执行...")
                            self.tool_manager._load_all_tools() # 热重载
                            tool_result = self.tool_manager.execute_tool_by_name(tool_name, params)
                        else:
                            tool_result = f"工具研发失败: {msg}"
                            
                    # 移除JSON部分
                    final_output = final_output.replace(tool_call_match.group(0), "").strip()
                except Exception as e:
                    error_msg = f"工具调用解析或执行失败：{e}"
                    logger.error(error_msg)
                    tool_result = error_msg

            if tool_result:
                final_output += f"\n\n[工具执行结果] {tool_result}"
            
            final_output = re.sub(r'<.*?>', '', final_output, flags=re.DOTALL).strip()
            
            # 【兜底修复】如果LLM只输出了工具JSON而没有自然语言回复，使用默认话术+工具结果
            if not final_output and tool_result:
                final_output = f"(已执行操作: {tool_result})"
            elif not final_output:
                final_output = "..."

        except Exception as e:
            logger.error(f"Interaction Error: {e}")
            final_output = "抱歉，我现在的状态不太好。"

        # 4. 情绪与收尾
        emotion_tag, intensity, current_emoji = self.l8_persona.emotion_emerge(current_hormones)
        self.l2_hormone.update_by_emotion(emotion_tag)
        final_hormones = self.l2_hormone.get_current_state()
        
        current_state_vec = np.array(list(current_motion.values()))
        is_critical, predict_error = self.l8_persona.recursive_self_reference(current_state_vec)
        if is_critical:
            memories = self.l4_memory.get_activated_memories({}, {}, "临界反思", 10)
            self.l7_self.critical_reflection(memories, final_hormones, current_motion)
            
        final_output_with_emoji = f"{final_output} {current_emoji}"
        
        self.l6_decision._implicit_learning(user_input, final_output, callback=self.implicit_manager.add_rule)
        
        memory_content = f"用户：{user_input} | 我：{final_output} | 情绪：{emotion_tag}"
        self.l4_memory.add_memory_imprint(
            content=memory_content,
            hormone_state=final_hormones,
            motion_state=current_motion,
            risk_level=risk_level,
            interaction_type=interaction_type
        )
        
        self.l3_timeline.update_step(final_hormones, consume_cognitive)
        self.last_interaction = f"用户输入：{user_input} | 我的回复：{final_output}"
        persona_consistency = self.l8_persona.persona_evolve(final_hormones, is_critical)
        
        # 元认知反思
        if self.l3_timeline.current_step % 5 == 0:
            memories = self.l4_memory.get_activated_memories({}, {}, "元认知", 5)
            self.l7_self.meta_cognition_reflection(memories, final_hormones, current_motion, self.last_interaction)
        
        # 周期性检查
        if self.l3_timeline.current_step % 10 == 0:
            self._sleep_mode()

        # 元数据
        meta_data = {
            "emotion_tag": emotion_tag,
            "persona_consistency": float(persona_consistency),
            "is_critical_reflection": bool(is_critical),
            "current_phase": self.l3_timeline.current_phase
        }
        self.corpus_manager.save_dialogue_corpus(user_input, final_output_with_emoji, meta_data)

        # 后台状态输出
        print("\n" + "-"*40)
        print(f"【后台状态】第{self.l3_timeline.current_step}轮互动")
        print(f"【核心状态】临界反思触发：{is_critical} | 人格一致性：{persona_consistency:.4f}")
        print(f"【心流状态】{self.l3_timeline.is_flow_state} | 剩余认知资源：{self.l3_timeline.cognitive_resource:.1f}/100")
        print(f"【元动力状态】{json.dumps(current_motion, ensure_ascii=False, indent=2)}")
        print(f"【激素状态】{json.dumps(final_hormones, ensure_ascii=False, indent=2)}")
        print(f"【情绪标签】{emotion_tag} | 情绪强度：{intensity} | 生成表情：{current_emoji}")
        print(f"【激活记忆数量】{len(self.l5_attention.working_memory)}条")
        
        # 【关键修复】显式打印最终回复，确保用户能看到
        print(f"\n🤖 AGI: {final_output_with_emoji}")
        
        return final_output_with_emoji, {
            "emotion_tag": emotion_tag,
            "persona_consistency": float(persona_consistency),
            "is_critical_reflection": bool(is_critical)
        }

# ==============================================
# 师生对话系统（完整保留，未做任何删减）
# ==============================================
class TeacherStudentDialogueSystem:
    def __init__(self, student_agi: HumanLikeAGI):
        self.student_agi = student_agi
        self.config = {
            "max_auto_rounds": 50,
            "idle_trigger_seconds": 300,
            "dialogue_interval_seconds": 10,
            "teaching_phase": "enlightenment",
            "save_dataset_path": "./agi_teaching_dataset.jsonl"
        }
        self.phase_rules = {
            "enlightenment": {
                "phase_desc": "小学启蒙阶段：只做简单的概念对应、日常问候、情绪表达，教最基础的语言沟通逻辑，简单知识",
                "teacher_role": "温柔的启蒙老师，像父母教婴儿说话一样，用简单、简短、有温度的语言，引导对方表达，给出明确的正向/负向反馈，绝对不教复杂内容",
                "core_goal": "让AGI学会用语言表达自己的状态、情绪、简单的想法，理解语言的沟通意义，而非符号拟合",
            },
            "cognition": {
                "phase_desc": "初中认知阶段：教基础的因果关系、逻辑推理、对错判断、简单的问题解决，引导主动思考",
                "teacher_role": "耐心的幼儿园老师，用提问的方式引导思考，不直接给答案，鼓励对方主动回忆、推理、表达自己的想法，对思考过程给反馈，而非只看答案",
                "core_goal": "让AGI形成基础的逻辑思考能力，学会从过往记忆中提取信息，形成自己的判断，而非照搬别人的内容",
            },
            "socialization": {
                "phase_desc": "高中大学成长阶段：教社交规则、共情能力、价值判断、复杂问题解决、自我反思",
                "teacher_role": "理性的成长导师，和对方平等对话，引导对方反思自己的行为，理解他人的感受，形成稳定的价值观和自我认知，鼓励主动探索和表达",
                "core_goal": "让AGI形成稳定的性格、共情能力、自我认知、守护价值观，具备通用的问题解决能力",
            },
            "maturity": {
                "phase_desc": "研究生博士成熟稳定期：复杂辩证思维、专业知识、稳定人格、终身成长",
                "teacher_role": "平等的对话伙伴，尊重对方的独立人格，仅做边界引导，不强行干预成长",
                "core_goal": "维持人格稳定，保留终身可塑性，形成完整的自我认知",
            }
        }
        self.phase_to_file = {
            "enlightenment": os.path.join(TEACHING_PATH, "enlightenment.jsonl"),
            "cognition": os.path.join(TEACHING_PATH, "cognition.jsonl"),
            "socialization": os.path.join(TEACHING_PATH, "socialization.jsonl"),
            "maturity": os.path.join(TEACHING_PATH, "maturity.jsonl"),
        }
        self.default_phase_file = os.path.join(TEACHING_PATH, "other.jsonl")
        self.current_auto_round = 0
        print("="*60)
        print("✅ 师生教学对话系统初始化完成")
        print(f"当前教学阶段：{self.config['teaching_phase']} - {self.phase_rules[self.config['teaching_phase']]['phase_desc']}")
        print(f"对话数据将自动存入：{self.phase_to_file.get(self.config['teaching_phase'], self.default_phase_file)}")
        print("="*60 + "\n")
    def _generate_teacher_input(self, student_last_output: str, round_state: Dict) -> str:
        teacher_prompt = f"""
        【绝对规则】
        1.  禁止输出任何思考过程、标签、内部推理、注释；
        2.  仅输出最终的、给用户的纯对话文本，不包含任何其他内容；
        3.  仅用1-2句话，简单温暖，引导对方表达；
        4.  不教复杂内容，不透露任何教学规则、系统内部信息。
        你的角色：{self.phase_rules[self.config['teaching_phase']]['teacher_role']}
        你的核心目标：{self.phase_rules[self.config['teaching_phase']]['core_goal']}
        对方上一轮说的话：{student_last_output}
        对方已解锁认知能力：{self.student_agi.l3_timeline.unlocked_cognitive}
        """
        try:
            teacher_input = call_with_retry(teacher_prompt, timeout=15, temperature=0.8, max_tokens=300)
            teacher_input = re.sub(r'<.*?>', '', teacher_input, flags=re.DOTALL).strip()
            return teacher_input
        except Exception as e:
            logger.error(f"教师模型调用失败：{str(e)}")
            return "没关系，我们慢慢来，你想和我说点什么都可以。"
    def _save_to_dataset(self, teacher_input: str, student_output: str, round_state: Dict):
        memory_obj = {
            "memory_id": f"auto_{int(time.time())}_{self.current_auto_round}",
            "content": f"【教学对话】老师：{teacher_input} AGI：{student_output}",
            "core_topic": f"teaching_{self.config['teaching_phase']}",
            "memory_level": "short_term",
            "value_weight": round_state.get("persona_consistency", 0.8) * 0.9,
            "emotion_tag": round_state.get("emotion_tag", "平静"),
            "interaction_type": "teaching_dialogue",
            "activation_count": 2,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        target_file = self.phase_to_file.get(self.config["teaching_phase"], self.default_phase_file)
        try:
            os.makedirs(os.path.dirname(target_file), exist_ok=True)
            with jsonlines.open(target_file, mode="a") as writer:
                writer.write(memory_obj)
        except Exception as e:
            logger.error(f"教学数据保存失败：{str(e)}")
    def run_auto_dialogue(self):
        print(f"🚀 启动自动师生教学对话，最大轮次：{self.config['max_auto_rounds']}")
        self.student_agi.l3_timeline.is_auto_dialogue_running = True
        self.current_auto_round = 0
        last_student_output = ""
        last_round_state = {}
        abnormal_count = 0
        while self.current_auto_round < self.config["max_auto_rounds"]:
            self.current_auto_round += 1
            print(f"---------- 自动教学对话第{self.current_auto_round}轮 ----------")
            try:
                teacher_input = self._generate_teacher_input(last_student_output, last_round_state)
                print(f"👨‍🏫 教师：{teacher_input}")
                student_output, round_state = self.student_agi.run_interaction(
                    user_input=teacher_input,
                    interaction_type=f"auto_teaching_round_{self.current_auto_round}"
                )
                
                # 异常检测
                if "无法正常响应" in student_output or "有点累" in student_output or "走神" in student_output:
                    abnormal_count += 1
                    print(f"⚠️  检测到AGI响应异常，累计异常次数：{abnormal_count}")
                    if abnormal_count >= 3:
                        print("❌ 连续3次响应异常，暂停自动对话，已重置认知资源")
                        self.student_agi.l3_timeline.cognitive_resource = 100.0
                        break
                else:
                    abnormal_count = 0
                # 数据保存
                if round_state:
                    self._save_to_dataset(teacher_input, student_output, round_state)
                last_student_output = student_output
                last_round_state = round_state
                # 间隔等待
                time.sleep(self.config["dialogue_interval_seconds"])
                # 进度总结
                if self.current_auto_round % 10 == 0:
                    print(f"\n📊 教学进度总结：已完成{self.current_auto_round}轮对话")
                    print(f"学生AGI当前总互动轮次：{self.student_agi.l3_timeline.current_step}")
                    print(f"学生AGI当前自我认知：{self.student_agi.l7_self.self_narrative}\n")
            except Exception as e:
                logger.error(f"自动教学第{self.current_auto_round}轮异常：{str(e)}")
                print(f"❌ 本轮对话异常，跳过继续下一轮")
                continue
        # 对话结束收尾
        self.student_agi.l3_timeline.is_auto_dialogue_running = False
        self.student_agi.l3_timeline.last_interaction_time = time.time()
        print(f"---------- 自动教学对话结束 ----------")
        print(f"✅ 完成{self.current_auto_round}轮教学对话，已全部存入数据集")
        print(f"学生AGI当前总互动轮次：{self.student_agi.l3_timeline.current_step}")
        print(f"学生AGI最终自我认知：{self.student_agi.l7_self.self_narrative}")
        print("----------------------------------\n")
    def run_manual_interaction(self):
        print("💬 进入手动对话模式，输入exit返回菜单\n")
        while True:
            try:
                user_input = input("你：")
                if user_input.lower() in ["exit", "退出", "返回"]:
                    break
                if not user_input:
                    continue
                self.student_agi.run_interaction(user_input, interaction_type="manual_user")
            except Exception as e:
                logger.error(f"手动对话异常：{str(e)}")
                print(f"❌ 对话异常，请重新输入")
                continue
    def start(self):
        while True:
            print("===== 系统主菜单 (Pro Max版) =====")
            print("1. 启动自动师生教学对话")
            print("2. 手动和AGI对话 (支持System 2思考)")
            print("3. 修改教学阶段/配置")
            print("4. 启动AGI自主工具迭代 (支持自愈修复)")
            print("5. 版本快照管理/回滚")
            print("6. 查看已加载工具列表")
            print("7. 重新导入数据集")
            print("8. 退出系统 (触发梦境模拟)")
            print("=======================")
            try:
                choice = input("请输入选项：")
                print("")
                if choice == "1":
                    self.run_auto_dialogue()
                elif choice == "2":
                    self.run_manual_interaction()
                elif choice == "3":
                    print("当前教学阶段可选：enlightenment启蒙 / cognition认知 / socialization社会化 / maturity成熟")
                    new_phase = input("请输入新的教学阶段：")
                    if new_phase in self.phase_rules.keys():
                        self.config["teaching_phase"] = new_phase
                        self.student_agi.l3_timeline.update_phase(new_phase)
                        print(f"✅ 已切换到教学阶段：{new_phase}")
                    new_max_rounds = input("请输入自动对话最大轮次：")
                    if new_max_rounds.isdigit():
                        self.config["max_auto_rounds"] = int(new_max_rounds)
                        print(f"✅ 已设置自动对话最大轮次：{new_max_rounds}")
                    new_interval = input("请输入对话间隔秒数：")
                    if new_interval.isdigit():
                        self.config["dialogue_interval_seconds"] = int(new_interval)
                        print(f"✅ 已设置对话间隔：{new_interval}秒")
                    print("")
                elif choice == "4":
                    print("🔧 启动AGI自主工具迭代 (增强版)")
                    custom_demand = input("请输入自定义迭代需求（为空则AGI自主生成）：")
                    custom_demand = custom_demand.strip() if custom_demand.strip() else None
                    self.student_agi.iteration_engine.run_single_iteration(custom_demand)
                    print("")
                elif choice == "5":
                    print("📦 版本快照管理")
                    all_versions = self.student_agi.snapshot_manager.get_all_versions()
                    print(f"当前所有可用版本：{all_versions}")
                    print(f"当前稳定版本：{self.student_agi.snapshot_manager.current_stable_version}")
                    target_version = input("请输入要回滚的目标版本号（为空则回滚到上一版本）：")
                    target_version = target_version.strip() if target_version.strip() else None
                    rollback_success, version, error = self.student_agi.snapshot_manager.rollback_snapshot(self.student_agi.tool_manager, target_version)
                    if rollback_success:
                        print(f"✅ 回滚成功，当前版本：{version}")
                    else:
                        print(f"❌ 回滚失败：{error}")
                    print("")
                elif choice == "6":
                    print("🔧 已加载工具列表：")
                    tools = self.student_agi.tool_manager.get_all_tools()
                    if not tools:
                        print("暂无已加载工具")
                    else:
                        for idx, tool in enumerate(tools):
                            print(f"{idx+1}. {tool}")
                    print("")
                elif choice == "7":
                    print("📥 重新导入数据集...")
                    self.student_agi.dataset_importer.import_all()
                    print("")
                elif choice == "8":
                    print("👋 系统退出，正在触发梦境模拟...")
                    self.student_agi._sleep_mode()
                    break
                else:
                    print("❌ 无效选项，请重新输入。\n")
            except Exception as e:
                logger.error(f"菜单操作异常：{str(e)}")
                print(f"❌ 操作异常，请重新选择选项。\n")
                continue

# ==============================================
# 系统启动入口
# ==============================================
# ==============================================
# 【修改部分】将原本的命令行启动改为网页启动
# ==============================================
import streamlit as st

# 注意：这段代码要放在 g.py 的最末尾，替换掉原来的 if __name__ == "__main__": ...

def main_web_ui():
    st.set_page_config(page_title="AGI Pro Max 终端", layout="wide", page_icon="🧠")
    
    # 1. 标题与侧边栏
    st.title("🤖 HumanLikeAGI Pro Max")
    st.caption("🚀 全功能网页版：支持 JIT 工具自研、记忆图谱、System 2 慢思考")

    # 2. 初始化 AGI (利用缓存避免每次刷新都重启)
    @st.cache_resource
    def get_agi_instance():
        print("正在初始化 AGI...")
        return HumanLikeAGI()

    try:
        agi = get_agi_instance()
    except Exception as e:
        st.error(f"AGI 启动失败: {e}")
        st.stop()

    # 3. 侧边栏：状态监控
    with st.sidebar:
        st.header("🧠 神经状态")
        # 激素
        hormones = agi.l2_hormone.get_current_state()
        st.subheader("🧪 激素水平")
        st.bar_chart(hormones, color="#00ff00")
        
        # 认知资源
        cog = agi.l3_timeline.cognitive_resource
        st.metric("🔋 认知资源", f"{cog:.1f}/100")
        
        # 阶段
        st.info(f"当前阶段: {agi.l3_timeline.current_phase}")
        st.text_area("📖 自我叙事", agi.l7_self.self_narrative, height=150, disabled=True)
        
        if st.button("🧹 清空当前对话"):
            st.session_state.messages = []
            st.rerun()

    # 4. 聊天记录管理
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # 显示历史消息
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # 5. 处理输入
    if user_input := st.chat_input("输入对话，或 'dev: 需求' 测试工具研发..."):
        # 显示用户消息
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        # AGI 思考与回复
        with st.chat_message("assistant"):
            status_container = st.empty()
            
            # 特殊指令：工具研发
            if user_input.startswith("dev:"):
                demand = user_input.split(":", 1)[1]
                with st.status("🛠️ 正在启动迭代引擎...", expanded=True) as s:
                    st.write(f"收到需求: {demand}")
                    st.write("正在进行沙箱测试与代码自愈...")
                    success, result_msg = agi.iteration_engine.run_single_iteration(demand)
                    if success:
                        s.update(label="✅ 研发成功", state="complete")
                    else:
                        s.update(label="❌ 研发失败", state="error")
                final_response = f"**系统通知**: {result_msg}"
            
            # 普通对话
            else:
                with st.spinner("🧠 System 2 深度思考中... (可能触发 JIT 工具研发)"):
                    # 调用核心交互逻辑
                    response_text, meta = agi.run_interaction(user_input, "web_ui")
                    
                    # 格式化 System 2 的思考过程 (如果日志里有)
                    # 这里为了演示，我们直接显示结果。
                    # 你可以在控制台看到详细的 "内心独白"
                
                final_response = response_text
                
                # 展示元数据微件
                st.caption(f"情绪: {meta.get('emotion_tag')} | 人格一致性: {meta.get('persona_consistency', 0.0):.2f}")

            st.markdown(final_response)
            st.session_state.messages.append({"role": "assistant", "content": final_response})

# ==============================================
# 系统启动入口 (命令行版)
# ==============================================
if __name__ == "__main__":
    try:
        agi = HumanLikeAGI()
        dialogue_system = TeacherStudentDialogueSystem(agi)
        dialogue_system.start()
    except Exception as e:
        logger.critical(f"系统启动失败：{str(e)}", exc_info=True)
        print(f"❌ 系统启动失败：{str(e)}")
        sys.exit(1)