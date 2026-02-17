#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
小说创作工具（带自动保存）
- 接收激素参数，调整创作风格
- 内置反套路机制
- 可选联网搜索获取灵感
- 自动保存到 novels/ 目录，文件名：书名_章节标识.txt
"""

import json
import os
import re
from typing import Dict, List, Optional

# 大模型客户端
import openai

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4")

client = openai.OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)

class NovelWriter:
    """
    小说创作工具
    """
    
    def __init__(self, web_search_tool=None):
        self.web_search = web_search_tool
        # 默认保存目录
        self.default_save_dir = os.path.join(os.getcwd(), "novels")
        os.makedirs(self.default_save_dir, exist_ok=True)
    
    def _sanitize_filename(self, name: str) -> str:
        """去除文件名中的非法字符"""
        return re.sub(r'[\\/*?:"<>|]', "", name).strip()
    
    def _call_llm(self, prompt: str, max_tokens: int = 2000, temperature: float = 0.7) -> str:
        try:
            response = client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            return f"调用大模型失败: {e}"
    
    def _build_style_instruction(self, hormones: Dict[str, float]) -> str:
        instruction = ""
        if hormones.get("dopamine", 0.5) > 0.6:
            instruction += "· 情节要富有创意，打破常规，充满惊喜和转折。\n"
        else:
            instruction += "· 情节发展要稳健，注重逻辑连贯性。\n"
        
        if hormones.get("oxytocin", 0.5) > 0.6:
            instruction += "· 人物情感要细腻真实，让读者产生共情。\n"
        else:
            instruction += "· 情感描写适度，以情节推进为主。\n"
        
        if hormones.get("cortisol", 0.3) > 0.6:
            instruction += "· 故事可以有一定的紧张感和冲突张力。\n"
        else:
            instruction += "· 整体氛围可以轻松一些。\n"
        
        if hormones.get("serotonin", 0.5) > 0.6:
            instruction += "· 叙述风格可以平静、深刻，注重内心刻画。\n"
        
        return instruction
    
    def _get_inspiration(self, keywords: List[str]) -> str:
        if not self.web_search:
            return ""
        inspiration = ""
        for kw in keywords:
            results = self.web_search.search(kw, count=2)
            for r in results:
                inspiration += f"- {r['title']}: {r['snippet']}\n"
        return inspiration
    
    def _save_content(self, content: str, filename: str, save_dir: Optional[str] = None) -> str:
        """保存内容到文件，返回文件路径"""
        if save_dir is None:
            save_dir = self.default_save_dir
        filepath = os.path.join(save_dir, filename)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
        return filepath
    
    def generate_outline(self, book_name: str, genre: str, keywords: List[str], hormones: Dict[str, float],
                        save_dir: Optional[str] = None) -> Dict:
        """
        生成小说大纲并保存
        :return: 包含大纲内容和文件路径的字典
        """
        style_instruction = self._build_style_instruction(hormones)
        keywords_str = "、".join(keywords)
        inspiration = self._get_inspiration(keywords)
        inspiration_text = f"可以借鉴的灵感素材：\n{inspiration}" if inspiration else ""
        
        prompt = f"""
你是一位富有创意的小说家，请根据以下要求创作一部独特的小说大纲，避免常见的套路和模板。

书名：{book_name}
题材：{genre}
关键词：{keywords_str}

创作风格要求：
{style_instruction}

{inspiration_text}

请提供：
1. 一个独特的世界观设定（避免常见的修仙、系统、穿越等烂大街设定，可以融合现实与幻想）
2. 主要人物小传（至少3位，人物要有复杂的动机，避免脸谱化）
3. 30章章节纲（每章用200字左右概括核心情节，情节发展要有意外性但符合内在逻辑）
4. 核心卖点：这部小说与同类作品相比，最独特的地方在哪里？

要求整体内容新颖、有深度，拒绝套路。
"""
        content = self._call_llm(prompt, max_tokens=3000, temperature=0.8)
        
        # 保存文件
        safe_book = self._sanitize_filename(book_name)
        filename = f"{safe_book}_大纲.txt"
        filepath = self._save_content(content, filename, save_dir)
        
        return {
            "content": content,
            "file": filepath
        }
    
    def write_chapter(self, book_name: str, outline: str, previous_chapters: List[str],
                     chapter_num: int, hormones: Dict[str, float], chapter_title: str = "",
                     save_dir: Optional[str] = None) -> Dict:
        """
        续写指定章节并保存
        :param chapter_title: 章节标题（可选）
        :return: 包含章节内容和文件路径的字典
        """
        style_instruction = self._build_style_instruction(hormones)
        prev_text = "\n".join(previous_chapters) if previous_chapters else "无"
        
        prompt = f"""
你是小说家，正在创作小说《{book_name}》。以下是已有的大纲和已写章节，请根据大纲续写第{chapter_num}章。

小说大纲：
{outline}

已写章节：
{prev_text}

创作风格要求：
{style_instruction}

请直接输出第{chapter_num}章的正文，字数约2000-3000字，注意与前文连贯，避免套路化发展。
"""
        content = self._call_llm(prompt, max_tokens=3000, temperature=0.75)
        
        # 保存文件
        safe_book = self._sanitize_filename(book_name)
        # 构建章节标识
        chapter_id = f"第{chapter_num}章"
        if chapter_title:
            safe_title = self._sanitize_filename(chapter_title)
            filename = f"{safe_book}_{chapter_id}_{safe_title}.txt"
        else:
            filename = f"{safe_book}_{chapter_id}.txt"
        filepath = self._save_content(content, filename, save_dir)
        
        return {
            "content": content,
            "file": filepath
        }
    
    def meta_reflection(self, content: str) -> str:
        prompt = f"""
你是一位资深编辑，请审阅以下小说片段，指出其中是否存在常见的套路化问题，并给出具体的改进建议。

小说片段：
{content[:2000]}

请分析：
1. 是否存在模式化的情节、人物或描写？
2. 有哪些地方可以让故事更独特、更有深度？
3. 给出2-3条具体的修改建议。
"""
        return self._call_llm(prompt, max_tokens=1000, temperature=0.5)
    
    def run(self, **kwargs) -> Dict:
        """
        工具调用入口，返回包含内容和文件路径的字典
        参数：
        - mode: 'outline' 或 'chapter' 或 'reflect'
        - book_name: 书名（必需）
        - genre: 题材（mode=outline时需要）
        - keywords: 关键词列表（mode=outline时需要）
        - outline: 大纲文本（mode=chapter时需要）
        - previous: 已写章节内容列表（mode=chapter时需要）
        - chapter_num: 章节号（mode=chapter时需要）
        - chapter_title: 章节标题（可选，mode=chapter时可用）
        - content: 要反思的内容（mode=reflect时需要）
        - hormones: 激素状态字典（可选）
        - save_dir: 保存目录（可选，默认 novels/）
        """
        mode = kwargs.get("mode", "outline")
        book_name = kwargs.get("book_name", "")
        hormones = kwargs.get("hormones", {})
        save_dir = kwargs.get("save_dir")
        
        if not book_name:
            return {"error": "缺少书名参数 book_name"}
        
        if mode == "outline":
            genre = kwargs.get("genre", "")
            keywords = kwargs.get("keywords", [])
            if not genre:
                return {"error": "缺少题材参数 genre"}
            result = self.generate_outline(book_name, genre, keywords, hormones, save_dir)
            return result
        
        elif mode == "chapter":
            outline = kwargs.get("outline", "")
            previous = kwargs.get("previous", [])
            chapter_num = kwargs.get("chapter_num", 1)
            chapter_title = kwargs.get("chapter_title", "")
            if not outline:
                return {"error": "缺少大纲参数 outline"}
            result = self.write_chapter(book_name, outline, previous, chapter_num, hormones, chapter_title, save_dir)
            return result
        
        elif mode == "reflect":
            content = kwargs.get("content", "")
            if not content:
                return {"error": "缺少反思内容 content"}
            advice = self.meta_reflection(content)
            return {"advice": advice}
        
        else:
            return {"error": f"未知模式 {mode}"}

# 独立测试
if __name__ == "__main__":
    writer = NovelWriter()
    # 测试生成大纲
    res = writer.run(
        mode="outline",
        book_name="深渊低语",
        genre="克苏鲁科幻",
        keywords=["旧神复苏", "意识上传", "不可名状"],
        hormones={"dopamine": 0.9, "oxytocin": 0.4}
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    
    # 测试生成第一章
    # 假设已经有了大纲内容，这里用测试大纲
    test_outline = "这是一个关于旧神的故事……"
    chap_res = writer.run(
        mode="chapter",
        book_name="深渊低语",
        outline=test_outline,
        previous=[],
        chapter_num=1,
        chapter_title="苏醒",
        hormones={"dopamine": 0.7, "cortisol": 0.8}
    )
    print(json.dumps(chap_res, indent=2, ensure_ascii=False))