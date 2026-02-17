import re
from collections import Counter
import json
import os

class KeywordExtractor:
    """从用户输入中提取关键词，保存为标签"""
    
    def __init__(self, stopwords_file=None, tag_file="tags.json"):
        self.stopwords = set()
        if stopwords_file and os.path.exists(stopwords_file):
            with open(stopwords_file, "r", encoding="utf-8") as f:
                self.stopwords = set(line.strip() for line in f)
        self.tag_file = tag_file
        self.tags = self._load_tags()
    
    def _load_tags(self):
        if os.path.exists(self.tag_file):
            with open(self.tag_file, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}
    
    def _save_tags(self):
        with open(self.tag_file, "w", encoding="utf-8") as f:
            json.dump(self.tags, f, ensure_ascii=False, indent=2)
    
    def extract_keywords(self, text, top_k=5):
        words = re.findall(r'[\w]+', text)
        words = [w.lower() for w in words if w.lower() not in self.stopwords and len(w) > 1]
        counter = Counter(words)
        return [word for word, _ in counter.most_common(top_k)]
    
    def add_tags(self, user_id, keywords):
        if user_id not in self.tags:
            self.tags[user_id] = []
        for kw in keywords:
            if kw not in self.tags[user_id]:
                self.tags[user_id].append(kw)
        self._save_tags()
    
    def get_user_tags(self, user_id):
        return self.tags.get(user_id, [])
    
    def run(self, **kwargs):
        """
        统一工具调用入口，支持以下模式：
        1. 仅提供 text：提取关键词并返回。
        2. 仅提供 user_id：返回该用户的标签列表。
        3. 提供 user_id 和 keywords：为指定用户添加标签。
        4. 提供 user_id 和 text（可带 top_k）：提取关键词并自动添加到该用户，返回提取结果。
        参数：
            text (str): 需要提取关键词的文本。
            top_k (int): 提取的关键词数量，默认为 5。
            user_id (str): 用户标识。
            keywords (list): 要添加的关键词列表。
        返回：
            字典，包含操作结果或错误信息。
        """
        # 提取参数
        text = kwargs.get('text')
        top_k = kwargs.get('top_k', 5)
        user_id = kwargs.get('user_id')
        keywords = kwargs.get('keywords')
        
        # 情况1：仅提供 text -> 提取关键词
        if text and not user_id and not keywords:
            try:
                result = self.extract_keywords(text, top_k)
                return {"keywords": result, "message": "关键词提取成功"}
            except Exception as e:
                return {"error": f"提取关键词失败: {str(e)}"}
        
        # 情况2：仅提供 user_id -> 获取用户标签
        if user_id and not text and not keywords:
            try:
                tags = self.get_user_tags(user_id)
                return {"user_id": user_id, "tags": tags}
            except Exception as e:
                return {"error": f"获取标签失败: {str(e)}"}
        
        # 情况3：提供 user_id 和 keywords -> 添加标签
        if user_id and keywords and not text:
            if not isinstance(keywords, list):
                return {"error": "keywords 必须是一个列表"}
            try:
                self.add_tags(user_id, keywords)
                return {"user_id": user_id, "added_keywords": keywords, "message": "标签添加成功"}
            except Exception as e:
                return {"error": f"添加标签失败: {str(e)}"}
        
        # 情况4：提供 user_id 和 text -> 提取并自动添加
        if user_id and text:
            try:
                extracted = self.extract_keywords(text, top_k)
                self.add_tags(user_id, extracted)
                return {
                    "user_id": user_id,
                    "extracted_keywords": extracted,
                    "message": "关键词提取并已添加到用户标签"
                }
            except Exception as e:
                return {"error": f"提取并添加关键词失败: {str(e)}"}
        
        # 参数组合无效
        return {"error": "无效的参数组合，请提供有效的 text、user_id 或 keywords"}