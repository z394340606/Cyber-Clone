import json
import os
from datetime import datetime

class KnowledgeCard:
    """从对话中提取知识点，形成知识卡片"""
    
    def __init__(self, card_file="knowledge_cards.json"):
        self.card_file = card_file
        self.cards = self._load()
    
    def _load(self):
        if os.path.exists(self.card_file):
            with open(self.card_file, "r", encoding="utf-8") as f:
                return json.load(f)
        return []
    
    def _save(self):
        with open(self.card_file, "w", encoding="utf-8") as f:
            json.dump(self.cards, f, ensure_ascii=False, indent=2)
    
    def extract(self, text, topic=None):
        card = {
            "id": len(self.cards),
            "topic": topic or "general",
            "content": text,
            "timestamp": datetime.now().isoformat()
        }
        self.cards.append(card)
        self._save()
        return card
    
    def search(self, keyword):
        return [c for c in self.cards if keyword in c["content"]]
    
    def run(self, input_text=None, **kwargs):
        """
        统一的工具调用入口。
        支持三种调用方式：
        1. run("要提取的文本")                 -> 调用 extract
        2. run(text="要提取的文本", topic="主题") -> 调用 extract
        3. run(keyword="关键词")               -> 调用 search
        """
        if input_text is not None:
            # 位置参数方式：视为要提取的文本
            return self.extract(input_text, kwargs.get('topic'))
        elif 'text' in kwargs:
            # 关键字参数方式：提取知识点
            return self.extract(kwargs['text'], kwargs.get('topic'))
        elif 'keyword' in kwargs:
            # 关键字参数方式：搜索知识卡片
            return self.search(kwargs['keyword'])
        else:
            # 无有效参数时返回错误信息
            return {"error": "请提供文本内容（text）或搜索关键词（keyword）"}