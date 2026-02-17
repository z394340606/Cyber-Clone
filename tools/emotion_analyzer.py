import json
import os
from datetime import datetime

class EmotionAnalyzerTool:
    """分析用户情绪并记录到历史（适配系统调用规范）"""
    
    def __init__(self, data_file="emotion_history.json"):
        self.data_file = data_file
        self.history = self._load()
    
    def _load(self):
        if os.path.exists(self.data_file):
            with open(self.data_file, "r", encoding="utf-8") as f:
                return json.load(f)
        return []
    
    def _save(self):
        with open(self.data_file, "w", encoding="utf-8") as f:
            json.dump(self.history, f, ensure_ascii=False, indent=2)
    
    def analyze(self, text):
        # 基于关键词的简单情绪识别
        emotions = {
            "开心": ["开心", "高兴", "快乐", "兴奋", "温暖", "珍贵", "美好"],
            "悲伤": ["悲伤", "难过", "伤心", "痛苦"],
            "愤怒": ["愤怒", "生气", "恼火", "气愤"],
            "恐惧": ["恐惧", "害怕", "担心", "焦虑"],
            "惊讶": ["惊讶", "吃惊", "意外"],
            "厌恶": ["厌恶", "讨厌", "恶心"],
            "中性": []
        }
        text_lower = text.lower()
        scores = {}
        for emotion, keywords in emotions.items():
            score = sum(1 for kw in keywords if kw in text_lower) / max(len(keywords), 1)
            scores[emotion] = score
        max_emotion = max(scores, key=scores.get)
        confidence = scores[max_emotion]
        if confidence == 0:
            max_emotion = "中性"
            confidence = 1.0
        return max_emotion, confidence
    
    def record(self, user_id, text, emotion, confidence):
        record = {
            "user_id": user_id,
            "timestamp": datetime.now().isoformat(),
            "text": text,
            "emotion": emotion,
            "confidence": confidence
        }
        self.history.append(record)
        self._save()
        return record
    
    def analyze_and_record(self, user_id, text):
        emotion, conf = self.analyze(text)
        return self.record(user_id, text, emotion, conf)

    # 系统强制要求的统一调用入口方法
    def run(self, **kwargs):
        """
        系统统一调用入口
        入参：kwargs中必须包含text（待分析的文本），可选user_id（用户ID，默认default）
        返回：分析结果字符串
        """
        # 提取入参
        text = kwargs.get("text", "")
        user_id = kwargs.get("user_id", "default")
        
        if not text:
            return "错误：缺少待分析的文本text参数"
        
        # 执行分析+记录
        emotion, confidence = self.analyze(text)
        self.record(user_id, text, emotion, confidence)
        
        # 返回格式化结果
        return f"情绪分析完成：文本情绪为【{emotion}】，置信度{confidence:.2%}，已记录到情绪历史文件"