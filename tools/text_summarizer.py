import re

class TextSummarizer:
    """对长文本进行摘要（提取关键句子）"""
    
    def summarize(self, text, max_sentences=3):
        sentences = re.split(r'[。！？]', text)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
        if len(sentences) <= max_sentences:
            return text
        return "。".join(sentences[:max_sentences]) + "。"
    
    def summarize_by_keywords(self, text, top_k=3):
        # 基于关键词的摘要（简化版）
        words = re.findall(r'[\w]+', text)
        word_freq = {}
        for w in words:
            word_freq[w] = word_freq.get(w, 0) + 1
        keywords = sorted(word_freq, key=word_freq.get, reverse=True)[:10]
        sentences = re.split(r'[。！？]', text)
        scored = []
        for s in sentences:
            score = sum(1 for kw in keywords if kw in s)
            scored.append((score, s))
        scored.sort(reverse=True)
        best = [s for score, s in scored[:top_k] if score > 0]
        if not best:
            return text[:200] + "..."
        return "。".join(best) + "。"