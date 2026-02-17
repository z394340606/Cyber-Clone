import hashlib

class DuplicateDetector:
    """检测对话中的重复内容（基于MD5哈希）"""
    
    def __init__(self):
        self.seen_hashes = set()
    
    def hash_text(self, text):
        return hashlib.md5(text.encode('utf-8')).hexdigest()
    
    def is_duplicate(self, text):
        h = self.hash_text(text)
        if h in self.seen_hashes:
            return True
        self.seen_hashes.add(h)
        return False
    
    def reset(self):
        self.seen_hashes.clear()