import os
from datetime import datetime

class DialogueLogger:
    """自动保存对话内容到本地markdown文件，按日期归档"""
    
    def __init__(self, log_dir="logs/dialogues"):
        self.log_dir = log_dir
        os.makedirs(self.log_dir, exist_ok=True)
    
    def log(self, user_input: str, agi_output: str, metadata: dict = None):
        date_str = datetime.now().strftime("%Y-%m-%d")
        filename = os.path.join(self.log_dir, f"{date_str}.md")
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(filename, "a", encoding="utf-8") as f:
            f.write(f"## {timestamp}\n")
            f.write(f"**用户**: {user_input}\n\n")
            f.write(f"**AGI**: {agi_output}\n\n")
            if metadata:
                f.write(f"**元数据**: {metadata}\n\n")
            f.write("---\n\n")
    
    def log_interaction(self, user_input, agi_output, **kwargs):
        self.log(user_input, agi_output, kwargs)