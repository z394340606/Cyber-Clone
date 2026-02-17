import os
import shutil
import time
import threading
import json

class BackupTool:
    """定时备份记忆系统到磁盘"""
    
    def __init__(self, source_dir, backup_dir, interval_hours=24):
        self.source_dir = source_dir
        self.backup_dir = backup_dir
        self.interval = interval_hours * 3600
        self.running = False
        self.thread = None
        os.makedirs(backup_dir, exist_ok=True)
    
    def _backup(self):
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        backup_path = os.path.join(self.backup_dir, f"backup_{timestamp}")
        shutil.copytree(self.source_dir, backup_path)
        info = {"timestamp": timestamp, "source": self.source_dir, "destination": backup_path}
        with open(os.path.join(self.backup_dir, "backup_history.json"), "a") as f:
            f.write(json.dumps(info) + "\n")
        print(f"备份完成：{backup_path}")
    
    def _run(self):
        while self.running:
            self._backup()
            time.sleep(self.interval)
    
    def start(self):
        if not self.running:
            self.running = True
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()
    
    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=1)
    
    def backup_now(self):
        self._backup()