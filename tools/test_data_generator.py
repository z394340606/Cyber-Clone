import random
import json

class TestDataGenerator:
    """自动生成教学训练数据集（jsonl格式）"""
    
    def __init__(self):
        self.templates = [
            ("老师：我们今天学习打招呼。如果早上看到同学，应该说？", "AGI：早上好。"),
            ("老师：如果别人帮助了你，你应该说什么？", "AGI：谢谢。"),
            ("老师：当你做错事时，应该说什么？", "AGI：对不起。"),
            ("老师：看到朋友不开心，你可以问？", "AGI：你怎么了？"),
            ("老师：别人对你说谢谢，你应该怎么回答？", "AGI：不客气。"),
        ]
    
    def generate(self, count=10, output_file="test_data.jsonl"):
        with open(output_file, "w", encoding="utf-8") as f:
            for i in range(count):
                template = random.choice(self.templates)
                obj = {
                    "memory_id": f"test_{i}",
                    "content": f"【教学对话】{template[0]} {template[1]}",
                    "core_topic": "teaching_test",
                    "memory_level": "short_term",
                    "value_weight": 0.8,
                    "emotion_tag": "平静",
                    "interaction_type": "teaching_dialogue",
                    "activation_count": 2,
                    "timestamp": "2026-02-15 12:00:00"
                }
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        return output_file