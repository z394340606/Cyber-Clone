class MindmapGenerator:
    """生成简单的文本思维导图（Markdown格式）"""
    
    def generate(self, root_topic, subtopics, connections=None):
        lines = [f"# {root_topic}\n"]
        for i, topic in enumerate(subtopics, 1):
            lines.append(f"  - {topic}")
        if connections:
            lines.append("\n## 关联\n")
            for conn in connections:
                lines.append(f"  - {conn}")
        return "\n".join(lines)
    
    def save_to_markdown(self, content, filename):
        with open(filename, "w", encoding="utf-8") as f:
            f.write(content)
    
    # 新增：工具调用必需的run入口方法，适配传入的参数
    def run(self, topic, subtopics, connections=None):
        """工具调用统一入口，映射参数到原有生成逻辑"""
        return self.generate(root_topic=topic, subtopics=subtopics, connections=connections)