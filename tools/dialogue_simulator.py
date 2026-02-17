import random

class DialogueSimulator:
    """模拟多轮对话，用于测试AGI反应"""
    
    def __init__(self, scenarios=None):
        self.scenarios = scenarios or [
            ["你好", "最近怎么样？", "你在做什么？"],
            ["我喜欢吃苹果", "你喜欢什么水果？", "今天天气真好"],
            ["你能帮我吗？", "我有一个问题", "谢谢"]
        ]
    
    def generate_utterances(self, rounds=5, scenario_index=None):
        if scenario_index is not None:
            scenario = self.scenarios[scenario_index % len(self.scenarios)]
            return scenario[:rounds]
        result = []
        for _ in range(rounds):
            scenario = random.choice(self.scenarios)
            result.append(random.choice(scenario))
        return result
    
    def run(self, **kwargs):
        """
        统一的工具调用入口。
        参数：
            rounds (int): 生成的对话轮数，默认为5。
            scenario_index (int, optional): 指定场景的索引，如果提供则使用该场景，否则随机选择。
        返回：
            字典，包含生成的对话列表。
        """
        try:
            rounds = kwargs.get('rounds', 5)
            scenario_index = kwargs.get('scenario_index', None)
            utterances = self.generate_utterances(rounds=rounds, scenario_index=scenario_index)
            return {
                "utterances": utterances,
                "message": "对话生成成功"
            }
        except Exception as e:
            return {"error": f"生成对话失败: {str(e)}"}