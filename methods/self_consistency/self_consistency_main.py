import os
from ..mas_base import MAS
from ..utils import load_config

class SelfConsistency(MAS):
    def __init__(self, general_config, method_config_name=None):
        method_config_name = "config_main" if method_config_name is None else method_config_name
        super().__init__(general_config, method_config_name)

        self.general_config = general_config
        self.parallel_num = self.method_config["parallel_num"]
        self.history = []
    
    def save_history(self, query, query_index=None):
        import os, time, json
        
        dataset_name = self.general_config["test_dataset_name"]
        model_name = self.general_config["model_name"]
        mas_method = self.__class__.__name__
        
        output_dir = os.path.join("history", dataset_name, mas_method, model_name)
        os.makedirs(output_dir, exist_ok=True)
        
        filename = f"query{hash(query)}.json"
        filepath = os.path.join(output_dir, filename)
        
        history_data = {
            "query": query,
            "query_index": query_index,
            "timestamp": time.time(),
            "method": self.__class__.__name__,
            "history": self.history,
            "metadata": {
                "parallel_num": self.parallel_num
            }
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(history_data, f, ensure_ascii=False, indent=2)
        
        return filepath, history_data
    
    def inference(self, sample):
        query = sample["query"]
        query_index = sample.get("query_index")
        self.history = []
        
        # round 0: user
        self.history.append({"round": 0, "role": "user", "content": query})
        
        # parallel sampling
        agent_results = []
        for i in range(self.parallel_num):
            result = self.call_llm(prompt=query)
            agent_results.append(result)
            self.history.append({"round": 1, "role": f"agent_{i+1}", "content": result})

        # final decision
        final_decision_instruction = self.get_final_decision_instruction(query, agent_results)
        response = self.call_llm(prompt=final_decision_instruction)
        self.history.append({"round": 2, "role": "aggregator", "content": response})

        history_file, history_content = self.save_history(query, query_index)
        return {"response": response, "history_file": history_file, "history": history_content}
    
    def get_final_decision_instruction(self, query, agent_results):
        instruction = f"[Task]:\n{query}\n\n"

        for i, result in enumerate(agent_results):
            instruction += f"[Solution {i+1}]:\n{result}\n\n"

        instruction += "Given the task and all the above solutions, reason over them carefully and provide a final answer to the task."

        return instruction