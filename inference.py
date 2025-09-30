import os
import json
import argparse
import threading
import concurrent.futures
from tqdm import tqdm
import traceback
import sys  # 导入 sys 和 os
import os

from methods import get_method_class
from utils import reserve_unprocessed_queries, load_model_api_config, write_to_jsonl
# 导入我们的计费系统
from maas.utils.cost_manager import CostManager

import time

# 修改函数定义，接收 cost_manager 和 cost_lock
def process_sample(args, general_config, sample, output_path, lock, cost_manager, cost_lock):
    MAS_METHOD = get_method_class(args.method_name, args.test_dataset_name)
    mas = MAS_METHOD(general_config, method_config_name=args.method_config_name)
    save_data = sample.copy()
    try:
        mas_output = mas.inference(sample)
        if "response" not in mas_output:
            raise ValueError(f"The key 'response' is not found in the MAS output: {mas_output}")
        
        save_data["response"] = mas_output["response"]
        if "history_file" in mas_output:
            save_data["history_file"] = mas_output["history_file"]

        if hasattr(mas, 'history') and mas.history and "history" in mas_output:  
            history_output_path = output_path.replace('.jsonl', '_detailed_history.jsonl')  
            history_data = {  
                "query": sample["query"],  
                "history": mas_output["history"], 
                "timestamp": time.time(),  
                "method": args.method_name  
            }  
            if lock:  
                write_to_jsonl(lock, history_output_path, history_data)  
            else:  
                with open(history_output_path, 'a', encoding='utf-8') as f:  
                    f.write(json.dumps(history_data, ensure_ascii=False) + '\n')

    except Exception as e:
        save_data["error"] = f"Inference Error: {traceback.format_exc()}"
    
    token_stats = mas.get_token_stats()
    save_data.update({"token_stats": token_stats})

    
    if token_stats:
        
        for model_name, stats in token_stats.items():
            prompt_tokens = stats.get("prompt_tokens", 0)
            completion_tokens = stats.get("completion_tokens", 0)
            
            
            with cost_lock:
                cost_manager.update_cost(prompt_tokens, completion_tokens, model_name)
                
                # 检查是否超支
                if cost_manager.get_total_cost() > cost_manager.max_budget:
                    print("\n" + "!"*60)
                    print("! CRITICAL: BUDGET EXCEEDED !")
                    print(f"  - Current Total Cost: ${cost_manager.get_total_cost():.6f}")
                    print(f"  - Max Budget Set:     ${cost_manager.max_budget:.6f}")
                    print("! Halting the script to prevent further charges. !")
                    print("!"*60 + "\n")
                    # 使用 os._exit(1) 在多线程环境中更可靠地立即终止整个进程
                    os._exit(1)

    # 写入结果文件
    if lock:  
        write_to_jsonl(lock, output_path, save_data)  
    else:  
        with open(output_path, 'a', encoding='utf-8') as f:  
            f.write(json.dumps(save_data, ensure_ascii=False) + '\n')

if __name__ == "__main__":
    
    parser = argparse.ArgumentParser()
    # args related to the method
    parser.add_argument("--method_name", type=str, default="vanilla", help="MAS name.")
    parser.add_argument("--method_config_name", type=str, default=None, help="The config file name. If None, the default config file will be used.")

    # args related to the model
    parser.add_argument("--model_name", type=str, default="gpt-4o-mini-2024-07-18", help="The agent backend to be used for inference.")
    parser.add_argument("--model_api_config", type=str, default="model_api_configs/model_api_config.json")
    parser.add_argument("--model_temperature", type=float, default=0.5, help="Temperature for sampling.")
    parser.add_argument("--model_max_tokens", type=int, default=2048, help="Maximum tokens for sampling.")
    parser.add_argument("--model_timeout", type=int, default=600, help="Timeout for sampling.")
    
    # args related to dataset
    parser.add_argument("--test_dataset_name", type=str, default="example_math", help="The dataset to be used for testing.")
    parser.add_argument("--output_path", type=str, default=None, help="Path to the output file.")
    parser.add_argument("--require_val", action="store_true")
    
    # args for our new cost manager
    parser.add_argument("--max_budget", type=float, default=10.0, help="Maximum budget in USD to spend before halting the script.")

    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--sequential", action="store_true")
    args = parser.parse_args()
    
    general_config = vars(args)
    
    # Load model config
    model_api_config = load_model_api_config(args.model_api_config, args.model_name)
    general_config.update({"model_api_config": model_api_config})
    print("-"*50, f"\n>> Model API config: {model_api_config[args.model_name]}")
    
    # 初始化 CostManager 和线程锁
    cost_manager = CostManager(max_budget=args.max_budget)
    cost_lock = threading.Lock()
    print(f"CostManager initialized with a max budget of ${cost_manager.max_budget:.2f}.")

   
    try:
        if args.debug:
            # MAS inference
            sample = {"query": "If $|x+5|-|3x-6|=0$, find the largest possible value of $x$. Express your answer as an improper fraction."}
            MAS_METHOD = get_method_class(args.method_name, args.test_dataset_name)
            mas = MAS_METHOD(general_config, method_config_name=args.method_config_name)

            response = mas.inference(sample)
            
            print(json.dumps(response, indent=4))
            token_stats = mas.get_token_stats()
            print(f"\n>> Token stats: {json.dumps(token_stats, indent=4)}")

            # 在 debug 模式下也更新一次成本
            if token_stats:
                for model_name, stats in token_stats.items():
                    cost_manager.update_cost(stats.get("prompt_tokens",0), stats.get("completion_tokens",0), model_name)

        else:
            print(f">> Method: {args.method_name} | Dataset: {args.test_dataset_name}")

            # load dataset
            with open(f"./datasets/data/{args.test_dataset_name}.json", "r") as f:
                test_dataset = json.load(f)
            
            if args.require_val:
                val_dataset_path = f"./datasets/data/{args.test_dataset_name}_val.json"
                if not os.path.exists(val_dataset_path):
                    raise FileNotFoundError(f"Validation dataset not found at {val_dataset_path}. Please provide a valid path.")
                with open(val_dataset_path, "r") as f:
                    val_dataset = json.load(f)
            
            # get output path
            output_path = args.output_path if args.output_path is not None else f"./results/{args.test_dataset_name}/{args.model_name}/{args.method_name}_infer.jsonl"
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            # reserve unprocessed samples
            test_dataset = reserve_unprocessed_queries(output_path, test_dataset)
            print(f">> After filtering: {len(test_dataset)} samples")
            
            # optimize mas if required
            if args.require_val:
                MAS_METHOD = get_method_class(args.method_name, args.test_dataset_name)
                mas = MAS_METHOD(general_config, method_config_name=args.method_config_name)
                mas.optimizing(val_dataset)
            
            lock = threading.Lock()
            if args.sequential:
                for i,sample in enumerate(test_dataset):
                    sample["query_index"] = i
                    process_sample(args, general_config, sample, output_path, None, cost_manager, cost_lock)
            else:
                max_workers = model_api_config[args.model_name]["max_workers"]
                
                for i, sample in enumerate(test_dataset):
                    sample["query_index"] = i

                with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                    tasks = {executor.submit(process_sample, args, general_config, sample, output_path, lock, cost_manager, cost_lock) for sample in test_dataset}
                    
                    for future in tqdm(concurrent.futures.as_completed(tasks), total=len(test_dataset), desc="Processing queries"):
                        pass

    finally:
        # 1. 获取最终的成本数据
        final_costs = cost_manager.get_costs()

        # 2. 将最终报告格式化成一个字符串，方便复用
        summary_report = (
            f"\n{'='*60}\n"
            f"Script finished or was halted. Final Cost Report:\n"
            f"  - Total Prompt Tokens:   {final_costs.total_prompt_tokens}\n"
            f"  - Total Completion Tokens: {final_costs.total_completion_tokens}\n"
            f"  - Total Estimated Cost:    ${final_costs.total_cost:.6f}\n"
            f"  - Budget Set:            ${cost_manager.max_budget:.2f}\n"
            f"{'='*60}\n"
        )

        # 3. 在终端打印这份报告
        print(summary_report)

        # 4. 将同一份报告追加写入到日志文件中
        try:
            
            log_file_path = os.path.join("maas", "scoring_run.log")
            
            
            with open(log_file_path, 'a', encoding='utf-8') as f:
                
                f.write(summary_report)
            
            print(f"Final summary has been appended to {log_file_path}")

        except Exception as e:
            
            print(f"\n[Warning] Could not write final summary to log file: {e}")
        
