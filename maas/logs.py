# maas/logs.py
import logging
import sys
import os  # 确保导入 os 模块

def get_logger(name="maas"):
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        
        # --- 修改从这里开始 ---

        # 1. 获取当前文件(logs.py)所在的目录
        #    这确保了无论从哪里运行主脚本，日志文件总是在 maas/ 目录下创建
        current_dir = os.path.dirname(os.path.abspath(__file__))
        
        # 2. 将日志文件名与该目录路径安全地拼接起来
        log_file_path = os.path.join(current_dir, "scoring_run.log")

        # 3. 使用这个新的、完整的路径来创建 FileHandler
        handler = logging.FileHandler(log_file_path, encoding="utf-8")
        
        # --- 修改到这里结束 ---

        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger

logger = get_logger()