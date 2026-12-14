"""
地震预测大模型 - 启动脚本
用法: python run.py
"""
import sys
import os
from pathlib import Path

# 确保 backend 在 Python 路径中
sys.path.insert(0, str(Path(__file__).parent))

from backend.core.config import API_HOST, API_PORT, LOG_LEVEL
from backend.api.main import app

if __name__ == "__main__":
    import uvicorn
    from backend.api.main import _model_version
    print("地震危险性模型启动")
    print(f"   版本: {_model_version()} (概率性危险性评估, 非确定性预报)")
    print(f"   API: http://{API_HOST}:{API_PORT}")
    print(f"   健康检查: http://localhost:{API_PORT}/api/health")
    uvicorn.run(app, host=API_HOST, port=API_PORT, log_level=LOG_LEVEL.lower())
