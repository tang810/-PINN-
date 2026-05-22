from sentence_transformers.cross_encoder import CrossEncoder
import torch
import threading


class GlobalRerankerManager:
    """
    全局 CrossEncoder 管理器
    - 保证模型只加载一次
    - 线程安全
    - 全局共享
    """

    _instance = None
    _lock = threading.Lock()
    _model_path = None

    @classmethod
    def get_model(cls, model_path: str):
        """
        获取全局 CrossEncoder 实例
        如果尚未加载，则加载一次
        """

        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    print(f"[GlobalRerankerManager] 正在加载模型: {model_path}")

                    device = "cuda" if torch.cuda.is_available() else "cpu"

                    cls._instance = CrossEncoder(
                        model_path,
                        device=device,
                    )

                    cls._instance.model.eval()

                    cls._model_path = model_path

                    print("[GlobalRerankerManager] 模型加载完成")

        else:
            # 如果模型已加载，但传入不同路径，提醒
            if cls._model_path != model_path:
                print(
                    f"[GlobalRerankerManager] 已加载模型为 {cls._model_path}，"
                    f"忽略新的 model_path={model_path}"
                )

        return cls._instance

    @classmethod
    def release(cls):
        """
        手动释放模型（一般不需要）
        """
        if cls._instance is not None:
            print("[GlobalRerankerManager] 释放模型")
            del cls._instance
            cls._instance = None
            cls._model_path = None
            torch.cuda.empty_cache()