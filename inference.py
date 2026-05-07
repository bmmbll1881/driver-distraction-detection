"""
推理模块 - 驾驶员分心行为检测
支持 CoCoOp 和 TIP-Adapter 模型融合，使用缓存加速 Tip-Adapter 启动
"""
import os
import sys
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
import clip
import yaml
from pathlib import Path
from typing import Dict, Tuple, List, Optional
import threading

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class DriverDistractionInference:
    """
    驾驶员分心检测统一推理接口
    支持 CoCoOp + TIP-Adapter 模型融合，Tip-Adapter 支持缓存持久化
    """
    
    def __init__(
        self,
        config_path: str = "configs/default.yaml",
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        use_cache: bool = True,
        cache_dir: str = "outputs/cache"
    ):
        """
        初始化推理引擎
        
        Args:
            config_path: 配置文件路径
            device: 运行设备 (cuda/cpu)
            use_cache: 是否使用持久化缓存 (Tip-Adapter)
            cache_dir: 缓存文件存放目录
        """
        self.device = device
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()      # 线程锁，保证多线程并发安全
        
        # 加载配置文件
        self.config = self._load_config(config_path)
        self.class_names = self.config['data']['class_names']
        self.clip_model_name = self.config['clip']['model_name']
        
        # 加载 CLIP 模型
        logger.info(f"正在加载 CLIP 模型: {self.clip_model_name}")
        self.clip_model, self.preprocess = clip.load(self.clip_model_name, device=device)
        self.clip_model.eval()
        
        # 加载 CoCoOp 模型
        self.cocoop_model = self._load_cocoop_model()
        
        # 加载或构建 Tip-Adapter 缓存
        self.tip_adapter = None
        if use_cache:
            self.tip_adapter = self._load_or_build_tip_adapter()
        
        # 准备文本特征（用于零样本和 Tip-Adapter）
        self._prepare_text_features()
        
        # 融合权重（从配置读取，默认 CoCoOp 0.8, Tip-Adapter 0.2）
        weights = self.config.get('ensemble', {}).get('weights', (0.8, 0.2))
        self.ensemble_weights = (weights[0], weights[1])
        
        # 模型预热
        self._warmup()
        
        logger.info(f"推理引擎初始化完成，设备: {device}")
        logger.info(f"CoCoOp 模型: {'已加载' if self.cocoop_model else '未加载'}")
        logger.info(f"Tip-Adapter: {'已加载' if self.tip_adapter else '未加载'}")
    
    def _load_config(self, config_path: str) -> dict:
        """加载配置文件"""
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        return config
    
    def _load_cocoop_model(self):
        """加载 CoCoOp 模型"""
        ckpt_path = Path(self.config['output']['checkpoint_dir']) / "cocoop_best.pth"
        if not ckpt_path.exists():
            logger.warning(f"CoCoOp 检查点不存在: {ckpt_path}")
            return None
        
        try:
            from models.cocoop import CoCoOpCLIP
            model = CoCoOpCLIP(
                model_name=self.clip_model_name,
                class_names=self.class_names,
                n_ctx=self.config['cocoop']['n_ctx'],
                ctx_init=self.config['cocoop']['ctx_init'],
                meta_net_hidden_dim=self.config['cocoop']['meta_net_hidden_dim'],
                device=self.device
            )
            checkpoint = torch.load(ckpt_path, map_location=self.device)
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            else:
                model.load_state_dict(checkpoint, strict=False)
            model.eval()
            logger.info("CoCoOp 模型加载成功")
            return model
        except Exception as e:
            logger.error(f"CoCoOp 模型加载失败: {e}")
            return None
    
    def _load_or_build_tip_adapter(self):
        """加载或构建 Tip-Adapter 缓存（持久化）"""
        cache_file = self.cache_dir / "tip_adapter_cache.pt"
        
        # 如果缓存文件存在，直接加载
        if cache_file.exists():
            logger.info(f"从缓存加载 Tip-Adapter: {cache_file}")
            try:
                cache = torch.load(cache_file, map_location=self.device)
                cache_keys = cache['cache_keys']
                cache_values = cache['cache_values']
                beta = cache.get('beta', 3.5)
                return self._create_tip_adapter(cache_keys, cache_values, beta)
            except Exception as e:
                logger.warning(f"加载缓存失败，将重新构建: {e}")
        
        # 构建缓存
        logger.info("构建 Tip-Adapter 缓存 (可能需要几分钟)...")
        from data import build_dataloader
        from models.tip_adapter import build_cache_model, TipAdapter
        
        # 构建训练集数据加载器
        train_loader = build_dataloader(
            root_dir=str(Path(self.config['data']['root_dir']) / self.config['data']['train_dir']),
            class_names=self.class_names,
            batch_size=32,
            is_train=False,
            samples_per_class=-1,
            num_workers=4,
            pin_memory=True,
            seed=42
        )
        
        # 构建缓存
        cache_keys, cache_values = build_cache_model(
            self, train_loader, self.device,
            num_classes=len(self.class_names),
            max_samples_per_class=300
        )
        
        # 保存缓存
        torch.save({
            'cache_keys': cache_keys,
            'cache_values': cache_values,
            'beta': 3.5
        }, cache_file)
        logger.info(f"Tip-Adapter 缓存已保存到: {cache_file}")
        
        return self._create_tip_adapter(cache_keys, cache_values, beta=3.5)
    
    def _create_tip_adapter(self, cache_keys, cache_values, beta=3.5):
        """创建 Tip-Adapter 实例"""
        from models.tip_adapter import TipAdapter
        adapter = TipAdapter(
            self.clip_model,
            cache_keys,
            cache_values,
            beta=beta
        )
        adapter.to(self.device)
        adapter.eval()
        return adapter
    
    def _prepare_text_features(self):
        """准备类别文本特征（归一化）"""
        template = "a photo of a driver {}"
        prompts = [template.format(name) for name in self.class_names]
        text_tokens = clip.tokenize(prompts).to(self.device)
        with torch.no_grad():
            self.text_features = self.clip_model.encode_text(text_tokens)
            self.text_features = self.text_features / self.text_features.norm(dim=-1, keepdim=True)
        logger.info("文本特征已准备")
    
    def _warmup(self):
        """模型预热：用假数据进行一次推理，加速首次请求"""
        logger.info("模型预热中...")
        dummy = torch.randn(1, 3, 224, 224).to(self.device)
        try:
            _ = self.predict(dummy)
            logger.info("模型预热完成")
        except Exception as e:
            logger.warning(f"模型预热失败: {e}")
    
    @torch.no_grad()
    def predict(self, image_tensor: torch.Tensor) -> Dict:
        """
        预测驾驶员分心行为
        
        Args:
            image_tensor: 预处理后的图像张量 [B, 3, H, W]
        
        Returns:
            Dict:
                - predictions: 预测类别索引
                - probabilities: 类别概率
                - logits: 融合后的原始 logits
                - class_names: 预测类别名称
                - confidence: 置信度
                - all_class_probabilities: 所有类别的概率
        """
        with self.lock:   # 线程安全
            image_tensor = image_tensor.to(self.device)
            batch_size = image_tensor.shape[0]
            
            logits_ensemble = None
            
            # CoCoOp 预测
            if self.cocoop_model is not None:
                try:
                    logits_cocoop = self.cocoop_model(image_tensor)
                    logits_ensemble = self.ensemble_weights[0] * logits_cocoop
                except Exception as e:
                    logger.error(f"CoCoOp 推理失败: {e}")
            
            # Tip-Adapter 预测（需要有缓存）
            if self.tip_adapter is not None:
                try:
                    logits_tip = self.tip_adapter(image_tensor, self.text_features)
                    if logits_ensemble is None:
                        logits_ensemble = self.ensemble_weights[1] * logits_tip
                    else:
                        logits_ensemble += self.ensemble_weights[1] * logits_tip
                except Exception as e:
                    logger.error(f"Tip-Adapter 推理失败: {e}")
            
            # 回退到零样本 CLIP
            if logits_ensemble is None:
                logger.warning("所有模型均不可用，使用零样本 CLIP 预测")
                image_features = self.clip_model.encode_image(image_tensor)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                logits_ensemble = 100.0 * image_features @ self.text_features.t()
            
            # 计算概率和结果
            probabilities = F.softmax(logits_ensemble, dim=-1)
            predictions = logits_ensemble.argmax(dim=-1)
            confidence = probabilities.max(dim=-1)[0]
            
            results = {
                'predictions': predictions.cpu().numpy(),
                'probabilities': probabilities.cpu().numpy(),
                'logits': logits_ensemble.cpu().numpy(),
                'class_names': [self.class_names[p] for p in predictions.cpu().numpy()],
                'confidence': confidence.cpu().numpy(),
                'all_class_probabilities': {
                    name: prob.cpu().numpy() 
                    for name, prob in zip(self.class_names, probabilities.t())
                }
            }
            return results

    def predict_from_image_path(self, image_path: str) -> Dict:
        """从图像路径进行预测"""
        from PIL import Image
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.preprocess(image).unsqueeze(0)
        return self.predict(image_tensor)

    def predict_batch(self, image_paths: List[str]) -> Dict:
        """批量预测"""
        from PIL import Image
        images = []
        for path in image_paths:
            image = Image.open(path).convert('RGB')
            image_tensor = self.preprocess(image)
            images.append(image_tensor)
        image_batch = torch.stack(images)
        return self.predict(image_batch)


def create_inference_engine(
    config_path: str = "configs/default.yaml",
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
) -> DriverDistractionInference:
    """工厂函数：创建推理引擎实例"""
    return DriverDistractionInference(config_path=config_path, device=device)


if __name__ == "__main__":
    # 简单测试
    engine = create_inference_engine()
    dummy = torch.randn(1, 3, 224, 224)
    result = engine.predict(dummy)
    print(f"预测类别: {result['class_names'][0]}")
    print(f"置信度: {result['confidence'][0]:.4f}")