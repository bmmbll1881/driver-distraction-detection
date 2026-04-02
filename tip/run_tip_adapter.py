import sys
import torch
import yaml
from pathlib import Path
from torch.utils.data import DataLoader

# 添加项目根目录到路径
sys.path.append(str(Path(__file__).parent.parent))

from scripts.dataset import DriverDataset
from scripts.transforms import get_transforms
from tip.tip_adapter import TipAdapter, build_cache_model
from engine.evaluator import evaluate
from utils.logger import setup_logger
import clip

def main():
    # 1. 加载配置
    with open("configs/default.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    device = config['clip']['device']
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    
    logger = setup_logger("Tip-Adapter", "outputs/logs/tip_adapter.log")
    logger.info(f"Using device: {device}")

    # 2. 加载模型和数据
    model, preprocess = clip.load(config['clip']['model_name'], device=device)
    
    # 获取数据增强
    train_transform = get_transforms(config, is_train=False) # Tip-Adapter 构建 cache 不需要增强
    val_transform = get_transforms(config, is_train=False)
    
    # 加载训练集用于构建 Cache (通常使用 Few-shot)
    train_dataset = DriverDataset(
        root_dir=config['data']['root_dir'],
        split='train',
        transform=train_transform,
        samples_per_class=16 # Tip-Adapter 强项在于 Few-shot，建议每类 16 张
    )
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False)
    
    val_dataset = DriverDataset(
        root_dir=config['data']['root_dir'],
        split='val',
        transform=val_transform,
        samples_per_class=config['data']['samples_per_class']['val']
    )
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    # 3. 构建 Cache Model
    cache_keys, cache_values = build_cache_model(model, train_loader, device)
    
    # 4. 初始化 Tip-Adapter
    # alpha: 残差权重, beta: RBF 核锐度
    tip_model = TipAdapter(
        clip_model=model,
        cache_keys=cache_keys,
        cache_values=cache_values,
        alpha=1.0, 
        beta=5.5
    ).to(device)

    # 5. 准备文本特征
    class_names = [
        "safe driving", "texting - right", "talking on the phone - right",
        "texting - left", "talking on the phone - left", "operating the radio",
        "drinking", "reaching behind", "hair and makeup", "talking to passenger"
    ]
    template = "a photo of a driver {}"
    prompts = [template.format(c) for c in class_names]
    text_tokens = clip.tokenize(prompts).to(device)
    
    with torch.no_grad():
        text_features = model.encode_text(text_tokens)
        text_features /= text_features.norm(dim=-1, keepdim=True)

    # 6. 评估
    logger.info("Evaluating Tip-Adapter...")
    
    # 定义一个包装函数适配 evaluator
    def tip_predict(images):
        with torch.no_grad():
            image_features = model.encode_image(images)
            logits = tip_model(image_features, text_features)
            return logits

    metrics = evaluate(tip_predict, val_loader, device, logger)
    
    logger.info(f"Tip-Adapter Accuracy: {metrics['accuracy']:.2f}%")
    logger.info(f"F1 Score: {metrics['f1']:.4f}")

if __name__ == "__main__":
    main()
