"""
调试CoOp训练问题
"""
import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.coop import CoOpCLIP


def debug_forward_pass():
    """调试前向传播"""
    print("=" * 60)
    print("调试CoOp模型前向传播")
    print("=" * 60)

    # 简化类别名称
    class_names = [
        "safe", "text right", "phone right",
        "text left", "phone left", "radio",
        "drink", "reach", "groom", "talk"
    ]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")

    # 创建模型
    model = CoOpCLIP(
        model_name="ViT-B/32",
        class_names=class_names,
        n_ctx=4,
        ctx_init="",
        class_specific_context=False,
        device=device
    )

    # 测试输入
    batch_size = 2
    dummy_images = torch.randn(batch_size, 3, 224, 224).to(device)

    print(f"\n1. 模型参数统计:")
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   总参数: {total_params:,}")
    print(f"   可训练参数: {trainable_params:,}")
    print(f"   上下文参数: {model.ctx.numel():,}")

    print(f"\n2. 上下文向量检查:")
    print(f"   形状: {model.ctx.shape}")
    print(f"   范数: {model.ctx.norm().item():.4f}")
    print(f"   均值: {model.ctx.mean().item():.4f}")
    print(f"   标准差: {model.ctx.std().item():.4f}")

    print(f"\n3. 前向传播测试:")
    with torch.no_grad():
        logits = model(dummy_images)
        probs = logits.softmax(dim=-1)

        print(f"   Logits形状: {logits.shape}")
        print(f"   Logits均值: {logits.mean().item():.4f}")
        print(f"   Logits标准差: {logits.std().item():.4f}")
        print(f"   Logits范围: [{logits.min().item():.4f}, {logits.max().item():.4f}]")

        print(f"\n4. 概率分布检查:")
        print(f"   概率均值: {probs.mean().item():.4f}")
        print(f"   概率范围: [{probs.min().item():.4f}, {probs.max().item():.4f}]")

        # 检查每个类别的平均概率
        expected_prob = 1.0 / len(class_names)  # 随机猜测概率
        print(f"\n5. 类别概率分布 (期望值: {expected_prob:.4f}):")
        for i, cls in enumerate(class_names):
            avg_prob = probs[:, i].mean().item()
            diff = avg_prob - expected_prob
            print(f"   {cls:12s}: {avg_prob:.4f} (差值: {diff:+.4f})")

    print(f"\n6. 梯度检查:")
    # 创建伪标签
    dummy_labels = torch.randint(0, len(class_names), (batch_size,)).to(device)

    # 计算损失和梯度
    criterion = torch.nn.CrossEntropyLoss()
    loss = criterion(logits, dummy_labels)
    loss.backward()

    if model.ctx.grad is not None:
        print(f"   上下文梯度范数: {model.ctx.grad.norm().item():.6f}")
        print(f"   上下文梯度均值: {model.ctx.grad.mean().item():.6f}")
    else:
        print(f"    上下文梯度为None!")

    print("\n" + "=" * 60)
    if probs.mean().item() < 0.08 or probs.mean().item() > 0.12:
        print("️ 警告: 概率分布不正常!")
    else:
        print(" 前向传播检查正常")
    print("=" * 60)


if __name__ == "__main__":
    debug_forward_pass()