"""
测试修复后的CoOp模型
"""
import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.coop import CoOpCLIP


def test_basic_forward():
    """测试基础前向传播"""
    print("=" * 60)
    print("测试基础前向传播")
    print("=" * 60)

    class_names = ["safe", "text right"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 创建模型
    model = CoOpCLIP(
        model_name="ViT-B/32",
        class_names=class_names,
        n_ctx=4,
        ctx_init="",
        class_specific_context=False,
        device=device
    )

    print(f"\n1. 模型信息:")
    print(f"   设备: {device}")
    print(f"   上下文形状: {model.ctx.shape}")
    print(f"   上下文requires_grad: {model.ctx.requires_grad}")

    # 测试前向传播
    print(f"\n2. 前向传播测试:")
    dummy_images = torch.randn(2, 3, 224, 224).to(device)

    with torch.no_grad():
        model.eval()
        logits = model(dummy_images)
        probs = logits.softmax(dim=-1)

        print(f"   Logits形状: {logits.shape}")
        print(f"   Logits均值: {logits.mean().item():.4f}")
        print(f"   Logits范围: [{logits.min().item():.4f}, {logits.max().item():.4f}]")
        print(f"   概率均值: {probs.mean().item():.4f}")

        # 检查每个样本的概率和
        print(f"   样本1概率和: {probs[0].sum().item():.4f}")
        print(f"   样本2概率和: {probs[1].sum().item():.4f}")

    # 测试梯度
    print(f"\n3. 梯度测试:")
    model.train()

    # 创建伪标签
    dummy_labels = torch.tensor([0, 1], device=device)

    # 计算损失
    criterion = torch.nn.CrossEntropyLoss()
    logits = model(dummy_images)
    loss = criterion(logits, dummy_labels)

    print(f"   损失值: {loss.item():.4f}")

    # 计算梯度
    loss.backward()

    if model.ctx.grad is not None:
        grad_norm = model.ctx.grad.norm().item()
        print(f"   上下文梯度范数: {grad_norm:.6f}")
        print(f"    梯度计算成功!")

        if grad_norm < 1e-6:
            print(f"   警告：梯度非常小 ({grad_norm:.6f})")
    else:
        print(f"    上下文梯度为None!")

    return True


def test_prompt_construction():
    """测试提示构造"""
    print("\n" + "=" * 60)
    print("测试提示构造")
    print("=" * 60)

    class_names = ["safe", "text right", "phone left"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = CoOpCLIP(
        model_name="ViT-B/32",
        class_names=class_names,
        n_ctx=4,
        ctx_init="",
        class_specific_context=False,
        device=device
    )

    with torch.no_grad():
        prompts = model.construct_prompts()
        print(f"提示形状: {prompts.shape}")
        print(f"提示均值: {prompts.mean().item():.4f}")
        print(f"提示标准差: {prompts.std().item():.4f}")

        # 编码文本
        text_features = model.encode_text(prompts)
        print(f"\n文本特征形状: {text_features.shape}")
        print(f"文本特征范数: {text_features.norm(dim=-1)}")
        print(f"文本特征均值: {text_features.mean().item():.4f}")

    return True


if __name__ == "__main__":
    try:
        test_basic_forward()
        test_prompt_construction()
        print("\n" + "=" * 60)
        print(" 所有测试通过!")
        print("=" * 60)
    except Exception as e:
        print(f"\n 测试失败: {e}")
        import traceback

        traceback.print_exc()