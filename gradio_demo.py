import sys
import yaml
import torch
import clip
import gradio as gr
from pathlib import Path
from PIL import Image

# 添加项目根目录到 Python 路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# 导入自定义模块
from models.coop import CoOpCLIP
from models.clip_zero_shot import CLIPZeroShot


class DriverDistractionDemo:
    def __init__(self, config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.class_names = self.config['data']['class_names']
        self.checkpoint_dir = Path(self.config['output']['checkpoint_dir'])

        # 加载 CLIP 预处理（仅用于图像预处理）
        self.clip_model, self.preprocess = clip.load(
            self.config['clip']['model_name'],
            device=self.device
        )

        # 模型缓存
        self.models = {}

    def load_model(self, model_type):
        """根据类型加载模型：CLIP Zero-shot 或 CoOp"""
        if model_type in self.models:
            return self.models[model_type]

        print(f"正在加载模型：{model_type} ...")

        if model_type == "CLIP Zero-shot":
            model = CLIPZeroShot(
                model_name=self.config['clip']['model_name'],
                class_names=self.class_names,
                device=self.device
            )

        elif model_type == "CoOp":
            model = CoOpCLIP(
                model_name=self.config['clip']['model_name'],
                class_names=self.class_names,
                n_ctx=self.config['coop']['n_ctx'],
                class_specific_context=self.config['coop']['class_specific_context'],
                device=self.device
            )
            checkpoint_path = self.checkpoint_dir / 'coop_best.pth'
            if checkpoint_path.exists():
                # 加载 checkpoint
                checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)

                # 提取 state_dict
                if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                    state_dict = checkpoint['model_state_dict']
                    print("从训练 checkpoint 中提取 model_state_dict")
                elif isinstance(checkpoint, dict) and all(isinstance(v, torch.Tensor) for v in checkpoint.values()):
                    state_dict = checkpoint
                    print("直接使用 checkpoint 作为 state_dict")
                else:
                    # 尝试常见键名
                    found = False
                    for key in ['state_dict', 'model', 'net']:
                        if key in checkpoint:
                            state_dict = checkpoint[key]
                            print(f"从 checkpoint 中提取 {key}")
                            found = True
                            break
                    if not found:
                        raise ValueError("无法从 checkpoint 中提取模型权重")

                model.load_state_dict(state_dict)
                print(f"已加载 CoOp 权重：{checkpoint_path}")
            else:
                print("警告：未找到 CoOp 权重文件，使用未训练的模型。")

        else:
            raise ValueError(f"未知模型类型：{model_type}")

        model.eval()
        self.models[model_type] = model
        return model

    def predict(self, image, model_type):
        """推理函数：返回按概率排序的类别结果"""
        if image is None:
            return None

        model = self.load_model(model_type)
        image_tensor = self.preprocess(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = model(image_tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0)

        results = {self.class_names[i]: float(probs[i]) for i in range(len(self.class_names))}
        # 按概率降序排序
        sorted_results = dict(sorted(results.items(), key=lambda x: x[1], reverse=True))
        return sorted_results


def launch_demo():
    config_path = project_root / "configs" / "default.yaml"
    demo_engine = DriverDistractionDemo(config_path)

    with gr.Blocks(title="分心驾驶检测系统 (CLIP + CoOp)") as demo:
        gr.Markdown("# 分心驾驶行为检测演示系统")
        gr.Markdown("基于 CLIP 及其提示学习变体 CoOp 实现。")

        with gr.Row():
            with gr.Column():
                input_image = gr.Image(type="pil", label="上传驾驶员照片", height=300)
                model_selector = gr.Radio(
                    choices=["CLIP Zero-shot", "CoOp"],
                    value="CoOp",
                    label="选择模型类型"
                )
                submit_btn = gr.Button("开始检测", variant="primary")

            with gr.Column():
                output_label = gr.Label(num_top_classes=5, label="检测结果（前5个类别）")


        submit_btn.click(
            fn=demo_engine.predict,
            inputs=[input_image, model_selector],
            outputs=output_label
        )

    demo.launch(share=False, server_name="localhost", server_port=7860)


if __name__ == "__main__":
    launch_demo()