"""
驾驶员分心检测系统 - 后端 API
提供图像上传和推理的 REST 接口
"""
import os
import sys
import torch
import numpy as np
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename
from PIL import Image
import io
import base64
import json
from datetime import datetime
import logging

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent))

from inference import create_inference_engine

# 初始化 Flask 应用
app = Flask(__name__)
CORS(app)

# 配置
UPLOAD_FOLDER = Path(__file__).parent / 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB

UPLOAD_FOLDER.mkdir(exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

# 初始化推理引擎
CONFIG_PATH = Path(__file__).parent / 'configs' / 'default.yaml'
print("正在初始化推理引擎...")
try:
    inference_engine = create_inference_engine(config_path=str(CONFIG_PATH))
    print("✓ 推理引擎初始化成功")
except Exception as e:
    logger.error(f"推理引擎初始化失败: {e}")
    inference_engine = None


def allowed_file(filename: str) -> bool:
    """检查文件扩展名是否允许"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def process_image(image_file) -> torch.Tensor:
    """处理上传的图像文件，返回预处理后的张量"""
    image = Image.open(image_file).convert('RGB')
    image_tensor = inference_engine.preprocess(image).unsqueeze(0)
    return image_tensor


def format_results(results: dict) -> dict:
    """格式化推理结果为 JSON 响应"""
    formatted = {
        'success': True,
        'timestamp': datetime.now().isoformat(),
        'prediction': {
            'class': results['class_names'][0],
            'confidence': float(results['confidence'][0]),
            'class_index': int(results['predictions'][0])
        },
        'probabilities': {
            name: float(prob[0])
            for name, prob in results['all_class_probabilities'].items()
        },
        'raw_logits': results['logits'][0].tolist()
    }
    return formatted


# 前端路由
@app.route('/')
def index():
    return send_from_directory('.', 'index.html')


@app.route('/health', methods=['GET'])
def health_check():
    """健康检查接口"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'inference_engine': 'initialized' if inference_engine else 'not_initialized'
    }), 200


@app.route('/api/predict', methods=['POST'])
def predict():
    """单张图像预测接口"""
    try:
        if inference_engine is None:
            return jsonify({'success': False, 'error': '推理引擎未初始化'}), 500

        image_tensor = None

        # 从文件上传获取图像
        if 'image' in request.files:
            file = request.files['image']
            if file.filename == '':
                return jsonify({'success': False, 'error': '未选择文件'}), 400
            if not allowed_file(file.filename):
                return jsonify(
                    {'success': False, 'error': f'不支持的文件类型，允许: {", ".join(ALLOWED_EXTENSIONS)}'}), 400
            image_tensor = process_image(file)
        elif request.is_json and 'image_base64' in request.json:
            try:
                image_data = base64.b64decode(request.json['image_base64'])
                image_file = io.BytesIO(image_data)
                image_tensor = process_image(image_file)
            except Exception as e:
                return jsonify({'success': False, 'error': f'Base64 解码失败: {str(e)}'}), 400
        else:
            return jsonify({'success': False, 'error': '未提供图像，请使用 "image" 文件字段或 "image_base64"'}), 400

        with torch.no_grad():
            results = inference_engine.predict(image_tensor)

        formatted_results = format_results(results)
        return jsonify(formatted_results), 200
    except Exception as e:
        logger.error(f"预测失败: {e}")
        return jsonify({'success': False, 'error': f'预测失败: {str(e)}'}), 500


@app.route('/api/predict_batch', methods=['POST'])
def predict_batch():
    """批量图像预测接口"""
    try:
        if inference_engine is None:
            return jsonify({'success': False, 'error': '推理引擎未初始化'}), 500

        if 'images' not in request.files:
            return jsonify({'success': False, 'error': '未提供图像'}), 400

        files = request.files.getlist('images')
        if not files:
            return jsonify({'success': False, 'error': '未提供图像'}), 400

        image_tensors = []
        valid_files = []
        for file in files:
            if not allowed_file(file.filename):
                continue
            image_tensor = process_image(file)
            image_tensors.append(image_tensor)
            valid_files.append(file)

        if not image_tensors:
            return jsonify({'success': False, 'error': '没有有效的图像文件'}), 400

        batch_tensor = torch.cat(image_tensors, dim=0)
        with torch.no_grad():
            results = inference_engine.predict(batch_tensor)

        batch_results = []
        for i, file in enumerate(valid_files):
            batch_results.append({
                'filename': file.filename,
                'prediction': {
                    'class': results['class_names'][i],
                    'confidence': float(results['confidence'][i]),
                    'class_index': int(results['predictions'][i])
                },
                'probabilities': {
                    name: float(prob[i])
                    for name, prob in results['all_class_probabilities'].items()
                }
            })

        return jsonify({
            'success': True,
            'timestamp': datetime.now().isoformat(),
            'batch_size': len(batch_results),
            'results': batch_results
        }), 200
    except Exception as e:
        logger.error(f"批量预测失败: {e}")
        return jsonify({'success': False, 'error': f'批量预测失败: {str(e)}'}), 500


@app.route('/api/classes', methods=['GET'])
def get_classes():
    """获取所有驾驶员行为类别"""
    if inference_engine is None:
        return jsonify({'success': False, 'error': '推理引擎未初始化'}), 500
    return jsonify({
        'success': True,
        'classes': inference_engine.class_names,
        'num_classes': len(inference_engine.class_names)
    }), 200


@app.route('/api/model_info', methods=['GET'])
def get_model_info():
    """获取模型信息"""
    model_info = {
        'cocoop': inference_engine.cocoop_model is not None if inference_engine else False,
        'tip_adapter': inference_engine.tip_adapter is not None if inference_engine else False,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'clip_model': inference_engine.clip_model_name if inference_engine else None,
        'ensemble_weights': inference_engine.ensemble_weights if inference_engine else None
    }
    return jsonify({'success': True, 'models': model_info}), 200


@app.errorhandler(413)
def request_entity_too_large(error):
    return jsonify({'success': False, 'error': f'文件过大，最大支持: {MAX_FILE_SIZE / (1024 * 1024):.0f}MB'}), 413


@app.errorhandler(404)
def not_found(error):
    return jsonify({'success': False, 'error': '接口不存在'}), 404


@app.errorhandler(500)
def internal_error(error):
    return jsonify({'success': False, 'error': '服务器内部错误'}), 500


if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("驾驶员分心行为检测系统 - 后端 API")
    print("=" * 60)
    print(f"设备: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    print(f"CoCoOp 模型: {'已加载' if inference_engine and inference_engine.cocoop_model else '未加载'}")
    print(f"Tip-Adapter: {'已加载' if inference_engine and inference_engine.tip_adapter else '未加载'}")
    print("=" * 60)
    print("\n启动 Flask 服务器...")
    print("API 端点:")
    print("  POST /api/predict       - 单张图像预测")
    print("  POST /api/predict_batch - 批量图像预测")
    print("  GET  /api/classes      - 获取类别列表")
    print("  GET  /api/model_info   - 获取模型信息")
    print("  GET  /health           - 健康检查")
    print("  GET  /                 - 前端界面")
    print("\n" + "=" * 60 + "\n")

    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)