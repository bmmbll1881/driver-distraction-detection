"""
Enhanced Data Processing for State Farm Dataset
Output to: datasets/state_farm/
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
import shutil
from tqdm import tqdm
from PIL import Image, ImageFile
import hashlib
import random
import json
from datetime import datetime
from collections import defaultdict

# Allow loading of truncated images
ImageFile.LOAD_TRUNCATED_IMAGES = True


def calculate_phash(image_path, hash_size=8):
    """
    计算图像的感知哈希 (Perceptual Hash)
    用于识别视觉上相似的重复帧
    """
    try:
        with Image.open(image_path) as img:
            # 缩放并转为灰度图
            img = img.convert('L').resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
            pixels = np.array(img)
            # 计算差异哈希 (Difference Hash)
            diff = pixels[:, 1:] > pixels[:, :-1]
            return hashlib.md5(diff.tobytes()).hexdigest()
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return None


def calculate_md5_hash(image_path):
    """计算文件的MD5哈希值"""
    try:
        with open(image_path, 'rb') as f:
            return hashlib.md5(f.read()).hexdigest()
    except Exception as e:
        print(f"Error calculating MD5 for {image_path}: {e}")
        return None


def find_image_path(raw_data_dir, class_id, img_name):
    """查找图像文件的位置，支持多种路径结构"""
    # 首先检查原始训练目录
    possible_paths = [
        raw_data_dir / 'train' / class_id / img_name,
        raw_data_dir / class_id / img_name,
        raw_data_dir / img_name,
        raw_data_dir.parent / 'train' / class_id / img_name,
        raw_data_dir.parent.parent / 'train' / class_id / img_name,
    ]

    for path in possible_paths:
        if path.exists():
            return path
    return None


def validate_image(image_path):
    """验证图像是否有效"""
    try:
        with Image.open(image_path) as img:
            img.verify()
            img = Image.open(image_path)  # Reopen for checking
            width, height = img.size

            # 检查图像是否太小
            if width < 64 or height < 64:
                return False, "Image too small"

            # 检查是否为有效图像模式
            if img.mode not in ['L', 'RGB', 'RGBA']:
                return False, f"Invalid image mode: {img.mode}"

            return True, "Valid"
    except Exception as e:
        return False, str(e)


def process_dataset(
        raw_data_dir,
        output_dir,
        csv_path,
        val_size=0.2,
        deduplicate=True,
        check_quality=True,
        seed=42
):
    """
    增强版处理流程：
    1. 读取 driver_imgs_list.csv 获取驾驶员 ID
    2. 按驾驶员 ID 划分训练/验证集 (防止数据泄露)
    3. 图像质量检查（可选）
    4. 去重（可选，使用感知哈希和MD5哈希）
    5. 重新组织目录结构
    """
    random.seed(seed)
    np.random.seed(seed)

    raw_data_dir = Path(raw_data_dir)
    output_dir = Path(output_dir)

    if not os.path.exists(csv_path):
        print(f"错误: {csv_path} 未找到。请确保你有原始的Kaggle CSV文件。")
        return None

    # 1. 读取数据列表
    print("读取数据列表...")
    df = pd.read_csv(csv_path)

    # 打印基本统计信息
    print(f"总条目数: {len(df)}")
    print(f"驾驶员数量: {df['subject'].nunique()}")
    print(f"类别数量: {df['classname'].nunique()}")

    # 按驾驶员统计
    driver_counts = df['subject'].value_counts()
    print(f"\n每个驾驶员的图像数量 (前10名):")
    for driver, count in driver_counts.head(10).items():
        print(f"  驾驶员 {driver}: {count} 张图像")

    # 2. 按驾驶员划分
    drivers = df['subject'].unique()
    random.shuffle(drivers)
    split_idx = int(len(drivers) * (1 - val_size))
    train_drivers = drivers[:split_idx]
    val_drivers = drivers[split_idx:]

    print(f"\n驾驶员划分:")
    print(f"  总驾驶员数: {len(drivers)}")
    print(f"  训练集驾驶员: {len(train_drivers)}")
    print(f"  验证集驾驶员: {len(val_drivers)}")

    # 统计数据
    stats = {
        'total_images': 0,
        'processed_images': 0,
        'invalid_images': 0,
        'duplicate_images': 0,
        'train_images': 0,
        'val_images': 0,
        'class_distribution': defaultdict(lambda: {'train': 0, 'val': 0}),
        'driver_distribution': defaultdict(lambda: {'train': 0, 'val': 0}),
        'processing_time': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'source_paths': {
            'raw_data_dir': str(raw_data_dir),
            'csv_path': str(csv_path),
            'output_dir': str(output_dir)
        }
    }

    # 3. 执行处理
    for split_name, split_drivers in [('train', train_drivers), ('val', val_drivers)]:
        print(f"\n处理 {split_name} 数据集...")
        split_df = df[df['subject'].isin(split_drivers)]

        for class_id in sorted(df['classname'].unique()):
            class_df = split_df[split_df['classname'] == class_id]
            target_dir = output_dir / split_name / class_id
            target_dir.mkdir(parents=True, exist_ok=True)

            # 用于去重的哈希集合
            phash_set = set()
            md5_set = set()

            count_total = 0
            count_kept = 0
            count_invalid = 0
            count_duplicate = 0

            for _, row in tqdm(class_df.iterrows(), total=len(class_df), desc=f"  类别 {class_id}"):
                img_name = row['img']
                driver_id = row['subject']

                # 查找图像文件
                src_path = find_image_path(raw_data_dir, class_id, img_name)

                if src_path is None:
                    # 如果在train目录下找不到，尝试在imgs/train目录下查找
                    alt_path = raw_data_dir / 'imgs' / 'train' / class_id / img_name
                    if alt_path.exists():
                        src_path = alt_path
                    else:
                        continue

                count_total += 1
                stats['total_images'] += 1

                # 图像质量检查
                if check_quality:
                    is_valid, message = validate_image(src_path)
                    if not is_valid:
                        count_invalid += 1
                        stats['invalid_images'] += 1
                        continue

                # 去重
                if deduplicate:
                    # 计算两种哈希值
                    img_phash = calculate_phash(src_path)
                    img_md5 = calculate_md5_hash(src_path)

                    # 检查是否重复
                    is_duplicate = False
                    if img_phash and img_phash in phash_set:
                        is_duplicate = True
                    if img_md5 and img_md5 in md5_set:
                        is_duplicate = True

                    if is_duplicate:
                        count_duplicate += 1
                        stats['duplicate_images'] += 1
                        continue

                    # 添加到哈希集合
                    if img_phash:
                        phash_set.add(img_phash)
                    if img_md5:
                        md5_set.add(img_md5)

                # 复制文件
                try:
                    shutil.copy2(src_path, target_dir / img_name)
                    count_kept += 1
                    stats['processed_images'] += 1

                    # 更新统计
                    if split_name == 'train':
                        stats['train_images'] += 1
                        stats['class_distribution'][class_id]['train'] += 1
                        stats['driver_distribution'][driver_id]['train'] += 1
                    else:
                        stats['val_images'] += 1
                        stats['class_distribution'][class_id]['val'] += 1
                        stats['driver_distribution'][driver_id]['val'] += 1

                except Exception as e:
                    print(f"复制文件失败 {src_path}: {e}")

            # 打印类别统计
            if count_total > 0:
                dedup_percent = (count_duplicate / count_total * 100) if count_total > 0 else 0
                invalid_percent = (count_invalid / count_total * 100) if count_total > 0 else 0

                print(f"    类别 {class_id}:")
                print(f"      总计: {count_total} 张")
                print(f"      保留: {count_kept} 张")
                print(f"      无效: {count_invalid} 张 ({invalid_percent:.1f}%)")
                print(f"      重复: {count_duplicate} 张 ({dedup_percent:.1f}%)")

    return stats


def generate_report(stats, output_dir):
    """生成处理报告"""
    report_path = output_dir / "processing_report.json"

    # 计算百分比
    total = stats['total_images']
    processed = stats['processed_images']

    stats['summary'] = {
        'processed_percentage': (processed / total * 100) if total > 0 else 0,
        'invalid_percentage': (stats['invalid_images'] / total * 100) if total > 0 else 0,
        'duplicate_percentage': (stats['duplicate_images'] / total * 100) if total > 0 else 0,
        'train_val_ratio': stats['train_images'] / stats['val_images'] if stats['val_images'] > 0 else 0,
        'train_percentage': (stats['train_images'] / total * 100) if total > 0 else 0,
        'val_percentage': (stats['val_images'] / total * 100) if total > 0 else 0
    }

    # 保存报告
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(f"\n处理报告已保存到: {report_path}")

    # 打印摘要
    print("\n" + "=" * 60)
    print("处理摘要")
    print("=" * 60)
    print(f"总图像数: {stats['total_images']}")
    print(f"成功处理: {stats['processed_images']} ({stats['summary']['processed_percentage']:.1f}%)")
    print(f"无效图像: {stats['invalid_images']} ({stats['summary']['invalid_percentage']:.1f}%)")
    print(f"重复图像: {stats['duplicate_images']} ({stats['summary']['duplicate_percentage']:.1f}%)")
    print(f"训练集图像: {stats['train_images']} ({stats['summary']['train_percentage']:.1f}%)")
    print(f"验证集图像: {stats['val_images']} ({stats['summary']['val_percentage']:.1f}%)")
    print(f"训练/验证比例: {stats['summary']['train_val_ratio']:.2f}:1")

    # 类别分布
    print("\n类别分布:")
    for class_id in sorted(stats['class_distribution'].keys()):
        train_count = stats['class_distribution'][class_id]['train']
        val_count = stats['class_distribution'][class_id]['val']
        total_count = train_count + val_count
        train_percent = (train_count / total_count * 100) if total_count > 0 else 0
        val_percent = (val_count / total_count * 100) if total_count > 0 else 0
        print(
            f"  {class_id}: 训练 {train_count}({train_percent:.1f}%), 验证 {val_count}({val_percent:.1f}%), 总计 {total_count}")


def main():
    # 路径配置 - 基于你的实际路径
    project_root = Path(__file__).parent.parent

    # 原始数据目录
    raw_data_dir = project_root / "datasets" / "downloads" / "extracted" / "imgs"

    # 输出目录
    output_dir = project_root / "datasets" / "state_farm"

    # CSV文件路径
    csv_path = project_root / "datasets" / "downloads" / "extracted" / "driver_imgs_list.csv"

    print("=" * 60)
    print("State Farm 数据集处理")
    print("=" * 60)
    print(f"输入目录: {raw_data_dir}")
    print(f"输出目录: {output_dir}")
    print(f"CSV文件: {csv_path}")

    # 检查原始数据
    if not raw_data_dir.exists():
        print(f"警告: 原始数据目录不存在: {raw_data_dir}")
        print("尝试查找替代路径...")

        # 尝试其他可能的位置
        alternative_paths = [
            project_root / "datasets" / "downloads" / "extracted",
            project_root / "datasets" / "state_farm_raw",
            project_root / "datasets",
        ]

        for alt_path in alternative_paths:
            train_path = alt_path / "imgs" / "train"
            if train_path.exists():
                raw_data_dir = alt_path / "imgs"
                print(f"找到数据在: {raw_data_dir}")
                break
            elif alt_path.exists() and len(list(alt_path.glob("c*"))) > 0:
                raw_data_dir = alt_path
                print(f"找到数据在: {raw_data_dir}")
                break
        else:
            print("错误: 未找到数据集。请确保已下载并解压数据集。")
            return

    if not csv_path.exists():
        print(f"错误: CSV文件未找到: {csv_path}")

        # 尝试在其他位置查找CSV文件
        alternative_csv_paths = [
            raw_data_dir / "driver_imgs_list.csv",
            raw_data_dir.parent / "driver_imgs_list.csv",
            project_root / "datasets" / "driver_imgs_list.csv",
        ]

        for alt_csv_path in alternative_csv_paths:
            if alt_csv_path.exists():
                csv_path = alt_csv_path
                print(f"找到CSV文件在: {csv_path}")
                break
        else:
            print("请确保 driver_imgs_list.csv 文件存在。")
            return

    # 检查输出目录是否已存在
    if output_dir.exists():
        print(f"\n警告: 输出目录已存在: {output_dir}")
        print("目录内容:")
        for item in output_dir.iterdir():
            if item.is_dir():
                item_count = len(list(item.rglob("*.jpg")))
                print(f"  {item.name}/ - {item_count} images")
            else:
                print(f"  {item.name}")

        response = input("\n是否覆盖现有数据? (y/n): ").strip().lower()
        if response != 'y':
            print("处理已取消。")
            return

        # 备份原有数据
        backup_dir = output_dir.parent / f"state_farm_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        print(f"备份原有数据到: {backup_dir}")
        try:
            shutil.copytree(output_dir, backup_dir)
        except Exception as e:
            print(f"备份失败: {e}")

    # 询问处理选项
    print("\n处理选项:")
    deduplicate = input("是否进行去重? (y/n, 默认: y): ").strip().lower()
    if deduplicate == '':
        deduplicate = True
    else:
        deduplicate = deduplicate == 'y'

    check_quality = input("是否检查图像质量? (y/n, 默认: y): ").strip().lower()
    if check_quality == '':
        check_quality = True
    else:
        check_quality = check_quality == 'y'

    print(f"\n处理参数:")
    print(f"  去重: {'是' if deduplicate else '否'}")
    print(f"  质量检查: {'是' if check_quality else '否'}")
    print(f"  验证集比例: 20%")
    print(f"  随机种子: 42")

    # 执行处理
    print("\n开始处理数据集...")
    stats = process_dataset(
        raw_data_dir=raw_data_dir,
        output_dir=output_dir,
        csv_path=csv_path,
        val_size=0.2,
        deduplicate=deduplicate,
        check_quality=check_quality,
        seed=42
    )

    if stats:
        generate_report(stats, output_dir)

        print("\n" + "=" * 60)
        print("处理完成!")
        print("=" * 60)
        print(f"处理后的数据保存在: {output_dir}")

        # 显示最终目录结构
        print("\n最终目录结构:")
        print(f"{output_dir}/")

        # 显示训练集
        train_dir = output_dir / "train"
        if train_dir.exists():
            print(f"├── train/")
            class_folders = sorted(train_dir.glob("c*"))
            for i, class_folder in enumerate(class_folders):
                if class_folder.is_dir():
                    count = len(list(class_folder.glob("*.jpg")))
                    prefix = "├──" if i < len(class_folders) - 1 else "└──"
                    print(f"│   {prefix} {class_folder.name}/ ({count} images)")

        # 显示验证集
        val_dir = output_dir / "val"
        if val_dir.exists():
            print(f"└── val/")
            class_folders = sorted(val_dir.glob("c*"))
            for i, class_folder in enumerate(class_folders):
                if class_folder.is_dir():
                    count = len(list(class_folder.glob("*.jpg")))
                    prefix = "├──" if i < len(class_folders) - 1 else "└──"
                    print(f"    {prefix} {class_folder.name}/ ({count} images)")

        print("\n数据集已准备就绪，可用于训练:")
        print(f"训练目录: {output_dir / 'train'}")
        print(f"验证目录: {output_dir / 'val'}")
        print(f"\n在训练脚本中使用:")
        print(f"train_dir = '{output_dir / 'train'}'")
        print(f"val_dir = '{output_dir / 'val'}'")


if __name__ == "__main__":
    main()