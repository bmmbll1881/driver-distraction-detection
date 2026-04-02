"""
Data augmentation and preprocessing transforms
"""
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np
from PIL import Image


def get_clip_transforms(is_train=False, input_size=224):
    """
    Get data transforms for CLIP model
    
    Args:
        is_train: Whether for training (with augmentation) or evaluation
        input_size: Input image size (default 224 for CLIP)
    
    Returns:
        Albumentations transform pipeline
    """
    if is_train:
        transform = A.Compose([
            A.Resize(input_size, input_size),
            A.HorizontalFlip(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.1,
                scale_limit=0.1,
                rotate_limit=15,
                p=0.5
            ),
            A.OneOf([
                A.GaussNoise(var_limit=(10.0, 50.0)),
                A.GaussianBlur(),
                A.MotionBlur(),
            ], p=0.3),
            A.OneOf([
                A.RandomBrightnessContrast(
                    brightness_limit=0.2,
                    contrast_limit=0.2
                ),
                A.HueSaturationValue(
                    hue_shift_limit=20,
                    sat_shift_limit=30,
                    val_shift_limit=20
                ),
            ], p=0.3),
            A.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711],
            ),
            ToTensorV2(),
        ])
    else:
        transform = A.Compose([
            A.Resize(input_size, input_size),
            A.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711],
            ),
            ToTensorV2(),
        ])
    
    return transform


def pil_to_numpy(image):
    """Convert PIL Image to numpy array"""
    return np.array(image)


def numpy_to_pil(image):
    """Convert numpy array to PIL Image"""
    return Image.fromarray(image)
