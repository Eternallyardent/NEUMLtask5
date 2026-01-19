import os
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms.functional as TF
import torchvision.transforms as T
import random


class DriveDataset(Dataset):
    def __init__(self, image_dir, mask_dir=None, transform=None, mode='train'):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.mode = mode

        # 读取所有图片
        self.images = sorted([
            f for f in os.listdir(image_dir)
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.gif', '.bmp'))
        ])

        # CLAHE 增强对比度，有助于识别微细血管
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def preprocess(self, img_pil):
        img_np = np.array(img_pil)
        if len(img_np.shape) == 3:
            img_green = img_np[:, :, 1]
        else:
            img_green = img_np
        return Image.fromarray(self.clahe.apply(img_green))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # 1. 获取文件名
        img_name = self.images[idx]
        img_path = os.path.join(self.image_dir, img_name)

        # 2. 读取并预处理
        image = Image.open(img_path).convert("RGB")
        image = self.preprocess(image)

        mask = None
        if self.mode == 'train' and self.mask_dir:
            # 极简匹配逻辑：先找同名，找不到换后缀
            mask_path = os.path.join(self.mask_dir, img_name)
            if not os.path.exists(mask_path):
                # split('.') 返回列表，我们取文件名部分
                name_body = img_name.split('.')
                for ext in ['.gif', '.png', '.tif', '.jpg', '.bmp']:
                    candidate = os.path.join(self.mask_dir, name_body + ext)
                    if os.path.exists(candidate):
                        mask_path = candidate
                        break

            if os.path.exists(mask_path):
                mask = Image.open(mask_path).convert("L")
            else:
                mask = Image.new('L', (512, 512), 0)

        # 3. 强力数据增强 (关键优化点)
        if self.mode == 'train' and mask:
            # 基础翻转
            if random.random() > 0.5: image, mask = TF.hflip(image), TF.hflip(mask)
            if random.random() > 0.5: image, mask = TF.vflip(image), TF.vflip(mask)

            # 随机旋转 (-180 到 180 度)
            if random.random() > 0.5:
                angle = random.randint(-180, 180)
                image, mask = TF.rotate(image, angle), TF.rotate(mask, angle)

            # 随机仿射变换 (平移、缩放) - 这对血管分割非常有效
            if random.random() > 0.5:
                # 随机参数：旋转角度0，平移10%，缩放0.9-1.1
                params = T.RandomAffine.get_params(
                    degrees=(-0, 0), translate=(0.1, 0.1),
                    scale_ranges=(0.9, 1.1), shears=None, img_size=(512, 512)
                )
                image = TF.affine(image, *params, interpolation=T.InterpolationMode.BILINEAR)
                mask = TF.affine(mask, *params, interpolation=T.InterpolationMode.NEAREST)

        # 4. 统一尺寸与转 Tensor
        image = TF.resize(image, (512, 512))
        x = TF.to_tensor(image)

        if mask:
            mask = TF.resize(mask, (512, 512), interpolation=Image.NEAREST)
            y = (TF.to_tensor(mask) > 0.5).float()
            return x, y, img_name

        return x, img_name