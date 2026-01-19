import numpy as np
import pandas as pd
from PIL import Image
import torchvision
import os
"""
In order to reduce the submission file size, our metric uses run-length encoding on the pixel values.
Instead of submitting an exhaustive list of indices for your segmentation, you will submit pairs of values 
that contain a start position and a run length.
E.g. '1 3' implies starting at pixel 1 and running a total of 3 pixels 1,2,3. The competition format requires a space
delimited list of pairs. For example, '1 3 10 5' implies pixels 1,2,3,10,11,12,13,14 are to be included in the mask. 
The metric checks that the pairs are sorted, positive, and the decoded pixel values are not duplicated. 
----------------------------------------------------------------------------------------------------------------
Put the predicted segmentation images into the "image" folder(You need to create one) and run this python file.
"""

def get_img_file(image_dir):
    imagelist = []
    namelist = []
    for parent, dirnames, filenames in os.walk(image_dir):
        for filename in filenames:
            if filename.lower().endswith(
                    ('.bmp', '.dib', '.png', '.jpg', '.jpeg', '.pbm', '.pgm', '.ppm', '.tif', '.gif')):
                imagelist.append(os.path.join(parent, filename))
                namelist.append(filename)
        return imagelist, namelist


def turn_to_str(image_list):
    outputs = []
    for image_path in image_list:
        image = Image.open(image_path).convert('L')
        transform = torchvision.transforms.ToTensor()
        image = image.resize((512, 512), Image.Resampling.BILINEAR)
        image = transform(image)
        image[image > 0] = 1
        dots = np.where(image.flatten() == 1)[0]
        run_lengths = []
        prev = -2
        for b in dots:
            if (b > prev + 1):
                run_lengths.extend((b + 1, 0))
            run_lengths[-1] += 1
            prev = b
        output = ' '.join([str(r) for r in run_lengths])
        outputs.append(output)
    return outputs


def save_to_csv(name_list, str_list):
    df = pd.DataFrame(columns=['Id', 'Predicted'])
    df['Id'] = [i.split('.')[0] for i in name_list]
    df['Predicted'] = str_list
    df.to_csv('submission.csv', index=None)


if __name__=="__main__":
    image_dir = './image'
    image_list, name_list = get_img_file(image_dir)
    str_list = turn_to_str(image_list)
    save_to_csv(name_list, str_list)
# =========================================================
# File: src/retinaNN_predict.py
# Description: 预测测试集并将结果保存为二值化图像
# =========================================================

import sys

sys.path.insert(0, '../lib/')
import numpy as np
import os
import cv2
import configparser
from PIL import Image

from tensorflow.keras.models import model_from_json
from help_functions import *
from extract_patches import recompone, extract_ordered_overlap
from pre_processing import my_PreProc

# ---------------- 配置区域 ----------------
config = configparser.ConfigParser()
try:
    config.read('../configuration.txt', encoding='utf-8')
except:
    config.read('../configuration.txt')

path_data = config.get('data paths', 'path_local')
path_experiment = '../experiments/' + config.get('experiment name', 'name') + '/'
name_experiment = config.get('experiment name', 'name')

# 原始测试集路径（用于获取文件名）
RAW_TEST_DIR = "../DRIVE/test/images/"
# 预测结果保存路径
PREDICT_SAVE_DIR = "../predictions/"
# ----------------------------------------

# 1. 加载 HDF5 数据
print("Loading HDF5 data...")
original_imgs_test = load_hdf5(path_data + "DRIVE_dataset_imgs_test.hdf5")
border_masks_test = load_hdf5(path_data + "DRIVE_dataset_borderMasks_test.hdf5")

test_imgs_original = original_imgs_test.shape[0]
full_img_height = original_imgs_test.shape[2]
full_img_width = original_imgs_test.shape[3]

# 2. 预处理
print("Preprocessing test images...")
test_imgs = my_PreProc(original_imgs_test)

# 3. 加载模型
print(f"Loading model from {path_experiment}...")
architecture_path = os.path.join(path_experiment, name_experiment + '_architecture.json')
weights_path = os.path.join(path_experiment, name_experiment + '_best_weights.h5')

with open(architecture_path, 'r') as f:
    model = model_from_json(f.read())
model.load_weights(weights_path)
print("Model loaded successfully.")

# 4. 提取补丁
patch_height = 48
patch_width = 48
stride_height = 5
stride_width = 5

print("Extracting patches...")
patches_imgs_test, new_height, new_width, masks_test_mat = extract_ordered_overlap(
    test_imgs,
    patch_height,
    patch_width,
    stride_height,
    stride_width
)

# 5. 预测
print("Running prediction...")
predictions = model.predict(patches_imgs_test, batch_size=32, verbose=1)

# Reshape
print("Reshaping predictions...")
pred_patches = np.transpose(predictions, (0, 2, 1))
pred_patches = np.reshape(pred_patches, (pred_patches.shape[0], 2, patch_height, patch_width))

# 6. 重组图像
print("Reconstructing images...")
pred_imgs = recompone(pred_patches, new_height, new_width, stride_height, stride_width)
pred_imgs = pred_imgs[:, :, 0:full_img_height, 0:full_img_width]

# =========================================================
# 保存预测图像
# =========================================================
print(f"Saving predicted images to {PREDICT_SAVE_DIR}...")

if not os.path.exists(PREDICT_SAVE_DIR):
    os.makedirs(PREDICT_SAVE_DIR)

test_files = sorted([f for f in os.listdir(RAW_TEST_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])

for i in range(pred_imgs.shape[0]):
    # 获取概率图 (通道1是血管)
    prob_map = pred_imgs[i, 1, :, :]

    # 应用 FOV 掩膜
    fov_mask = border_masks_test[i, 0, :, :] / 255.0
    prob_map = prob_map * fov_mask

    # 二值化 (阈值 0.5)
    # 结果变成 0 或 255
    binary_mask = (prob_map > 0.5).astype(np.uint8) * 255

    # 获取对应的文件名
    if i < len(test_files):
        file_name = test_files[i]
        # 确保保存为 png 格式以免 jpg 压缩导致像素值不纯
        save_name = os.path.splitext(file_name)[0] + ".png"
    else:
        save_name = f"unknown_{i}.png"

    save_path = os.path.join(PREDICT_SAVE_DIR, save_name)

    # 保存图片
    im = Image.fromarray(binary_mask)
    im.save(save_path)

print("All predictions saved. Now run the csv generation script.")