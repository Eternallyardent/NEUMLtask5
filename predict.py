import torch
from src.dataset import DriveDataset
from src.model import UNet
from PIL import Image
import numpy as np
import os


def predict():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    output_dir = './image'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    model = UNet(n_channels=1, n_classes=1).to(device)
    try:
        model.load_state_dict(torch.load('./output/models/best_unet.pth', map_location=device, weights_only=True))
    except TypeError:
        model.load_state_dict(torch.load('./output/models/best_unet.pth', map_location=device))
    except FileNotFoundError:
        print("Error: 找不到模型文件，请先运行 train.py")
        return

    model.eval()

    test_dir = './dataset/test/images'
    test_dataset = DriveDataset(test_dir, mode='test')

    print(f"Starting Inference on {len(test_dataset)} images...")

    with torch.no_grad():
        # 【关键修复】直接遍历 Dataset，避开 DataLoader 的元组包装
        for i in range(len(test_dataset)):
            img, img_name = test_dataset[i]

            # 手动增加 batch 维度: (3, 512, 512) -> (1, 3, 512, 512)
            img = img.unsqueeze(0).to(device)

            pred = model(img)
            pred = (pred > 0.5).float()
            pred_np = pred.cpu().numpy().squeeze()

            # 血管=255, 背景=0
            pred_img = (pred_np * 255).astype(np.uint8)

            save_path = os.path.join(output_dir, img_name)
            Image.fromarray(pred_img, mode='L').save(save_path)
            print(f"[{i + 1}/{len(test_dataset)}] Saved {save_path}")

    print("Inference Done.")


if __name__ == '__main__':
    predict()