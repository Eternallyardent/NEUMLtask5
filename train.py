import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from src.dataset import DriveDataset
from src.model import UNet
import os
from tqdm import tqdm

# 超参数
LEARNING_RATE = 1e-4
BATCH_SIZE = 4
NUM_EPOCHS = 100
IMAGE_DIR = './dataset/train/images'
MASK_DIR = './dataset/train/masks'


def dice_coeff(pred, target):
    """计算 Dice 系数 (越高越好)"""
    smooth = 1.
    pred = (pred > 0.5).float()
    intersection = (pred * target).sum()
    return (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)


def dice_loss_fn(pred, target):
    """Dice Loss (越低越好)"""
    smooth = 1.
    intersection = (pred * target).sum()
    return 1 - ((2. * intersection + smooth) / (pred.sum() + target.sum() + smooth))


def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 数据准备
    full_dataset = DriveDataset(IMAGE_DIR, MASK_DIR, mode='train')

    # 划分验证集 (20张图，16训练，4验证)
    n_val = 4
    n_train = len(full_dataset) - n_val
    train_set, val_set = random_split(full_dataset, [n_train, n_val])

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False)

    model = UNet(n_channels=1, n_classes=1).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 学习率调度器
    # 注意：verbose=True 在新版 PyTorch 中可能会报 Warning，建议移除或忽略
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', patience=10, factor=0.5, verbose=True)
    bce = torch.nn.BCELoss()

    best_dice = 0.0

    for epoch in range(NUM_EPOCHS):
        model.train()
        epoch_loss = 0
        loop = tqdm(train_loader, desc=f'Epoch {epoch + 1}/{NUM_EPOCHS}')

        for imgs, masks, _ in loop:
            imgs = imgs.to(device)
            masks = masks.to(device)

            preds = model(imgs)
            loss = bce(preds, masks) + dice_loss_fn(preds, masks)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        # 验证阶段
        model.eval()
        val_dice_score = 0
        with torch.no_grad():
            for imgs, masks, _ in val_loader:
                imgs = imgs.to(device)
                masks = masks.to(device)
                preds = model(imgs)
                # 计算纯 Dice 分数用于监控
                val_dice_score += dice_coeff(preds, masks).item()

        avg_val_dice = val_dice_score / n_val

        # 【修复关键点】增加 [0] 索引
        # optimizer.param_groups 是一个列表，我们需要访问第一个参数组（通常只有一个）
        current_lr = optimizer.param_groups[0]['lr']

        print(f"Validation Dice Score: {avg_val_dice:.4f} | LR: {current_lr:.6f}")

        # 调度器根据 Dice 分数调整 LR (越大越好，所以 mode='max')
        scheduler.step(avg_val_dice)

        if avg_val_dice > best_dice:
            best_dice = avg_val_dice
            if not os.path.exists('./output/models'):
                os.makedirs('./output/models')
            torch.save(model.state_dict(), './output/models/best_unet.pth')
            print(f"Model Saved! New Best Dice: {best_dice:.4f}")


if __name__ == '__main__':
    train()