import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torchvision import models
from torch.utils.data import DataLoader
import torch.nn.functional as F
import numpy as np
import random
import os
from PIL import Image
from torchvision.datasets import VOCSegmentation

# -------------------------------
# 1. CONFIGURATION PARAMETERS
# -------------------------------
NUM_CLASSES = 21  # PASCAL VOC 2012 has 21 classes
CROP_SIZE = 513  # As per paper
BATCH_SIZE = 16  # Required for Batch Normalization
EPOCHS = 10
BASE_LR = 0.007
DECAY = 0.9997  # Batch Norm decay
POWER = 0.9  # Poly learning rate decay
OUTPUT_STRIDE = 16  # Later will switch to 8
PRETRAINED = True  # Use pretrained ResNet weights
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# Directory for saving trained models
MODEL_SAVE_PATH = "./checkpoints/"
os.makedirs(MODEL_SAVE_PATH, exist_ok=True)  # Create directory if not exists


# -------------------------------
# 2. DATASET AND TRANSFORMS
# -------------------------------
class VOC2012Dataset(VOCSegmentation):
    def __init__(self, root, year="2012", image_set="train", transform=None):
        super().__init__(root, year=year, image_set=image_set, download=True)
        self.transform = transform

    def __getitem__(self, index):
        image = Image.open(self.images[index]).convert("RGB")
        mask = Image.open(self.masks[index])

        if self.transform:
            image, mask = self.transform(image, mask)

        return image, mask

    def __len__(self):
        return len(self.images)


# Data augmentation: Random scaling (0.5 to 2.0), horizontal flip
class Transform:
    def __call__(self, image, mask):
        # Resize randomly (scale augmentation)
        scale = random.uniform(0.5, 2.0)
        image = transforms.functional.resize(image, (int(CROP_SIZE * scale), int(CROP_SIZE * scale)))
        mask = transforms.functional.resize(mask, (int(CROP_SIZE * scale), int(CROP_SIZE * scale)), Image.NEAREST)

        # Random horizontal flip
        if random.random() > 0.5:
            image = transforms.functional.hflip(image)
            mask = transforms.functional.hflip(mask)

        # Convert to Tensor and normalize
        image = transforms.ToTensor()(image)
        image = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])(image)

        mask = torch.from_numpy(np.array(mask)).long()

        return image, mask


train_dataset = VOC2012Dataset(root="./data", year="2012", image_set="train", transform=Transform())
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)

# -------------------------------
# 3. MODEL: DeepLabV3 with ResNet-101
# -------------------------------
model = models.segmentation.deeplabv3_resnet101(pretrained=PRETRAINED, progress=True)
model.classifier[4] = nn.Conv2d(256, NUM_CLASSES, kernel_size=(1, 1))  # Adjust final layer for VOC classes
model.to(DEVICE)

# -------------------------------
# 4. LOSS FUNCTION AND OPTIMIZER
# -------------------------------
criterion = nn.CrossEntropyLoss(ignore_index=255)  # Ignore background pixels

optimizer = optim.SGD(model.parameters(), lr=BASE_LR, momentum=0.9, weight_decay=1e-4)


# Poly learning rate scheduler
def poly_lr(epoch, max_epochs, base_lr, power):
    return base_lr * ((1 - epoch / max_epochs) ** power)


# -------------------------------
# 5. TRAINING FUNCTION
# -------------------------------
def train():
    global BASE_LR
    model.train()

    for epoch in range(EPOCHS):
        running_loss = 0.0
        for batch_idx, (images, masks) in enumerate(train_loader):
            images, masks = images.to(DEVICE), masks.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)['out']  # Get output logits
            outputs = F.interpolate(outputs, size=masks.shape[1:], mode='bilinear',
                                    align_corners=False)  # Upsample logits

            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        # Adjust learning rate
        new_lr = poly_lr(epoch, EPOCHS, BASE_LR, POWER)
        for param_group in optimizer.param_groups:
            param_group['lr'] = new_lr

        print(f"Epoch [{epoch + 1}/{EPOCHS}], Loss: {running_loss / len(train_loader):.4f}, LR: {new_lr:.6f}")

        # Save model every 5 epochs
        if (epoch + 1) % 5 == 0:
            model_save_file = f"{MODEL_SAVE_PATH}deeplabv3_resnet101_epoch{epoch + 1}.pth"
            torch.save(model.state_dict(), model_save_file)
            print(f"✅ Model saved at: {model_save_file}")


# -------------------------------
# 6. RUN TRAINING
# -------------------------------
if __name__ == "__main__":
    train()
