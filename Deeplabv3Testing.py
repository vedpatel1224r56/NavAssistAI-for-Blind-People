import torch
import random
import os
import numpy as np
import torchvision.transforms as T
import torchvision.models.segmentation as models
from torchvision.datasets import VOCSegmentation
from torch.utils.data import DataLoader, Subset
from torchvision.utils import save_image
from PIL import Image
from tqdm import tqdm

# 1. Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# 2. Load trained model (assumes model is already trained)
model = models.deeplabv3_mobilenet_v3_large(weights=None, weights_backbone=None)
model.classifier[4] = torch.nn.Conv2d(256, 21, kernel_size=1)  # 21 classes for Pascal VOC
model.load_state_dict(torch.load("deeplabv3_trained.pth")) 
model.eval().to(device)

# 3. Create output folder
output_dir = 'Deeplabv3_pascal_results'
os.makedirs(output_dir, exist_ok=True)

# 4. Define transforms
transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225])
])

target_transform = T.Compose([
    T.Resize((224, 224), interpolation=Image.NEAREST),
    T.PILToTensor()
])

# 5. Load full Pascal VOC training set and split manually
full_dataset = VOCSegmentation(
    root='./data', year='2012', image_set='train',
    download=True, transform=transform, target_transform=target_transform
)

# Manual 80/20 split
total_len = len(full_dataset)
indices = list(range(total_len))
random.shuffle(indices)

split_idx = int(0.8 * total_len)
train_indices = indices[:split_idx]
test_indices = indices[split_idx:]

test_dataset = Subset(full_dataset, test_indices)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

# 6. Metrics
def pixel_accuracy(pred_mask, true_mask):
    correct = (pred_mask == true_mask).sum()
    total = torch.numel(true_mask)
    return correct.item() / total

def intersection_over_union(pred_mask, true_mask, num_classes=21):
    iou_list = []
    pred_mask = pred_mask.view(-1)
    true_mask = true_mask.view(-1)

    for cls in range(num_classes):
        pred_inds = pred_mask == cls
        target_inds = true_mask == cls

        intersection = (pred_inds & target_inds).sum().item()
        union = (pred_inds | target_inds).sum().item()

        if union == 0:
            continue
        iou_list.append(intersection / union)

    return sum(iou_list) / len(iou_list) if iou_list else 0.0

# 7. Run evaluation
pixel_accuracies = []
ious = []

with torch.no_grad():
    for i, (img, mask) in enumerate(test_loader):
        img = img.to(device)
        mask = mask.squeeze(1).to(device).long()

        output = model(img)['out']
        pred = torch.argmax(output.squeeze(), dim=0)

        acc = pixel_accuracy(pred, mask)
        miou = intersection_over_union(pred, mask)

        pixel_accuracies.append(acc)
        ious.append(miou)

        # Save input, GT, prediction
        input_img = img.squeeze().cpu()
        input_img = input_img * torch.tensor([0.229, 0.224, 0.225]).view(3,1,1) + torch.tensor([0.485, 0.456, 0.406]).view(3,1,1)
        input_img = torch.clamp(input_img, 0, 1)

        save_image(input_img, os.path.join(output_dir, f'{i:04d}_input.png'))
        save_image(mask.float().cpu() / 21.0, os.path.join(output_dir, f'{i:04d}_mask.png'))
        save_image(pred.float().cpu() / 21.0, os.path.join(output_dir, f'{i:04d}_pred.png'))

# 8. Final Report
print(f"\nSaved predictions for {len(test_dataset)} test images in '{output_dir}'")
print(f"Average Pixel Accuracy: {np.mean(pixel_accuracies) * 100:.2f}%")
print(f"Mean IoU (mIoU): {np.mean(ious) * 100:.2f}%")
