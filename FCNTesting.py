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

# 1. Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 2. Load FCN model
model = models.fcn_resnet50(
    weights=models.FCN_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1
)
model.eval().to(device)

# 3. Create output folder
output_dir = 'FCN_pascal_results1'
os.makedirs(output_dir, exist_ok=True)

# 4. Transformation
transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225])
])

# 5. Load dataset
full_dataset = VOCSegmentation(
    root='./data', year='2012', image_set='train', download=True,
    transform=transform,
    target_transform=T.Compose([
        T.Resize((224, 224), interpolation=Image.NEAREST),
        T.PILToTensor()
    ])
)

# 6. Split 80% training, 20% testing
total_len = len(full_dataset)
indices = list(range(total_len))
random.shuffle(indices)
split = int(0.8 * total_len)

train_indices = indices[:split]
test_indices = indices[split:]

train_dataset = Subset(full_dataset, train_indices)
test_dataset = Subset(full_dataset, test_indices)

train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

# 7. Metrics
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
            continue  # ignore if no ground truth nor prediction
        iou_list.append(intersection / union)

    if len(iou_list) == 0:
        return 0.0
    return sum(iou_list) / len(iou_list)

# 8. Evaluate and save results
pixel_accuracies = []
ious = []

with torch.no_grad():
    for i, (img, mask) in enumerate(test_loader):
        img = img.to(device)
        mask = mask.squeeze(1).to(device)
        output = model(img)['out']
        pred = torch.argmax(output.squeeze(), dim=0)

        # Metrics
        acc = pixel_accuracy(pred, mask.squeeze())
        miou = intersection_over_union(pred, mask.squeeze())

        pixel_accuracies.append(acc)
        ious.append(miou)

        # Save outputs
        input_img = img.squeeze().cpu()
        input_img = input_img * torch.tensor([0.229, 0.224, 0.225]).view(3,1,1) + torch.tensor([0.485, 0.456, 0.406]).view(3,1,1)
        input_img = torch.clamp(input_img, 0, 1)

        save_image(input_img, os.path.join(output_dir, f'{i:04d}_input.png'))
        save_image(mask.float() / 21.0, os.path.join(output_dir, f'{i:04d}_mask.png'))
        save_image(pred.float().cpu() / 21.0, os.path.join(output_dir, f'{i:04d}_pred.png'))

# 9. Final Report
print(f"\nSaved predictions for {len(test_dataset)} images in '{output_dir}'")
print(f"Average Pixel Accuracy: {np.mean(pixel_accuracies) * 100:.2f}%")
print(f"Mean IoU (mIoU): {np.mean(ious) * 100:.2f}%")
