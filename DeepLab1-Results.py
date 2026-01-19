import torch
import torchvision.models.segmentation as models
import torchvision.transforms as transforms
from torchvision.datasets import VOCSegmentation
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

# Check available device (MPS for Mac, CUDA for GPU, else CPU)
device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")


# Function to modify DeepLabV3 model for different output strides
def get_deeplab_model(output_stride=16, num_classes=21):
    model = models.deeplabv3_resnet50(weights="DEFAULT")  # Updated weights argument
    model.classifier[4] = torch.nn.Conv2d(256, num_classes, kernel_size=1)  # Adjust for dataset classes

    # Modify output stride using atrous convolution
    if output_stride == 8:
        model.backbone.layer3[0].conv2.dilation = (2, 2)
        model.backbone.layer3[0].conv2.padding = (2, 2)
        model.backbone.layer4[0].conv2.dilation = (4, 4)
        model.backbone.layer4[0].conv2.padding = (4, 4)

    elif output_stride == 16:
        model.backbone.layer3[0].conv2.dilation = (1, 1)
        model.backbone.layer3[0].conv2.padding = (1, 1)
        model.backbone.layer4[0].conv2.dilation = (2, 2)
        model.backbone.layer4[0].conv2.padding = (2, 2)

    elif output_stride == 32:
        model.backbone.layer3[0].conv2.dilation = (1, 1)
        model.backbone.layer3[0].conv2.padding = (1, 1)
        model.backbone.layer4[0].conv2.dilation = (1, 1)
        model.backbone.layer4[0].conv2.padding = (1, 1)

    return model.to(device)


# Function to load dataset
def get_dataloader(batch_size=4):
    transform = transforms.Compose([
        transforms.Resize((384, 384)),  # Reduce resolution
        transforms.ToTensor()
    ])

    target_transform = transforms.Compose([
        transforms.Resize((384, 384), interpolation=transforms.InterpolationMode.NEAREST),
        transforms.ToTensor()
    ])

    dataset = VOCSegmentation(root="./data", year="2012", image_set="train", download=True, transform=transform,
                              target_transform=target_transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    return dataloader


# Training function
def train_model(model, dataloader, num_epochs=5, learning_rate=0.007):
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = torch.nn.CrossEntropyLoss()

    model.train()
    for epoch in range(num_epochs):
        total_loss = 0
        for images, targets in tqdm(dataloader, desc=f"Epoch {epoch + 1}/{num_epochs}", position=0, leave=True):
            images = images.to(device)
            targets = targets.squeeze(1).long().to(device)  # Convert mask to class labels

            optimizer.zero_grad()
            outputs = model(images)['out']
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch + 1}/{num_epochs}, Loss: {total_loss / len(dataloader):.4f}")


# Compute mean Intersection-over-Union (mIoU)
def compute_miou(model, dataloader):
    model.eval()
    iou_scores = []

    with torch.no_grad():
        for images, targets in tqdm(dataloader, desc="Evaluating", position=0, leave=True):
            images = images.to(device)
            targets = targets.squeeze(1).long().to(device)

            outputs = model(images)['out']
            preds = torch.argmax(outputs, dim=1)  # Get predicted class indices

            # Compute IoU (Jaccard Index)
            intersection = torch.logical_and(preds, targets).sum(dim=(1, 2))
            union = torch.logical_or(preds, targets).sum(dim=(1, 2))
            iou = intersection / (union + 1e-6)

            iou_scores.extend(iou.cpu().numpy())

    return np.mean(iou_scores) * 100  # Convert to percentage


# Visualization function for predictions
def visualize_predictions(model, dataloader):
    model.eval()
    images, targets = next(iter(dataloader))
    images, targets = images.to(device), targets.squeeze(1).long().to(device)

    with torch.no_grad():
        outputs = model(images)['out']
        preds = torch.argmax(outputs, dim=1)

    fig, axes = plt.subplots(len(images), 3, figsize=(10, 5 * len(images)))

    for i in range(len(images)):
        img = images[i].permute(1, 2, 0).cpu().numpy()
        target = targets[i].cpu().numpy()
        pred = preds[i].cpu().numpy()

        axes[i, 0].imshow(img)
        axes[i, 0].set_title("Original Image")
        axes[i, 1].imshow(target, cmap="jet")
        axes[i, 1].set_title("Ground Truth")
        axes[i, 2].imshow(pred, cmap="jet")
        axes[i, 2].set_title("Predicted Segmentation")

        for ax in axes[i]:
            ax.axis("off")

    plt.show()


# Run training and evaluation for different output strides
dataloader = get_dataloader()

for os in [8, 16, 32]:  # Only valid output strides: 8, 16, 32
    print(f"\n Training and Evaluating for Output Stride {os} ")
    model = get_deeplab_model(output_stride=os)

    print(" Training Model...")
    train_model(model, dataloader)

    print(" Evaluating Model...")
    miou = compute_miou(model, dataloader)

    print(f" Output Stride {os}: mIoU = {miou:.2f}%\n")

# Visualize predictions
visualize_predictions(model, dataloader)
