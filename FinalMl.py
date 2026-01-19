import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import torchvision.transforms as T
from torchvision import models, datasets, transforms
from torchvision.datasets import VOCSegmentation
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import torch.nn.functional as F

# Device setup
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")  # Use MPS for Mac
print(f"Using device: {device}")

# Hyperparameters
IMG_SIZE = (256, 256)  # Crop size
BATCH_SIZE = 4  # Adjust for memory limitations
NUM_CLASSES = 21  # VOC has 21 classes (0-20 are valid, 255 is ignored)
NUM_EPOCHS = 5  # Training epochs

# Data augmentation with random scaling
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE[0], scale=(0.5, 2.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomAffine(degrees=0, scale=(0.5, 1.5), shear=0.2),  # Added random scaling
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# Modify target transform to fix invalid labels
def target_transform_upscale(output_size):
    return transforms.Compose([
        transforms.Resize(output_size, interpolation=transforms.InterpolationMode.NEAREST),  # Avoid label corruption
        transforms.PILToTensor(),
        transforms.Lambda(lambda x: torch.clamp(x.squeeze(0).long(), 0, NUM_CLASSES - 1)),  # Clamp to valid range
    ])


# Custom dataset wrapper
class VOCSegmentationDataset(VOCSegmentation):
    def __getitem__(self, index):
        image, target = super().__getitem__(index)
        target = target.convert('L')  # Convert to grayscale (single-channel mask)
        image = train_transform(image)  # Apply data augmentation
        target = target_transform_upscale(IMG_SIZE)(target).long()  # Fix label range
        return image, target


# Load dataset
def load_voc_dataset():
    train_set = VOCSegmentationDataset(root='./data', year='2012', image_set='train', download=True)
    val_set = VOCSegmentationDataset(root='./data', year='2012', image_set='val', download=True)

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)

    # Debug: Check label values
    for _, labels in train_loader:
        print("Unique label values in dataset:", torch.unique(labels))
        break  # Print once

    return train_loader, val_loader


# Load DeepLabV3 model
def load_deeplab_model(output_stride=16):
    from torchvision.models.segmentation import deeplabv3_resnet101, DeepLabV3_ResNet101_Weights

    model = deeplabv3_resnet101(weights=DeepLabV3_ResNet101_Weights.COCO_WITH_VOC_LABELS_V1)

    # Adjust output stride (optional)
    if output_stride == 8:
        model.backbone.layer4[0].conv2.stride = (1, 1)
        model.backbone.layer4[0].downsample[0].stride = (1, 1)

    model.classifier[4] = nn.Conv2d(256, NUM_CLASSES, kernel_size=1)  # Adjust output classes
    return model.to(device)


# Training function
def train(model, train_loader, num_epochs):
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss(ignore_index=255)  # Ignore invalid labels

    for epoch in range(num_epochs):
        running_loss = 0.0
        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{num_epochs}"):
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)['out']
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch {epoch + 1} - Loss: {running_loss / len(train_loader)}")


# Evaluation function
def evaluate(model, val_loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Evaluating"):
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)['out']
            _, predicted = torch.max(outputs, 1)
            total += labels.numel()
            correct += (predicted == labels).sum().item()

    print(f"Accuracy: {100 * correct / total:.2f}%")


device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def inference(model, val_loader, scales=[0.75, 1.0, 1.25], flip=False):

    model.eval()
    all_predictions, all_images = [], []

    with torch.no_grad():
        for images, _ in tqdm(val_loader, desc="Inference"):
            images = images.to(device)
            all_images.append(images.cpu())  # Store original images

            predictions = []
            for scale in scales:
                resized_images = F.interpolate(images, scale_factor=scale, mode='bilinear', align_corners=False)
                output = model(resized_images)['out']

                if flip:
                    flipped_images = torch.flip(resized_images, dims=[3])
                    flipped_output = model(flipped_images)['out']
                    output = (output + flipped_output) / 2  # Average normal and flipped predictions

                # Resize back to original size
                output = F.interpolate(output, size=images.shape[2:], mode='bilinear', align_corners=False)
                predictions.append(output)

            avg_prediction = torch.mean(torch.stack(predictions), dim=0)  # Average over scales
            all_predictions.append(avg_prediction)

    return all_predictions, all_images


def visualize_predictions(images, predictions, num_classes=21):

    for i in range(len(images)):
        img = images[i].cpu().numpy().transpose(1, 2, 0)
        pred = predictions[i].cpu().numpy().argmax(axis=0)

        fig, axes = plt.subplots(1, 3, figsize=(12, 6))

        axes[0].imshow(img)
        axes[0].set_title("Image")
        axes[0].axis('off')

        axes[1].imshow(pred)
        axes[1].set_title("Prediction")
        axes[1].axis('off')

        axes[2].imshow(pred)
        axes[2].set_title("Segmentation Mask")
        axes[2].axis('off')

        plt.colorbar(ax=axes[2])
        plt.show()


# Function to calculate valid weights for different atrous rates
def calculate_atrous_valid_weights(feature_map_size=65, filter_size=3, max_atrous_rate=16):
    # Initialize list to store the normalized count of valid weights
    valid_weights = []

    # Calculate the number of valid weights for each atrous rate
    for atrous_rate in range(1, max_atrous_rate + 1):
        # The effective filter size at current atrous rate
        effective_filter_size = filter_size + (filter_size - 1) * (atrous_rate - 1)

        # Calculate the valid region size (region where filter can be applied)
        valid_region_size = feature_map_size - effective_filter_size + 1

        # Calculate the number of valid weights in the feature map
        valid_count = valid_region_size ** 2

        # Normalize by the total number of possible positions (feature_map_size^2)
        normalized_count = valid_count / (feature_map_size ** 2)

        valid_weights.append(normalized_count)

    return valid_weights


# Function to plot the normalized count of valid weights vs atrous rate
def plot_atrous_rate_curve(valid_weights):
    atrous_rates = range(1, len(valid_weights) + 1)

    plt.figure(figsize=(8, 6))
    plt.plot(atrous_rates, valid_weights, marker='o', linestyle='-', color='b')
    plt.title("Normalized Count of Valid Weights with 3x3 Filter vs Atrous Rate")
    plt.xlabel("Atrous Rate")
    plt.ylabel("Normalized Count of Valid Weights")
    plt.grid(True)
    plt.show()


# Main function
if __name__ == '__main__':
    # Load dataset
    train_loader, val_loader = load_voc_dataset()

    # Initialize DeepLabV3 model
    model = load_deeplab_model(output_stride=16)  # Change to 8 if needed

    # Train the model
    train(model, train_loader, num_epochs=NUM_EPOCHS)

    # Evaluate the model
    evaluate(model, val_loader)

    # Perform inference and visualize predictions
    predictions, images = inference(model, val_loader)
    visualize_predictions(images, predictions)

    # Calculate normalized valid weights for atrous rates
    valid_weights = calculate_atrous_valid_weights()

    # Plot the result
    plot_atrous_rate_curve(valid_weights)
