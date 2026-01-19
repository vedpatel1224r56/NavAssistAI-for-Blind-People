import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import torchvision.transforms as transforms
from torchvision.datasets import VOCSegmentation
import numpy as np  # To calculate mIoU
import os
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR

# Device setup
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")

# Hyperparameters
IMG_SIZE = (256, 256)  # Crop size
BATCH_SIZE = 8  # Increase batch size
NUM_CLASSES = 21  # VOC has 21 classes (0-20 are valid, 255 is ignored)
MODEL_PATH = '/Users/vedpatel/PycharmProjects/slam/trained_model.pth'  # Path to the pre-trained model
NUM_EPOCHS = 20  # Increase epochs for better training
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5  # Regularization to avoid overfitting

# Data augmentation
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE[0], scale=(0.5, 2.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomAffine(degrees=0, scale=(0.5, 1.5), shear=0.2),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.2),  # Add color jitter
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Target transformation
def target_transform_upscale(output_size):
    return transforms.Compose([
        transforms.Resize(output_size, interpolation=transforms.InterpolationMode.NEAREST),
        transforms.PILToTensor(),
        transforms.Lambda(lambda x: torch.clamp(x.squeeze(0).long(), 0, NUM_CLASSES - 1)),
    ])

# Custom dataset class
class VOCSegmentationDataset(VOCSegmentation):
    def __getitem__(self, index):
        image, target = super().__getitem__(index)
        target = target.convert('L')
        image = train_transform(image)
        target = target_transform_upscale(IMG_SIZE)(target).long()
        return image, target

# Load dataset
def load_voc_dataset():
    full_dataset = VOCSegmentationDataset(root='./data', year='2012', image_set='train', download=True)
    return full_dataset

# Load DeepLabV3 model
def load_deeplab_model(output_stride=16):
    from torchvision.models.segmentation import deeplabv3_resnet101, DeepLabV3_ResNet101_Weights
    model = deeplabv3_resnet101(weights=DeepLabV3_ResNet101_Weights.COCO_WITH_VOC_LABELS_V1)
    model.classifier[4] = nn.Conv2d(256, NUM_CLASSES, kernel_size=1)
    return model.to(device)

# Load pre-trained model from file
def load_model_from_file(model, model_path=MODEL_PATH):
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path))
        print(f"Model loaded from {model_path}")
    else:
        print("No pre-trained model found at the specified path.")
    return model

# Function to calculate IoU
def calculate_iou(predicted, labels, num_classes=NUM_CLASSES):
    iou_list = []
    for i in range(num_classes):
        intersection = ((predicted == i) & (labels == i)).sum().item()
        union = ((predicted == i) | (labels == i)).sum().item()
        iou = intersection / union if union != 0 else 0  # Avoid division by zero
        iou_list.append(iou)
    return np.mean(iou_list)  # Return mean IoU

# Evaluation function to calculate mIoU
def evaluate(model, val_loader):
    model.eval()
    all_ious = []
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Evaluating"):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)['out']
            _, predicted = torch.max(outputs, 1)  # Get the predicted class for each pixel
            iou = calculate_iou(predicted, labels)  # Calculate IoU for each batch
            all_ious.append(iou)
    mean_iou = np.mean(all_ious)
    print(f"Mean IoU: {mean_iou:.4f}")
    return mean_iou

# Inference function
def inference(model, val_loader):
    model.eval()
    all_predictions = []
    with torch.no_grad():
        for images, _ in tqdm(val_loader, desc="Inference"):
            images = images.to(device)
            outputs = model(images)['out']
            all_predictions.append(outputs.cpu())
    return all_predictions

# Main function
if __name__ == '__main__':
    # Load dataset
    full_dataset = load_voc_dataset()

    # Load the pre-trained model
    model = load_deeplab_model(output_stride=16)
    model = load_model_from_file(model)

    # Optimizer and learning rate scheduler
    optimizer = Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = StepLR(optimizer, step_size=5, gamma=0.7)  # Decay LR every 5 epochs

    # Train for a few epochs first if you need to fine-tune the model
    # ...

    # Evaluate on the entire dataset
    print("\nEvaluating on the entire dataset:")
    full_loader = DataLoader(full_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    evaluate(model, full_loader)

    # Perform inference
    predictions = inference(model, full_loader)
