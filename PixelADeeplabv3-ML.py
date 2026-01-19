import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import torchvision.transforms as transforms
from torchvision.datasets import VOCSegmentation
from sklearn.model_selection import KFold  # For K-fold splitting
import os

# Device setup
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")

# Hyperparameters
IMG_SIZE = (256, 256)  # Crop size
BATCH_SIZE = 4  # Adjust for memory limitations
NUM_CLASSES = 21  # VOC has 21 classes (0-20 are valid, 255 is ignored)
NUM_EPOCHS = 2  # Training epochs
K_FOLDS = 4  # Number of folds for cross-validation
MODEL_SAVE_PATH = '/Users/vedpatel/PycharmProjects/slam/_fold3_epoch3.pth'  # Custom path to save the model

# Data augmentation
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE[0], scale=(0.5, 2.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomAffine(degrees=0, scale=(0.5, 1.5), shear=0.2),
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
    kfold = KFold(n_splits=K_FOLDS, shuffle=True, random_state=42)
    return full_dataset, kfold


# Load DeepLabV3 model
def load_deeplab_model(output_stride=16):
    from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights
    model = deeplabv3_resnet50(weights=DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1)
    model.classifier[4] = nn.Conv2d(256, NUM_CLASSES, kernel_size=1)
    return model.to(device)


# Save model checkpoint
def save_model(model, fold, epoch, path=MODEL_SAVE_PATH):
    model_path = f'{path.split(".")[0]}_fold{fold+1}_epoch{epoch+1}.pth'
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path}")


# Load model checkpoint
def load_model(model, fold, epoch, path=MODEL_SAVE_PATH):
    model_path = f'{path.split(".")[0]}_fold{fold+1}_epoch{epoch+1}.pth'
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path))
        print(f"Model loaded from {model_path}")
    else:
        print("No pre-trained model found, starting training from scratch.")
    return model


# Training function
def train(model, train_loader, num_epochs):
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss(ignore_index=255)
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


# Evaluation function to calculate pixel accuracy
def evaluate(model, val_loader):
    model.eval()
    correct_pixels, total_pixels = 0, 0
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Evaluating"):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)['out']
            _, predicted = torch.max(outputs, 1)  # Get the predicted class for each pixel
            correct_pixels += (predicted == labels).sum().item()  # Count correct predictions
            total_pixels += labels.numel()  # Count total number of pixels
    pixel_accuracy = 100 * correct_pixels / total_pixels
    print(f"Pixel Accuracy: {pixel_accuracy:.2f}%")
    return pixel_accuracy


# Main function
if __name__ == '__main__':
    # Load dataset
    full_dataset, kfold = load_voc_dataset()

    # Cross-validation training
    for fold, (train_idx, val_idx) in enumerate(kfold.split(full_dataset)):
        print(f"Fold {fold + 1}/{K_FOLDS}")
        train_subset = torch.utils.data.Subset(full_dataset, train_idx)
        val_subset = torch.utils.data.Subset(full_dataset, val_idx)
        train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False)

        model = load_deeplab_model(output_stride=16)

        # Load pre-trained model if it exists, otherwise train from scratch
        model = load_model(model, fold, epoch=0)  # First epoch or starting fresh

        train(model, train_loader, NUM_EPOCHS)

        # Save the model after training
        save_model(model, fold, epoch=NUM_EPOCHS)

        evaluate(model, val_loader)

    # Evaluate on the entire dataset
    print("\nEvaluating on the entire dataset:")
    full_loader = DataLoader(full_dataset, batch_size=BATCH_SIZE, shuffle=False)
    evaluate(model, full_loader)
