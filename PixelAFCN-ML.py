import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import torchvision.transforms as transforms
from torchvision.datasets import VOCSegmentation
from sklearn.model_selection import KFold  # For K-fold splitting
from torchvision.models.segmentation import fcn_resnet50, FCN_ResNet50_Weights  # FCN model with ResNet-50

# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Hyperparameters
IMG_SIZE = (256, 256)  # Crop size
BATCH_SIZE = 4  # Adjust for memory limitations
NUM_CLASSES = 21  # Pascal VOC has 21 classes (0-20 are valid, 255 is ignored)
NUM_EPOCHS = 2  # Training epochs
K_FOLDS = 4  # Number of folds for cross-validation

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

# Load FCN model with ResNet-50 backbone
def load_fcn_model():
    model = fcn_resnet50(weights=FCN_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1)  # Using ResNet-50
    model.classifier[4] = nn.Conv2d(512, NUM_CLASSES, kernel_size=1)  # Update classifier for Pascal VOC
    return model.to(device)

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
            outputs = model(images)['out']  # FCN output is a dictionary with 'out' key
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        print(f"Epoch {epoch + 1} - Loss: {running_loss / len(train_loader)}")

# Evaluation function
def evaluate(model, val_loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Evaluating"):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)['out']  # FCN output is a dictionary with 'out' key
            _, predicted = torch.max(outputs, 1)
            total += labels.numel()
            correct += (predicted == labels).sum().item()
    print(f"Accuracy: {100 * correct / total:.2f}%")

# Inference function
def inference(model, val_loader):
    model.eval()
    all_predictions = []
    with torch.no_grad():
        for images, _ in tqdm(val_loader, desc="Inference"):
            images = images.to(device)
            outputs = model(images)['out']  # FCN output is a dictionary with 'out' key
            all_predictions.append(outputs.cpu())
    return all_predictions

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

        model = load_fcn_model()
        train(model, train_loader, NUM_EPOCHS)
        evaluate(model, val_loader)

    # Evaluate on the entire dataset
    print("\nEvaluating on the entire dataset:")
    full_loader = DataLoader(full_dataset, batch_size=BATCH_SIZE, shuffle=False)
    evaluate(model, full_loader)

    # Perform inference
    predictions = inference(model, full_loader)
