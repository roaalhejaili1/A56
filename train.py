import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
import torchvision
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
import time

transform_train = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(64, padding=4),
    transforms.ToTensor(),
])

transform_val = transforms.Compose([
    transforms.ToTensor(),
])

data_path = r"C:\Users\roaa1\Downloads\DL ASSIGHMENT 5\tiny-imagenet-200"
trainset = datasets.ImageFolder(root=data_path + r"\train", transform=transform_train)
valset = datasets.ImageFolder(root=data_path + r"\val", transform=transform_val)
trainloader = DataLoader(trainset, batch_size=128, shuffle=True)
valloader = DataLoader(valset, batch_size=128, shuffle=False)

device = torch.device('cuda')
model = AlexNet().to(device)
criterion = nn.NLLLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

total_start = time.time()
epochs = 50
for epoch in range(epochs):
    start_time = time.time()
    running_loss = 0.0
    correct = 0
    total = 0
    model.train()
    for images, labels in trainloader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    train_acc = 100 * correct / total
    
    model.eval()
    val_correct = 0
    val_total = 0
    with torch.no_grad():
        for images, labels in valloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()
    
    val_acc = 100 * val_correct / val_total
    epoch_time = time.time() - start_time
    scheduler.step()
    
    print(f"Epoch {epoch+1}/{epochs} | Time: {epoch_time:.0f}s | Loss: {running_loss/len(trainloader):.4f} | Training Accuracy: {train_acc:.1f}% | Validation Accuracy: {val_acc:.1f}%")

total_time = time.time() - total_start
print(f"\nTotal training time: {total_time/60:.1f} minutes")

model.eval()
train_correct = 0
train_total = 0
with torch.no_grad():
    for images, labels in trainloader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        train_total += labels.size(0)
        train_correct += (predicted == labels).sum().item()
print(f"Final Training Accuracy: {100 * train_correct / train_total:.1f}%")

val_correct = 0
val_total = 0
with torch.no_grad():
    for images, labels in valloader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        val_total += labels.size(0)
        val_correct += (predicted == labels).sum().item()
print(f"Final Validation Accuracy: {100 * val_correct / val_total:.1f}%")