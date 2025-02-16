import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset
from torchvision.models import efficientnet_b0
import time
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from PIL import Image  
import gdown
import zipfile
import os

class CustomDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.dataframe = dataframe
        self.transform = transform
        self.classes = sorted(dataframe['class'].unique())
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        img_path = self.dataframe.iloc[idx, 0]
        class_name = self.dataframe.iloc[idx, 1]
        label = self.class_to_idx[class_name]
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


class Model(nn.Module):
    def __init__(self, num_classes):
        super(Model, self).__init__()
        self.efficientnet = efficientnet_b0(weights='IMAGENET1K_V1')
        
        for param in self.efficientnet.parameters():
            param.requires_grad = True
        
        self.efficientnet.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(1280, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.efficientnet(x)


def create_dataframe(data_dir):
    data = []
    for class_name in os.listdir(data_dir):
        class_path = os.path.join(data_dir, class_name)
        if os.path.isdir(class_path):
            for img_name in os.listdir(class_path):
                img_path = os.path.join(class_path, img_name)
                data.append([img_path, class_name])
    return pd.DataFrame(data, columns=['path', 'class'])

def train_model(data_dir):
    # Set up data transformations
    transform = transforms.Compose([
        transforms.Resize((256, 256)),

        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Create DataFrame
    df = create_dataframe(data_dir)

    # Split dataset into train and validation sets
    train_df, val_df = train_test_split(df, test_size=0.2, stratify=df['class'], random_state=42)

    # Create datasets
    train_dataset = CustomDataset(train_df, transform=transform)
    val_dataset = CustomDataset(val_df, transform=transform)

    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)
    
    # Initialize custom model
    num_classes = len(train_dataset.classes)
    model = Model(num_classes)
    
    # Training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.1, patience=2)
    
    # Training loop
    num_epochs = 15
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    best_val_accuracy = 0.0
    

        
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        start_time = time.time()
        
        for i, (images, labels) in enumerate(train_loader):
            images = images.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            if i % 100 == 99:
                print(f'Epoch [{epoch+1}/{num_epochs}], Step [{i+1}/{len(train_loader)}], '
                      f'Loss: {running_loss/100:.4f}, Acc: {100.*correct/total:.2f}%')
                running_loss = 0.0
        
        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        val_loss = 0.0
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
            if i % 100 == 99:
                print(f'Epoch [{epoch+1}/{num_epochs}], Step [{i+1}/{len(train_loader)}], '
                      f'Loss: {running_loss/100:.4f}, Acc: {100.*correct/total:.2f}%')
                running_loss = 0.0    
        
        val_accuracy = 100. * val_correct / val_total
        val_loss = val_loss / len(val_loader)
        print(f'Validation Accuracy: {val_accuracy:.2f}%, Validation Loss: {val_loss:.4f}')
        
        # Save the best model
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            torch.save(model.state_dict(), '../../weights/best_movie_genre_model.pth')
        
        scheduler.step(val_accuracy)
        
        end_time = time.time()
        print(f'Epoch {epoch+1} completed in {end_time - start_time:.2f} seconds')
    
    print(f'Best validation accuracy: {best_val_accuracy:.2f}%')
    print('Finished Training')

if __name__ == '__main__':
    # Dataset Paths
    DATA_DIR = "../../data/MovieGenre"
    ZIP_PATH = "../../data/MovieGenre.zip"
    FILE_ID = "1-1OSGlN2EOqyZuehBgpgI8FNOtK-caYf"

    # Download dataset if not already present
    if not os.path.exists(DATA_DIR):
        if not os.path.exists(ZIP_PATH):
            print("Downloading dataset...")
            gdown.download(f"https://drive.google.com/uc?id={FILE_ID}", ZIP_PATH, quiet=False)
        
        # Extract dataset
        print("Extracting dataset...")
        with zipfile.ZipFile(ZIP_PATH, 'r') as zip_ref:
            zip_ref.extractall(DATA_DIR)
        print("Dataset extracted successfully!")
    
    train_model(data_dir = '../../data/MovieGenre/content/sorted_movie_posters_paligema')
