import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
from torchvision.models import efficientnet_b0
from PIL import Image
from sklearn.model_selection import train_test_split
import gdown
import zipfile
import os

# Create DataFrame from image dataset
def create_dataframe(data_dir):
    data = []
    valid_extensions = {".jpg", ".jpeg", ".png"}
    for class_name in os.listdir(data_dir):
        class_path = os.path.join(data_dir, class_name)
        if os.path.isdir(class_path):
            for img_name in os.listdir(class_path):
                img_path = os.path.join(class_path, img_name)
                if os.path.isfile(img_path) and os.path.splitext(img_name)[1].lower() in valid_extensions:
                    data.append([img_path, class_name])
    return pd.DataFrame(data, columns=['path', 'class'])

# Custom dataset class for handling images
class CustomDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.dataframe = dataframe
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        img_path = self.dataframe.iloc[idx, 0]
        label = 0  # Normal (in-distribution)
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            return self.__getitem__((idx + 1) % len(self))
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.float)

# Define OOD detection model based on EfficientNet
class OODDetector(nn.Module):
    def __init__(self):
        super(OODDetector, self).__init__()
        self.efficientnet = efficientnet_b0(weights='IMAGENET1K_V1')
        for param in self.efficientnet.parameters():
            param.requires_grad = True
        self.efficientnet.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(1280, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 1)
        )
    def forward(self, x):
        return self.efficientnet(x)

# Train the model using the Poster dataset and CIFAR-10 for evaluation
def train_model(data_dir, num_epochs=2, batch_size=32, save_path="../../asset/ood_detector.pth"):
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    df_poster = create_dataframe(data_dir)
    train_df, val_df = train_test_split(df_poster, test_size=0.2, random_state=42)
    train_dataset = CustomDataset(train_df, transform=transform)
    val_dataset = CustomDataset(val_df, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = OODDetector().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    
    best_val_loss = float('inf')
    
    # Training loop
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        
        for images, _ in train_loader:
            images = images.to(device)
            labels = torch.zeros((images.shape[0], 1), device=device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        
        # Evaluation loop
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, _ in val_loader:
                images = images.to(device)
                labels = torch.zeros((images.shape[0], 1), device=device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        
        # Save the best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_path)
    
    # Compute threshold for OOD detection
    model.eval()
    poster_train_scores = []
    with torch.no_grad():
        for images, _ in train_loader:
            images = images.to(device)
            scores = model(images).squeeze().cpu().numpy()
            poster_train_scores.extend(scores)
    
    global threshold
    threshold = np.percentile(poster_train_scores, 90)
    return threshold

if __name__ == "__main__":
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
    
    threshold = train_model(data_dir = '../../data/MovieGenre/content/sorted_movie_posters_paligema')
    threshold = -7.048 # Use a pre-obtained result to support API running