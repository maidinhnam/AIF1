import os
import sys
import gdown
import zipfile
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import datasets
from torch.utils.data import DataLoader
import pandas as pd
from annoy import AnnoyIndex

# Ensure correct module path
sys.path.append(os.path.abspath(os.path.join(os.getcwd(), '..', '..')))
from src.training.train_genre_classifier import Model

# Dataset Paths
DATA_DIR = "data/MLP-20M"
ZIP_PATH = "data/MLP-20M.zip"
FILE_ID = "1b_0mqJxwEzOWvjB1PfPl0FCZPjbxpW8B"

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

# Model config
NUM_CLASSES = 10
model = Model(NUM_CLASSES)

WEIGHTS_PATH = "weights/best_movie_genre_model.pth"
if os.path.exists(WEIGHTS_PATH):
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=torch.device("cpu")))
else:
    raise FileNotFoundError(f"Model weights not found at {WEIGHTS_PATH}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

# Dataset class to return image paths
class ImageAndPathsDataset(datasets.ImageFolder):
    def __getitem__(self, index):
        img, _ = super().__getitem__(index)
        path = self.imgs[index][0]
        return img, path

# Transform settings
normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    normalize
])

dataset = ImageAndPathsDataset(DATA_DIR, transform)
dataloader = DataLoader(dataset, batch_size=128, num_workers=2, shuffle=False, pin_memory=True)

# Feature extraction
features_list = []
paths_list = []

with torch.no_grad():
    for x, paths in dataloader:
        x = x.to(device)
        embeddings = model(x)
        features_list.extend(embeddings.cpu().numpy())  # Ensure conversion inside no_grad block
        paths_list.extend(paths)

# Store embeddings in a DataFrame
df = pd.DataFrame({'features': features_list, 'path': paths_list})
print(df.head())

# Annoy Index Setup
dim = model.fc.out_features  # Ensure correct embedding size
annoy_index = AnnoyIndex(dim, 'angular')

for i, embedding in enumerate(features_list):
    annoy_index.add_item(i, embedding)

annoy_index.build(50)
annoy_index.save('annoy_poster_50.ann')

print("Annoy index saved successfully.")