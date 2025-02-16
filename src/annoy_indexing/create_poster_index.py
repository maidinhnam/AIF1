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
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from training.train_genre_classifier import Model


# Global Variables
DATA_DIR = "../../data/MLP-20M"
ZIP_PATH = "../../data/MLP-20M.zip"
FILE_ID = "1b_0mqJxwEzOWvjB1PfPl0FCZPjbxpW8B"
WEIGHTS_PATH = "../../asset/best_movie_genre_model.pth"
NUM_CLASSES = 10
BATCH_SIZE = 128
NUM_WORKERS = 2
ANN_INDEX_PATH = "../../asset/annoy_poster.ann"
FEATURES_CSV_PATH = "../../asset/features_dataset.csv"

def download_and_extract():
    if not os.path.exists(DATA_DIR):
        if not os.path.exists(ZIP_PATH):
            print("Downloading dataset...")
            gdown.download(f"https://drive.google.com/uc?id={FILE_ID}", ZIP_PATH, quiet=False)
        
        print("Extracting dataset...")
        with zipfile.ZipFile(ZIP_PATH, 'r') as zip_ref:
            zip_ref.extractall(DATA_DIR)
        print("Dataset extracted successfully!")

def load_model():
    model = Model(NUM_CLASSES)
    if os.path.exists(WEIGHTS_PATH):
        model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=torch.device("cpu")))
    else:
        raise FileNotFoundError(f"Model weights not found at {WEIGHTS_PATH}")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return model, device

def extract_features(model, device):
    class ImageAndPathsDataset(datasets.ImageFolder):
        def __getitem__(self, index):
            img, _ = super().__getitem__(index)
            path = self.imgs[index][0]
            return img, path

    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        normalize
    ])

    dataset = ImageAndPathsDataset(DATA_DIR, transform)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, shuffle=False, pin_memory=True)

    features_list = []
    paths_list = []
    with torch.no_grad():
        for x, paths in dataloader:
            x = x.to(device)
            embeddings = model(x)
            features_list.extend(embeddings.cpu().numpy())
            paths_list.extend(paths)

    df = pd.DataFrame({'features': features_list, 'path': paths_list})
    df.to_csv(FEATURES_CSV_PATH, index=False)
    print(f"Features saved to {FEATURES_CSV_PATH}")
    return features_list

def build_annoy_index(features_list, model):
    dim = model.fc.out_features  
    annoy_index = AnnoyIndex(dim, 'angular')
    
    for i, embedding in enumerate(features_list):
        annoy_index.add_item(i, embedding)

    annoy_index.build(10)
    annoy_index.save(ANN_INDEX_PATH)
    print(f"Annoy index saved to {ANN_INDEX_PATH}")

if __name__ == "__main__":
    download_and_extract()
    model, device = load_model()
    features_list = extract_features(model, device)
    build_annoy_index(features_list, model)