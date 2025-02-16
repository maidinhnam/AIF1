import os
import sys
import gdown
import torch
import torchvision.transforms as transforms
import pandas as pd
from annoy import AnnoyIndex
from flask import Flask, request, jsonify
from PIL import Image

sys.path.append(os.path.abspath(os.path.join(os.getcwd(), '..', '..')))
from src.training.train_genre_classifier import Model

# Download annoy database if not already present
ANNOY_DIR = "../../data/annoy_poster_50.ann"
FILE_ID = "1zBijVRFvrwCa9Bk6Em-EuK0znOo_ViPQ"
if not os.path.exists(ANNOY_DIR):
    gdown.download(f"https://drive.google.com/uc?id={FILE_ID}", ANNOY_DIR, quiet=False)

# Load annoy database    
NUM_CLASSES = 10
annoy_index = AnnoyIndex(NUM_CLASSES, 'angular')
annoy_index.load(ANNOY_DIR)    

# Download path df if not already present
DF_DIR = "../../data/features_dataset.csv"
FILE_ID = "1BVr3Zh4IdCqjz4ZaHmfipj2vhL0DyM5w"
if not os.path.exists(DF_DIR):
    gdown.download(f"https://drive.google.com/uc?id={FILE_ID}", DF_DIR, quiet=False)

# Load path database
df = pd.read_csv(DF_DIR)

# Model config
model = Model(NUM_CLASSES)

WEIGHTS_PATH = "../../weights/best_movie_genre_model.pth"
if os.path.exists(WEIGHTS_PATH):
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=torch.device("cpu")))
else:
    raise FileNotFoundError(f"Model weights not found at {WEIGHTS_PATH}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

# Transform settings
normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    normalize
])

# Initialize Flask app
app = Flask(__name__)

# Define route for poster-based movie recommendations
@app.route('/recommd_poster', methods=['POST'])
def recommd_poster():
    if 'poster' not in request.files:
        return jsonify({'error': 'No poster uploaded'}), 400

    image_file = request.files['poster']
    image = Image.open(image_file).convert('RGB')
    
    # Apply transformations
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    # Extract feature vector using the trained model
    with torch.no_grad():
        feature_vector = model(image_tensor).cpu().numpy().flatten()
    
    # Query Annoy index for the 5 most similar movies
    nearest_indices = annoy_index.get_nns_by_vector(feature_vector, 5)
    
    # Get corresponding movie paths
    recommended_movies = df.iloc[nearest_indices]['path'].tolist()
    
    return jsonify({'recommended_movies': recommended_movies})
