from flask import Blueprint, request, jsonify
import torch
import torchvision.transforms as transforms
from PIL import Image
import os
import sys
import pandas as pd
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from training.train_genre_classifier import Model
from annoy import AnnoyIndex

bp = Blueprint('recommd_poster', __name__)

# Global variables
model = None
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
df = None
annoy_index = None
NUM_CLASSES = 10

# Load model and data
def load_model():
    global model, df, annoy_index
    model = Model(NUM_CLASSES)
    model.load_state_dict(torch.load('./asset/best_movie_genre_model.pth', map_location=device))
    model.to(device)
    model.eval()
    
    df = pd.read_csv('./asset/features_dataset.csv')
    annoy_index = AnnoyIndex(NUM_CLASSES, 'angular')
    annoy_index.load('./asset//data/annoy_poster_50.ann')

@bp.route('/recommd_poster', methods=['POST'], strict_slashes=False)
def recommd_poster():
    if 'poster' not in request.files:
        return jsonify({'error': 'No poster uploaded'}), 400

    image_file = request.files['poster']
    image = Image.open(image_file).convert('RGB')
    
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        feature_vector = model(image_tensor).cpu().numpy().flatten()
    
    nearest_indices = annoy_index.get_nns_by_vector(feature_vector, 5)
    recommended_movies = df.iloc[nearest_indices]['path'].tolist()
    
    return jsonify({'recommended_movies': recommended_movies})
