import torch
import pandas as pd
from annoy import AnnoyIndex

from src.training import Model

# Model config
NUM_CLASSES = 10 # Adjust based on your dataset
model = Model(NUM_CLASSES)
model.load_state_dict(torch.load('weights/best_movie_genre_model.pth', map_location=torch.device('cpu')))
model.eval()

# Load the annoy database
dim = 576
annoy_index = AnnoyIndex(dim, "angular")
annoy_index.load('data/rec_imdb.ann')

# Métadonnées des films
movies_metadata = pd.read_csv('data/movies_metadata.csv', low_memory=False)