from flask import Blueprint, request, jsonify
import numpy as np
from annoy import AnnoyIndex
from transformers import DistilBertTokenizer, DistilBertModel
import torch
import pickle
import pandas as pd

bp = Blueprint('plot_recommendation', __name__)

# Global variables
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
index_to_id = None
tfidf_vectorizer = None
df = None
tokenizer = None
model = None
tfidf_index = None
distilbert_index = None

def load_data():
    global index_to_id, tfidf_vectorizer, df, tokenizer, model, tfidf_index, distilbert_index
    
    # Load necessary data and models
    with open('./asset/index_to_id.pkl', 'rb') as f:
        index_to_id = pickle.load(f)
    
    with open('./asset/tfidf_vectorizer.pkl', 'rb') as f:
        tfidf_vectorizer = pickle.load(f)
    
    # Load the CSV file
    df = pd.read_csv('./asset/movies_metadata.csv', low_memory=False)
    df['id'] = df['id'].astype('str')  # Ensure IDs are strings
    
    tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
    model = DistilBertModel.from_pretrained('distilbert-base-uncased').to(device)
    
    # Load Annoy indices
    tfidf_index = AnnoyIndex(768, 'angular')
    tfidf_index.load('./asset/tfidf_embeddings.ann')
    
    distilbert_index = AnnoyIndex(768, 'angular')
    distilbert_index.load('./asset/distilbert_embeddings.ann')

def get_similar_movies(input_description, n=5, method='distilbert'):
    # Generate embedding for input description
    if method == 'distilbert':
        inputs = tokenizer(input_description, return_tensors="pt", truncation=True, padding=True, max_length=512).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy()[0]
        index = distilbert_index
    else:  # tfidf
        embedding = tfidf_vectorizer.transform([input_description]).toarray()[0]
        index = tfidf_index
    
    # Find similar movies
    similar_indices = index.get_nns_by_vector(embedding, n)
    
    # Get movie IDs
    similar_movie_ids = [index_to_id[i] for i in similar_indices]
    
    # Get movie details from the CSV
    similar_movies = df[df['id'].isin(similar_movie_ids)][['id', 'title', 'overview']]
    
    # Sort the results to match the order of similarity
    similar_movies['sort_order'] = similar_movies['id'].map({id: i for i, id in enumerate(similar_movie_ids)})
    similar_movies = similar_movies.sort_values('sort_order').drop('sort_order', axis=1)
    
    return similar_movies.to_dict('records')

@bp.route('/tfidf', methods=['POST'])
def recommend_tfidf():
    if not request.json or 'plot' not in request.json:
        return jsonify({'error': 'No plot description provided'}), 400
    
    plot_description = request.json['plot']
    try:
        similar_movies = get_similar_movies(plot_description, method='tfidf')
        return jsonify({'recommendations': similar_movies})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@bp.route('/distilbert', methods=['POST'])
def recommend_distilbert():
    if not request.json or 'plot' not in request.json:
        return jsonify({'error': 'No plot description provided'}), 400
    
    plot_description = request.json['plot']
    try:
        similar_movies = get_similar_movies(plot_description, method='distilbert')
        return jsonify({'recommendations': similar_movies})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# Call this function when initializing your Flask app
def initialize():
    load_data()
