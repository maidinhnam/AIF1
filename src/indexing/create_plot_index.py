import pandas as pd
from transformers import DistilBertModel, DistilBertTokenizer
import torch
from annoy import AnnoyIndex
import numpy as np
from tqdm import tqdm
from sklearn.feature_extraction.text import TfidfVectorizer
import nltk
from nltk.corpus import stopwords
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import pickle
import gdown

# Download stopwords
nltk.download('stopwords')
stop_words = list(stopwords.words('english'))

# Check and use GPU if available for faster processing
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Initialize DistilBERT model and tokenizer
tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
model = DistilBertModel.from_pretrained('distilbert-base-uncased').to(device)

# Load and prepare the movie dataset
# Download file from Google Drive
url = 'https://drive.google.com/uc?export=download&id=10fgigTnZBVxGT0OizI-VgDriyS3718pi'
output = 'movies_metadata.csv'
gdown.download(url, output, quiet=False)

# Read CSV file
df = pd.read_csv('movies_metadata.csv')
df['id'] = df['id'].astype('str')  # Ensure IDs are strings
df = df.dropna(subset=['overview', 'id'])  # Remove rows with missing overviews or IDs
df = df[df['overview'].str.split().str.len() > 10]
texts = df['overview'].tolist()
ids = df['id'].tolist()

# Function to generate DistilBERT embeddings
def get_distilbert_embeddings(texts, batch_size=64):
    embeddings = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Processing DistilBERT batches"):
        # Process texts in batches
        batch_texts = texts[i:i + batch_size]
        # Tokenize and encode texts
        encoded = tokenizer(batch_texts,
                          padding=True,
                          truncation=True,
                          max_length=512,
                          return_tensors='pt').to(device)
        # Generate embeddings without gradient computation
        with torch.no_grad():
            outputs = model(**encoded)
            batch_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
            embeddings.extend(batch_embeddings)
    return np.array(embeddings)

# Generate DistilBERT embeddings for all movie overviews
distilbert_embeddings = get_distilbert_embeddings(texts)

# Generate TF-IDF embeddings
tfidf_vectorizer = TfidfVectorizer(max_features=768, stop_words=stop_words)
tfidf_embeddings = tfidf_vectorizer.fit_transform(texts).toarray()

# Create and populate Annoy indices
embedding_size = 768  # Dimension size for both embedding types
distilbert_index = AnnoyIndex(embedding_size, 'angular')
tfidf_index = AnnoyIndex(embedding_size, 'angular')

# Add vectors to both indices
for i, (distilbert_emb, tfidf_emb) in enumerate(tqdm(zip(distilbert_embeddings, tfidf_embeddings), desc="Adding to Annoy indices")):
    movie_id = ids[i]
    distilbert_index.add_item(i, distilbert_emb)
    tfidf_index.add_item(i, tfidf_emb)

# Build the indices for efficient searching
print("Building Annoy indices...")
distilbert_index.build(10)  # Number of trees = 10
tfidf_index.build(10)

# Save the indices for later use
distilbert_index.save('distilbert_embeddings.ann')
tfidf_index.save('tfidf_embeddings.ann')

# Save index to movie ID mapping
index_to_id = {i: id for i, id in enumerate(ids)}
with open('index_to_id.pkl', 'wb') as f:
    pickle.dump(index_to_id, f)

# Save the TF-IDF vectorizer for future use
with open('tfidf_vectorizer.pkl', 'wb') as f:
    pickle.dump(tfidf_vectorizer, f)

print("Successfully saved indices and mapping!")

# Generate and display WordCloud visualization
corpus = ' '.join(texts)
wordcloud = WordCloud(background_color='black', stopwords=stop_words, max_words=50).generate(corpus)
plt.figure(figsize=(10, 5))
plt.imshow(wordcloud)
plt.axis("off")
plt.show()
