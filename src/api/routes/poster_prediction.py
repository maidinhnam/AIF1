from flask import Blueprint, request, jsonify
import torch
import torchvision.transforms as transforms
from PIL import Image
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from training.train_genre_classifier import Model
from training.train_ood import OODDetector

bp = Blueprint('genre_prediction', __name__)

# Global variables
genre_model = None
ood_model = None
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
class_names = None
threshold = -7.048  # Fixed OOD detection threshold
MAX_BATCH_SIZE = 32

def load_model():
    """
    Loads both the OOD detection model and genre classification model
    """
    global genre_model, ood_model, class_names
    
    # Load genre classification model
    class_names = [
        'action', 'animation', 'comedy', 'documentary', 'drama',
        'fantasy', 'horror', 'romance', 'science_fiction', 'thriller'
    ]
    num_classes = len(class_names)
    genre_model = Model(num_classes)
    genre_model.load_state_dict(torch.load('./asset/best_movie_genre_model.pth', map_location=device))
    genre_model.to(device)
    genre_model.eval()
    
    # Load OOD detection model
    ood_model = OODDetector().to(device)
    ood_model.load_state_dict(torch.load('./asset/ood_detector.pth', map_location=device))
    ood_model.eval()

def process_images(image_files):
    """
    Helper function to process images and make predictions
    """
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    image_tensors = []
    filenames = []
    
    for image_file in image_files:
        try:
            image = Image.open(image_file).convert('RGB')
            image_tensor = transform(image)
            image_tensors.append(image_tensor)
            filenames.append(image_file.filename)
        except Exception as e:
            return None, None, f"Error processing image {image_file.filename}: {str(e)}"
    
    if not image_tensors:
        return None, None, "No valid images to process"
        
    batch_tensor = torch.stack(image_tensors).to(device)
    return batch_tensor, filenames, None

@bp.route('/', methods=['POST'], strict_slashes=False)
def predict():
    """
    Combined API endpoint for poster detection and genre classification.
    First checks if image is a movie poster, then predicts genre if it is.
    """
    if 'images' not in request.files:
        return jsonify({'error': 'No images uploaded'}), 400
        
    uploaded_files = request.files.getlist('images')
    if not uploaded_files:
        return jsonify({'error': 'No images selected'}), 400
    
    try:
        all_predictions = []
        
        # Process images in batches
        for i in range(0, len(uploaded_files), MAX_BATCH_SIZE):
            batch_files = uploaded_files[i:i+MAX_BATCH_SIZE]
            
            # Process batch
            batch_tensor, filenames, error = process_images(batch_files)
            if error:
                return jsonify({'error': error}), 500
            
            with torch.no_grad():
                # Check if images are movie posters
                ood_scores = ood_model(batch_tensor).squeeze().cpu().numpy()
                
                # Handle single image case
                if len(batch_files) == 1:
                    ood_scores = [float(ood_scores)]
                else:
                    ood_scores = ood_scores.tolist()
                
                ood_labels = [1 if score > threshold else 0 for score in ood_scores]
                
                # Get genre predictions
                outputs = genre_model(batch_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                top_probs, top_catids = torch.topk(probabilities, 3, dim=1)
                
                # Process predictions for this batch
                for j in range(len(filenames)):
                    prediction = {
                        "filename": filenames[j],
                        "is_poster": ood_labels[j] == 0,
                        "ood_score": float(ood_scores[j])
                    }
                    
                    if ood_labels[j] == 0:
                        top_predictions = [
                            {
                                "genre": class_names[catid.item()],
                                "probability": prob.item()
                            }
                            for prob, catid in zip(top_probs[j], top_catids[j])
                        ]
                        prediction["genre_predictions"] = top_predictions
                        
                    all_predictions.append(prediction)
        
        return jsonify({'predictions': all_predictions})
        
    except Exception as e:
        return jsonify({'error': f"Unexpected error: {str(e)}"}), 500

# Initialize models
load_model()