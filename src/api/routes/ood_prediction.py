from flask import Blueprint, request, jsonify
import torch
import torchvision.transforms as transforms
import numpy as np
from PIL import Image
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from training.train_ood import OODDetector, threshold

bp = Blueprint('ood_prediction', __name__)

# Global variables
model = None
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MAX_BATCH_SIZE = 32

def load_model():
    """
    Loads the OOD detection model and uses the precomputed threshold.
    """
    global model
    model = OODDetector().to(device)
    model.load_state_dict(torch.load('./asset/ood_detector.pth', map_location=device))
    model.eval()

@bp.route('/', methods=['POST'], strict_slashes=False)
def predict():
    """
    API endpoint for OOD prediction.
    Uses the precomputed threshold from training.train_ood.
    """
    if 'images' not in request.files:
        return jsonify({'error': 'No images uploaded'}), 400

    uploaded_files = request.files.getlist('images')
    if not uploaded_files:
        return jsonify({'error': 'No images selected'}), 400

    try:
        # Define preprocessing transformations
        transform = transforms.Compose([
            transforms.Resize((256, 256)),  # Resize to a fixed size
            transforms.ToTensor(),  # Convert to tensor
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # Normalize
        ])

        all_predictions = []

        # Process images in batches
        for i in range(0, len(uploaded_files), MAX_BATCH_SIZE):
            batch_files = uploaded_files[i:i+MAX_BATCH_SIZE]
            
            image_tensors = []
            filenames = []
            for image_file in batch_files:
                image = Image.open(image_file).convert('RGB')  # Convert to RGB format
                image_tensor = transform(image)  # Apply transformations
                image_tensors.append(image_tensor)
                filenames.append(image_file.filename)

            # Stack images into a batch tensor and move to device
            batch_tensor = torch.stack(image_tensors).to(device)

            with torch.no_grad():
                scores = model(batch_tensor).squeeze().cpu().numpy()  # Get OOD scores
                ood_labels = (scores > threshold).astype(int).tolist()  # Apply precomputed threshold

            # Store predictions
            for j in range(len(filenames)):
                all_predictions.append({
                    "filename": filenames[j],
                    "ood": ood_labels[j],  # 0 = In-distribution, 1 = OOD
                    "ood_score": float(scores[j])  # Include score for reference
                })

        return jsonify({'predictions': all_predictions})

    except Exception as e:
        return jsonify({'error': str(e)}), 500