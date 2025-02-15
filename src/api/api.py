from flask import Flask, request, jsonify
import torch
import torchvision.transforms as transforms
from PIL import Image
import io
import os
from train_genre_classifier import Model  

app = Flask(__name__)

# Load model
model = None
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
class_names = None
MAX_BATCH_SIZE = 32

def get_class_names(root_dir):
    return sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])

def load_model():
    global model, class_names
    
    class_names = [
        'action', 
        'animation', 
        'comedy', 
        'documentary', 
        'drama', 
        'fantasy', 
        'horror', 
        'romance', 
        'science_fiction', 
        'thriller'
    ]
    
    num_classes = len(class_names)
    
    model = Model(num_classes)
    model.load_state_dict(torch.load('best_movie_genre_model.pth', map_location=device))
    model.to(device)
    model.eval()


@app.route('/predict', methods=['POST'])
def predict():
    # Check if files are uploaded
    if 'images' not in request.files:
        return jsonify({'error': 'No images uploaded'}), 400
    
    uploaded_files = request.files.getlist('images')
    
    if not uploaded_files:
        return jsonify({'error': 'No images selected'}), 400
    
    try:
        # Transform for images
        transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Process images in batches
        all_predictions = []
        
        # Split files into batches of MAX_BATCH_SIZE
        for i in range(0, len(uploaded_files), MAX_BATCH_SIZE):
            batch_files = uploaded_files[i:i+MAX_BATCH_SIZE]
            
            # Process batch
            image_tensors = []
            filenames = []
            
            for image_file in batch_files:
                # Open and process image
                image = Image.open(image_file).convert('RGB')
                image_tensor = transform(image)
                image_tensors.append(image_tensor)
                filenames.append(image_file.filename)
            
            # Stack tensors into a single batch
            batch_tensor = torch.stack(image_tensors).to(device)
            
            # Make prediction on the batch
            with torch.no_grad():
                outputs = model(batch_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                top_probs, top_catids = torch.topk(probabilities, 3, dim=1)
            
            # Process predictions for this batch
            for j in range(len(filenames)):
                top_predictions = [
                    {
                        "genre": class_names[catid.item()],
                        "probability": prob.item()
                    }
                    for prob, catid in zip(top_probs[j], top_catids[j])
                ]
                
                all_predictions.append({
                    "filename": filenames[j],
                    "predictions": top_predictions
                })
        
        return jsonify({'predictions': all_predictions})
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    load_model()
    app.run(host='0.0.0.0', port=5000)
