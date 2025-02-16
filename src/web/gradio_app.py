import gradio as gr
import requests
import os
import json

API_URL = os.getenv('API_URL', 'http://localhost:5000')

def predict_genres(files):
    # Check if user has uploaded files
    if not files or len(files) == 0:
        return [], "", "⚠️ Please upload at least one image file (jpg, jpeg, png, bmp, gif)"

    # Check file formats
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif'}
    image_paths = []
    for file in files:
        if file and os.path.exists(file):
            # Check file extension
            file_ext = os.path.splitext(file)[1].lower()
            if file_ext in valid_extensions:
                image_paths.append(file)

    # If no valid files
    if not image_paths:
        return [], "", "⚠️ Invalid file type. Please upload image files (jpg, jpeg, png, bmp, gif)"

    # Prepare files for upload
    multipart_files = []
    for file in image_paths:
        multipart_files.append(('images', (os.path.basename(file), open(file, 'rb'), 'image/jpeg')))

    try:
        # Send all files in one request
        response = requests.post(f'{API_URL}/poster_predict', files=multipart_files)

        # Check response
        if response.status_code == 200:
            result = response.json()
            # Store detailed results
            detailed_results = {}
            valid_image_paths = []  # Only store paths for valid posters

            for prediction in result.get('predictions', []):
                filename = prediction['filename']
                is_poster = prediction.get('is_poster', False)
                
                if is_poster:
                    # Process genre predictions for valid posters
                    top_prediction = max(prediction['genre_predictions'], 
                                      key=lambda x: x['probability'])
                    detailed_results[filename] = {
                        'is_poster': True,
                        'top_genre': top_prediction['genre'].capitalize(),
                        'probability': top_prediction['probability'],
                        'all_predictions': prediction['genre_predictions']
                    }
                else:
                    # Store information for non-poster images
                    detailed_results[filename] = {
                        'is_poster': False,
                        'ood_score': prediction.get('ood_score', 0)
                    }

                # Add path to valid images list
                for path in image_paths:
                    if os.path.basename(path) == filename:
                        valid_image_paths.append(path)
                        break

            # Convert dictionary to JSON string for storage
            detailed_results_str = json.dumps(detailed_results)
            return valid_image_paths, detailed_results_str, "Click on an image to see its analysis"
        else:
            return [], "", f"❌ API Error: {response.status_code}"

    except requests.RequestException as e:
        return [], "", f"❌ Network Error: {str(e)}"
    except Exception as e:
        return [], "", f"❌ Unexpected Error: {str(e)}"
    finally:
        # Close all file handles
        for _, (_, file, _) in multipart_files:
            file.close()

def get_image_details(detailed_results_str, filename):
    try:
        detailed_results = json.loads(detailed_results_str)
        result = detailed_results.get(filename, {})
        
        if result:
            detail_text = f"📁 Filename: {filename}\n"
            
            if result.get('is_poster', False):
                # Format detailed information for movie posters
                detail_text += f"✅ Image Type: Movie Poster\n"
                detail_text += f"🎬 Top Genre: {result.get('top_genre', 'N/A')}\n"
                detail_text += f"📊 Probability: {result.get('probability', 0):.2%}"
            else:
                # Format information for non-poster images
                detail_text += f"❌ Not a Movie Poster\n"
                detail_text += f"📊 OOD Score: {result.get('ood_score', 0):.3f}"
            
            return detail_text
        return "Unable to identify image information"
    except Exception as e:
        return f"Error processing image details: {str(e)}"

# Rest of the code remains the same
def recommend_movies(plot, method):
    if not method:
        return "⚠️ Please select a recommendation method first."
    try:
        response = requests.post(f'{API_URL}/plot_recommend/{method}', json={'plot': plot})
        if response.status_code == 200:
            recommendations = response.json().get('recommendations', [])
            result = ""
            for i, movie in enumerate(recommendations, 1):
                result += f"{i}. {movie['title']}\n"
                result += f" Overview: {movie['overview']}\n\n"
            return result
        else:
            return f"❌ API Error: {response.status_code}"
    except requests.RequestException as e:
        return f"❌ Network Error: {str(e)}"
    except Exception as e:
        return f"❌ Unexpected Error: {str(e)}"

def recommend_posters(file):
    # Check if user has uploaded a file
    if not file:
        return None, "⚠️ Please upload an image file (jpg, jpeg, png, bmp, gif)"

    # Check file format
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif'}
    file_ext = os.path.splitext(file)[1].lower()
    if file_ext not in valid_extensions:
        return None, "⚠️ Invalid file type. Please upload an image file (jpg, jpeg, png, bmp, gif)"

    try:
        # Prepare file for upload
        with open(file, 'rb') as f:
            file_content = f.read()
        files = {'poster': (os.path.basename(file), file_content, 'image/jpeg')}
        
        # Send request to API
        response = requests.post(f'{API_URL}/poster_recommend', files=files)
        
        # Check response
        if response.status_code == 200:
            result = response.json()
            recommended_movies = result.get('recommended_movies', [])
            return recommended_movies, "Here are the 5 most similar movie posters"
        else:
            return None, f"❌ API Error: {response.status_code}"
    except IOError as e:
        return None, f"❌ File Error: {str(e)}"
    except requests.RequestException as e:
        return None, f"❌ Network Error: {str(e)}"
    except Exception as e:
        return None, f"❌ Unexpected Error: {str(e)}"

# Create interface with Blocks
with gr.Blocks() as interface:
    gr.Markdown("# Movie Analysis Tool")
    
    with gr.Tab("Genre Prediction"):
        with gr.Row():
            with gr.Column(scale=1):
                input_files = gr.File(
                    file_count="multiple",
                    type="filepath",
                    label="Upload Images",
                    file_types=['image']
                )
                predict_btn = gr.Button("Predict Genres")
            with gr.Column(scale=2):
                gallery = gr.Gallery(label="Uploaded Images", columns=3, rows=2, height="auto")
                detail_box = gr.Textbox(
                    label="Prediction Result",
                    lines=3,
                    value="Upload images and click 'Predict Genres' to start"
                )
        detailed_results_str = gr.Textbox(visible=False)

    with gr.Tab("Poster Recommendation"):
        with gr.Row():
            with gr.Column(scale=1):
                poster_input = gr.Image(type="filepath", label="Upload Movie Poster")
                recommend_poster_btn = gr.Button("Get Similar Posters")
            with gr.Column(scale=2):
                poster_gallery = gr.Gallery(label="Similar Movie Posters", columns=5, rows=1, height="auto")
                poster_output = gr.Textbox(label="Recommendation Result")

    with gr.Tab("Plot Recommendation"):
        recommendation_method = gr.Radio(["tfidf", "distilbert"], label="Select Recommendation Method")
        plot_input = gr.Textbox(label="Enter Movie Plot", lines=5)
        recommend_btn = gr.Button("Get Recommendations")
        recommendation_output = gr.Textbox(label="Recommended Movies", lines=10)

    # Connect components
    predict_btn.click(
        fn=predict_genres,
        inputs=input_files,
        outputs=[gallery, detailed_results_str, detail_box]
    )

    recommend_btn.click(
        fn=recommend_movies,
        inputs=[plot_input, recommendation_method],
        outputs=recommendation_output
    )

    recommend_poster_btn.click(
        fn=recommend_posters,
        inputs=poster_input,
        outputs=[poster_gallery, poster_output]
    )

    # Image click event (for genre prediction)
    def on_image_select(evt: gr.SelectData, detailed_results_str):
        try:
            filename = evt.value['image']['orig_name']
            return get_image_details(detailed_results_str, filename)
        except Exception as e:
            return f"Error processing image: {str(e)}"

    gallery.select(
        fn=on_image_select,
        inputs=[detailed_results_str],
        outputs=detail_box
    )

# Configuration and launch
if __name__ == "__main__":
    interface.launch(
        server_name="0.0.0.0",
        server_port=7860
    )