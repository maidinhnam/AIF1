from flask import Flask
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
<<<<<<< HEAD
from routes import genre_prediction, plot_recommendation#, ood_prediction, poster_recommendation
=======
from routes import genre_prediction #, poster_recommendation, plot_recommendation, ood_prediction
>>>>>>> 28b36461ac5f7aaa58a8d4fe488e9afc1b6a2cfc

app = Flask(__name__)


app.register_blueprint(genre_prediction.bp, url_prefix='/genre_predict')
#app.register_blueprint(poster_recommendation.bp, url_prefix='/poster_recommend')
app.register_blueprint(plot_recommendation.bp, url_prefix='/plot_recommend')
#app.register_blueprint(ood_prediction.bp, url_prefix='/ood_predict')

def initialize_all():
    print("Initializing all components...")
    genre_prediction.load_model()
#    poster_recommendation.initialize()
    plot_recommendation.initialize()
#    ood_prediction.initialize()
    print("All components initialized.")

if __name__ == '__main__':
    initialize_all()
    app.run(host='0.0.0.0', port=5000)
