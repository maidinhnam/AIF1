from flask import Flask
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from routes import poster_prediction, plot_recommendation, ood_prediction, poster_recommendation


app = Flask(__name__)


app.register_blueprint(poster_prediction.bp, url_prefix='/poster_predict')
app.register_blueprint(poster_recommendation.bp, url_prefix='/poster_recommend')
app.register_blueprint(plot_recommendation.bp, url_prefix='/plot_recommend')
#app.register_blueprint(ood_prediction.bp, url_prefix='/ood_predict')

def initialize_all():
    print("Initializing all components....")
    poster_prediction.load_model()
    poster_recommendation.load_model()
    plot_recommendation.initialize()
#    ood_prediction.initialize()
    print("All components initialized.")

if __name__ == '__main__':
    initialize_all()
    app.run(host='0.0.0.0', port=5000)
