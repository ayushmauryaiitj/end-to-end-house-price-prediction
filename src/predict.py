import joblib
import numpy as np


class PredictPipeline:

    def __init__(self):
        self.model = joblib.load("artifacts/model.pkl")

    def predict(self, features):
        features = np.array(features).reshape(1, -1)
        prediction = self.model.predict(features)
        return prediction[0]