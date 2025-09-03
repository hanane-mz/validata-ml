import unittest
from src.models.modeL import Model # type: ignore

class TestModel(unittest.TestCase):
    def setUp(self):
        self.model = Model()
        self.model.load_model('src\models')  # Update with actual model path

    def test_model_loading(self):
        self.assertIsNotNone(self.model.model, "Model should be loaded successfully.")

    def test_prediction(self):
        sample_input = [1, 2, 3, 4]  # Replace with appropriate input features
        prediction = self.model.predict(sample_input)
        self.assertIn(prediction, [0, 1], "Prediction should be binary (0 or 1).")

if __name__ == '__main__':
    unittest.main()