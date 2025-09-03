# Flask Machine Learning App

This project is a Flask web application that serves a trained machine learning model. Users can input data through a web interface, and the application will return predictions based on the model.

## Project Structure

```
flask-ml-app
├── src
│   ├── app.py                # Entry point of the Flask application
│   ├── models
│   │   ├── __init__.py       # Marks the models directory as a package
│   │   └── model.py          # Contains the model loading and prediction logic
│   ├── static
│   │   ├── css
│   │   │   └── style.css      # CSS styles for the web application
│   │   └── js
│   │       └── main.js        # JavaScript for client-side functionality
│   └── templates
│       ├── base.html          # Base template for the web application
│       ├── index.html         # Main landing page with input form
│       └── result.html        # Displays prediction results
├── tests
│   └── test_model.py          # Unit tests for the model functions
├── requirements.txt            # Project dependencies
├── config.py                   # Configuration settings for the Flask app
└── README.md                   # Project documentation
```

## Setup Instructions

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd flask-ml-app
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**:
   ```bash
   python src/app.py
   ```

4. **Access the application**:
   Open your web browser and go to `http://127.0.0.1:5000`.

## Usage

- Navigate to the main page to input data for predictions.
- After submitting the form, the application will display the prediction results.

## License

This project is licensed under the MIT License.