# IMDb Sentiment Classifier

## Project Overview
This project is a simple sentiment classifier for IMDb movie reviews. It uses a machine learning pipeline (TF-IDF + Logistic Regression) to predict whether a given English review is positive or negative. The project provides a web demo built with Gradio for interactive predictions.

## Features
- Uses the IMDb dataset from Hugging Face Datasets
- Text preprocessing with TF-IDF
- Sentiment classification with Logistic Regression
- Model evaluation and confusion matrix visualization
- Interactive web demo for predictions

## Installation
1. Clone this repository:
   ```bash
   git clone <your-repo-url>
   cd 20250928_sentiment-classifier
   ```
2. (Optional) Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## How to Train the Model
Run the training script to download the IMDb dataset, train the model, and save the results:
```bash
python train.py
```
- The trained model will be saved to `models/sk_tfidf_lr.joblib`.
- The confusion matrix image will be saved to `artifacts/confusion_matrix.png`.

## How to Launch the Web Demo
Start the Gradio web app for interactive sentiment prediction:
```bash
python app.py
```
- The demo will be available at `http://127.0.0.1:7860` in your browser.

## Example Results
After training, you can use the web interface to input any English movie review and get the predicted sentiment (positive/negative) along with probability scores.

Confusion matrix example:
![Confusion Matrix](artifacts/confusion_matrix.png)

## File Structure
```
├── app.py                # Gradio web app for predictions
├── train.py              # Model training and evaluation script
├── requirements.txt      # Python dependencies
├── README.md             # Project documentation
├── models/
│   └── sk_tfidf_lr.joblib    # Saved trained model
├── artifacts/
│   └── confusion_matrix.png  # Confusion matrix image
```

## License
MIT

## Acknowledgements
- [Hugging Face Datasets](https://huggingface.co/docs/datasets)
- [Scikit-learn](https://scikit-learn.org/)
- [Gradio](https://gradio.app/)
