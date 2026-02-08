# SMS Spam Detection using Machine Learning

This project implements a robust machine learning pipeline to classify SMS messages as **Spam** or **Ham**. It features data preprocessing, class imbalance handling, baseline and improved models, and model explainability using LIME.

## Features

- **Data Preprocessing**: Text cleaning (lowercase, removal of special chars/digits), tokenization, stopword removal, and lemmatization.
- **Class Imbalance Handling**: Uses Random Oversampling on the training data to ensure balanced classes.
- **Models**:
    - **Baseline**: Naive Bayes with TF-IDF vectorization.
    - **Improved**: Support Vector Machine (SVM) with linear kernel and TF-IDF (ngrams=1,2).
- **Explainability**: Integration with LIME (Local Interpretable Model-agnostic Explanations) to explain individual predictions.
- **Evaluation**: Comprehensive metrics including Accuracy, Precision, Recall, F1-Score, Confusion Matrix, and ROC-AUC.

## Project Structure

```
├── main.py                 # Main orchestration script
├── requirements.txt        # Python dependencies
├── src/
│   ├── data_loader.py      # Data downloading and loading
│   ├── preprocessing.py    # Text cleaning and balancing
│   ├── models.py           # Model definitions (Baseline & Improved)
│   ├── evaluation.py       # Evaluation metrics and plotting
│   └── explainability.py   # LIME explanation logic
└── data/                   # Dataset directory (auto-downloaded)
```

## Setup & Installation

1.  **Clone the repository**:
    ```bash
    git clone <repo-url>
    cd Spamorham
    ```

2.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

### Run the Pipeline
To run the full pipeline (data loading, training, evaluation, and sample explanation):
```bash
python3 main.py
```

### Interactive Prediction
To interactively test messages:
```bash
python3 main.py --interactive
```
Example interaction:
```
> Win a free iPhone now! Call 555-1234.
Prediction: SPAM (Confidence: 0.98)
[LIME Explanation Plot will appear]
```

## Results
The pipeline outputs classification reports for both models. Typically, the SVM model captures more subtle patterns due to ngram features and the robust nature of SVMs in high-dimensional text data.
