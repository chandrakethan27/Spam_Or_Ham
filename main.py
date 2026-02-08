import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from src.data_loader import load_data
from src.preprocessing import preprocess_data, balance_data
from src.models import BaselineModel, ImprovedModel
from src.evaluation import evaluate_model
from src.explainability import explain_prediction
import argparse
import sys

def main():
    parser = argparse.ArgumentParser(description="SMS Spam Detection Pipeline")
    parser.add_argument('--interactive', action='store_true', help='Run in interactive mode')
    args = parser.parse_args()

    # 1. Load Data
    print("Loading data...")
    df = load_data()
    if df is None:
        return

    # 2. Preprocess Data
    print("Preprocessing data...")
    df = preprocess_data(df, text_column='message')
    
    # Map labels to binary
    df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})
    
    # 3. Split Data
    X = df['clean_message'].values
    y = df['label_num'].values
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # 4. Handle Class Imbalance (on training set only)
    print("Balancing training data...")
    # Using RandomOverSampler on text data directly
    # Note: reshape needed for some samplers if using 1D array
    X_train_reshaped = X_train.reshape(-1, 1)
    # Actually RandomOverSampler works with array-like, but let's be safe.
    # However, for text, we probably want to keep it as list/array of strings.
    # imbalanced-learn expects 2D array typically.
    
    # Let's try simple manual oversampling for robustness if imblearn complains about string array
    # But let's try the library first with reshape
    try:
        X_train_bal, y_train_bal = balance_data(X_train_reshaped, y_train, method='oversample')
        X_train_bal = X_train_bal.flatten()
    except Exception as e:
        print(f"Standard balancing failed ({e}), falling back to manual balancing.")
        # Manual random oversampling
        spam_indices = np.where(y_train == 1)[0]
        ham_indices = np.where(y_train == 0)[0]
        
        # Upsample spam to match ham
        n_ham = len(ham_indices)
        spam_indices_upsampled = np.random.choice(spam_indices, size=n_ham, replace=True)
        
        indices = np.concatenate([ham_indices, spam_indices_upsampled])
        np.random.shuffle(indices)
        
        X_train_bal = X_train[indices]
        y_train_bal = y_train[indices]
        
    print(f"Training set size after balancing: {len(X_train_bal)}")
    
    # 5. Train Baseline Model
    print("\n--- Baseline Model (Naive Bayes) ---")
    baseline = BaselineModel()
    baseline.fit(X_train_bal, y_train_bal)
    evaluate_model(baseline, X_test, y_test, model_name="Baseline (NB)")
    
    # 6. Train Improved Model
    print("\n--- Improved Model (SVM) ---")
    improved = ImprovedModel(model_type='svm')
    improved.fit(X_train_bal, y_train_bal)
    evaluate_model(improved, X_test, y_test, model_name="Improved (SVM)")
    
    # 7. Explainability
    print("\n--- Model Explainability ---")
    # Explain a sample spam message from test set
    spam_samples = [x for x, label in zip(X_test, y_test) if label == 1]
    if spam_samples:
        sample_text = spam_samples[0]
        print(f"Explaining prediction for sample spam message:\n'{sample_text}'")
        explain_prediction(improved, sample_text, class_names=['Ham', 'Spam'])
        
    # 8. Interactive Mode
    if args.interactive:
        print("\n--- Interactive Prediction ---")
        print("Type a message to classify (or 'exit' to quit):")
        while True:
            user_input = input("> ")
            if user_input.lower() == 'exit':
                break
            
            # Use improved model
            # Preprocess input
            from src.preprocessing import clean_text
            cleaned_input = clean_text(user_input)
            prediction = improved.predict([cleaned_input])[0]
            proba = improved.predict_proba([cleaned_input])[0]
            
            label = "SPAM" if prediction == 1 else "HAM"
            confidence = proba[prediction]
            
            print(f"Prediction: {label} (Confidence: {confidence:.2f})")
            
            # Explain
            explain_prediction(improved, cleaned_input, class_names=['Ham', 'Spam'])

if __name__ == "__main__":
    main()
