import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
import pandas as pd
import numpy as np

import ssl

try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

# Ensure NLTK data is downloaded
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')


def clean_text(text):
    """
    Applies text preprocessing: lowercasing, removing special chars, 
    removing stopwords, and lemmatization.
    """
    if not isinstance(text, str):
        return ""
    
    # Lowercase
    text = text.lower()
    
    # Remove special characters and digits (keep only letters)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Tokenize
    tokens = text.split()
    
    # Remove stopwords and lemmatize
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    
    return " ".join(tokens)

def preprocess_data(df, text_column='message'):
    """
    Applies clean_text to the specified column in the dataframe.
    """
    if text_column not in df.columns:
        raise ValueError(f"Column '{text_column}' not found in dataframe.")
    
    print("Cleaning text data...")
    df[f'clean_{text_column}'] = df[text_column].apply(clean_text)
    return df

def balance_data(X, y, method='oversample'):
    """
    Balances the dataset using the specified method.
    X: Features (must be numeric for SMOTE, so vectorization needed before this)
    y: Labels
    method: 'oversample' (RandomOverSampler), 'undersample' (RandomUnderSampler), or 'smote'
    """
    if method == 'oversample':
        sampler = RandomOverSampler(random_state=42)
    elif method == 'undersample':
        sampler = RandomUnderSampler(random_state=42)
    elif method == 'smote':
        sampler = SMOTE(random_state=42)
    else:
        raise ValueError("Unknown method. Choose 'oversample', 'undersample', or 'smote'.")
    
    print(f"Balancing data using {method}...")
    X_res, y_res = sampler.fit_resample(X, y)
    return X_res, y_res
