import os
import zipfile
import requests
import pandas as pd
import io

DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
DATA_DIR = "data"
RAW_FILE_NAME = "SMSSpamCollection"

def download_data():
    """Downloads the SMS Spam Collection dataset from UCI."""
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
    
    file_path = os.path.join(DATA_DIR, RAW_FILE_NAME)
    
    if os.path.exists(file_path):
        print(f"Data already exists at {file_path}")
        return

    print(f"Downloading data from {DATA_URL}...")
    try:
        response = requests.get(DATA_URL)
        response.raise_for_status()
        
        with zipfile.ZipFile(io.BytesIO(response.content)) as z:
            z.extractall(DATA_DIR)
            
        print("Download and extraction complete.")
    except Exception as e:
        print(f"Failed to download data: {e}")

def load_data():
    """Loads the SMS Spam Collection dataset into a pandas DataFrame."""
    file_path = os.path.join(DATA_DIR, RAW_FILE_NAME)
    
    if not os.path.exists(file_path):
        download_data()
        
    try:
        df = pd.read_csv(file_path, sep='\t', names=["label", "message"])
        print(f"Loaded {len(df)} messages.")
        return df
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

if __name__ == "__main__":
    download_data()
    load_data()
