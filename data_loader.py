import os
import pandas as pd
import requests

DATA_DIR = '.'
TRAIN_URL = 'https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv'
# Taking a slightly different approach: The datasciencedojo dataset is the full training set (891 rows). 
# Real Kaggle test set doesn't have 'Survived' column.
# For this project, let's stick to the standard single file and split it, 
# OR try to find the actual Kaggle train/test files. 
# Let's use the ones that are commonly used for this exact problem to be authentic.

# These URLs are often used for tutorials
TRAIN_CSV_URL = 'https://raw.githubusercontent.com/dsindy/kaggle-titanic/master/data/train.csv'
TEST_CSV_URL = 'https://raw.githubusercontent.com/dsindy/kaggle-titanic/master/data/test.csv'

def download_file(url, filename):
    filepath = os.path.join(DATA_DIR, filename)
    if os.path.exists(filepath):
        print(f"{filename} already exists at {filepath}")
        return

    print(f"Downloading {filename} from {url}...")
    try:
        response = requests.get(url)
        response.raise_for_status()
        with open(filepath, 'wb') as f:
            f.write(response.content)
        print(f"Downloaded {filename}")
    except Exception as e:
        print(f"Failed to download {filename}: {e}")

def load_data():
    train_path = os.path.join(DATA_DIR, 'train.csv')
    test_path = os.path.join(DATA_DIR, 'test.csv')
    
    if not os.path.exists(train_path) or not os.path.exists(test_path):
        download_file(TRAIN_CSV_URL, 'train.csv')
        download_file(TEST_CSV_URL, 'test.csv')
    
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    return train_df, test_df

if __name__ == "__main__":
    train_df, test_df = load_data()
    print(f"Train shape: {train_df.shape}")
    print(f"Test shape: {test_df.shape}")
    print("Sample Train Data:")
    print(train_df.head())
