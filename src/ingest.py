import os
import sys
import zipfile
import urllib.request
import html
import re
import argparse
import pandas as pd

def download_and_extract_data(data_dir="data"):
    raw_dir = os.path.join(data_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    
    zip_path = os.path.join(raw_dir, "drugs_com.zip")
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00462/drugsCom_raw.zip"
    
    # Check if files already exist
    train_tsv = os.path.join(raw_dir, "drugsComTrain_raw.tsv")
    test_tsv = os.path.join(raw_dir, "drugsComTest_raw.tsv")
    
    if os.path.exists(train_tsv) and os.path.exists(test_tsv):
        print("Data files already downloaded and extracted.")
        return train_tsv, test_tsv
        
    print(f"Downloading dataset from {url}...")
    try:
        urllib.request.urlretrieve(url, zip_path)
        print("Download complete. Extracting zip...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(raw_dir)
        print("Extraction complete.")
    except Exception as e:
        print(f"Error downloading or extracting dataset: {e}")
        # Let's check if there's alternative way or if we can handle local files
        if not os.path.exists(train_tsv):
            print("Please place drugsComTrain_raw.tsv manually in data/raw/")
            sys.exit(1)
            
    return train_tsv, test_tsv

def clean_text(text):
    if not isinstance(text, str):
        return ""
    # Strip HTML entities
    text = html.unescape(text)
    # Remove remaining HTML tags if any (e.g. <br />)
    text = re.sub(r'<[^>]+>', ' ', text)
    # Normalize quotes and special characters
    text = text.replace('”', '"').replace('“', '"').replace("’", "'").replace("‘", "'")
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def ingest_data(sample_size=5000, data_dir="data"):
    train_tsv, _ = download_and_extract_data(data_dir)
    
    print(f"Loading raw data from {train_tsv}...")
    # Read TSV (it is tab separated, with double quotes)
    df = pd.read_csv(train_tsv, sep='\t', index_col=0)
    print(f"Loaded {len(df)} rows.")
    
    # Simple check on columns
    # Expected columns: drugName, condition, review, rating, date, usefulCount
    print("Columns in dataset:", df.columns.tolist())
    
    # Data cleaning
    print("Cleaning review text...")
    df['clean_review'] = df['review'].apply(clean_text)
    
    # Make sure we clean condition and drugName as well
    df['drugName'] = df['drugName'].fillna("").apply(clean_text)
    df['condition'] = df['condition'].fillna("").apply(clean_text)
    
    # Sampling
    if sample_size and sample_size < len(df):
        print(f"Sampling {sample_size} rows for development...")
        # Use random_state for reproducibility
        df_sample = df.sample(n=sample_size, random_state=42).copy()
    else:
        df_sample = df.copy()
        
    # Reset index and make review_id a column
    df_sample = df_sample.reset_index().rename(columns={'uniqueID': 'review_id', 'index': 'review_id'})
    # In some pandas loads, index column is named 'Unnamed: 0' or 'index'
    if 'index' in df_sample.columns:
        df_sample = df_sample.rename(columns={'index': 'review_id'})
    
    # Save output
    output_path = os.path.join(data_dir, "clean_reviews.parquet")
    print(f"Saving cleaned reviews to {output_path}...")
    df_sample.to_parquet(output_path, index=False)
    print("Ingestion complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest and clean Drugs.com reviews")
    parser.add_argument("--sample-size", type=int, default=5000, help="Number of rows to sample (0 for all)")
    parser.add_argument("--data-dir", type=str, default="data", help="Directory for data files")
    args = parser.parse_args()
    
    ingest_data(sample_size=args.sample_size, data_dir=args.data_dir)
