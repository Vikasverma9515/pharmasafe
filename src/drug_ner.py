import os
import re
import argparse
import pandas as pd

def clean_drug_name(name):
    if not isinstance(name, str):
        return ""
    # Strip suffixes like " (systemic)" or " (topical)"
    name = re.sub(r'\s*\([^)]+\)', '', name)
    return name.strip()

def build_drug_lexicon(df, lexicon_path):
    print("Building drug name lexicon from reviews...")
    # Extract unique drug names, clean them, and filter empty names
    drugs = df['drugName'].fillna("").apply(clean_drug_name)
    unique_drugs = sorted(list(set(d for d in drugs if d)))
    
    os.makedirs(os.path.dirname(lexicon_path), exist_ok=True)
    with open(lexicon_path, 'w', encoding='utf-8') as f:
        for drug in unique_drugs:
            f.write(f"{drug}\n")
    print(f"Saved {len(unique_drugs)} unique drug names to {lexicon_path}")
    return unique_drugs

def load_drug_lexicon(lexicon_path):
    if not os.path.exists(lexicon_path):
        return None
    with open(lexicon_path, 'r', encoding='utf-8') as f:
        drugs = [line.strip() for line in f if line.strip()]
    return drugs

def run_drug_ner(data_dir="data", lexicon_dir="lexicons"):
    clean_reviews_path = os.path.join(data_dir, "clean_reviews.parquet")
    if not os.path.exists(clean_reviews_path):
        print(f"Error: {clean_reviews_path} not found. Run ingest stage first.")
        return
        
    df = pd.read_parquet(clean_reviews_path)
    print(f"Loaded {len(df)} cleaned reviews.")
    
    lexicon_path = os.path.join(lexicon_dir, "drug_names.txt")
    drug_list = load_drug_lexicon(lexicon_path)
    
    if drug_list is None:
        drug_list = build_drug_lexicon(df, lexicon_path)
        
    # Compile regexes for efficient lookup
    # To prevent partial matches (e.g., matching "aspirin" in "aspirin-free"),
    # we use word boundaries. Sort by length descending to match longer names first (greedy matching).
    drug_list = sorted(drug_list, key=len, reverse=True)
    
    print("Scanning reviews for drug mentions...")
    mentions = []
    
    # We will build a single regex or compile individual ones.
    # A single massive regex might blow up or be slow. Let's precompile regex for each drug,
    # or build a trie/regex of groups.
    # Given typical vocabulary size, a set of compiled regexes is simple and reliable.
    # To speed up, we can filter drugs to only those present as substrings first.
    
    # Let's clean the review text for matching, and extract mentions
    for idx, row in df.iterrows():
        review_id = row['review_id']
        text = row['clean_review']
        text_lower = text.lower()
        
        # Fast substring check before regex to speed up
        possible_drugs = [d for d in drug_list if d.lower() in text_lower]
        
        for drug in possible_drugs:
            # Match with word boundaries
            pattern = r'\b' + re.escape(drug) + r'\b'
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for m in matches:
                mentions.append({
                    'review_id': review_id,
                    'drug_name': drug,
                    'char_span': [m.start(), m.end()]
                })
                
    df_mentions = pd.DataFrame(mentions)
    if df_mentions.empty:
        df_mentions = pd.DataFrame(columns=['review_id', 'drug_name', 'char_span'])
        
    output_path = os.path.join(data_dir, "drug_mentions.parquet")
    print(f"Found {len(df_mentions)} drug mentions.")
    df_mentions.to_parquet(output_path, index=False)
    print(f"Saved drug mentions to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Drug Named Entity Recognition")
    parser.add_argument("--data-dir", type=str, default="data", help="Directory for data files")
    parser.add_argument("--lexicon-dir", type=str, default="lexicons", help="Directory for lexicons")
    args = parser.parse_args()
    
    run_drug_ner(data_dir=args.data_dir, lexicon_dir=args.lexicon_dir)
