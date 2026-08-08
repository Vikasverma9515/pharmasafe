import os
import re
import argparse
import pandas as pd

def load_event_lexicon(lexicon_path):
    if not os.path.exists(lexicon_path):
        print(f"Warning: Lexicon path {lexicon_path} not found. Creating empty list.")
        return []
    with open(lexicon_path, 'r', encoding='utf-8') as f:
        terms = [line.strip().lower() for line in f if line.strip()]
    return list(set(terms))

def save_event_lexicon(terms, lexicon_path):
    os.makedirs(os.path.dirname(lexicon_path), exist_ok=True)
    with open(lexicon_path, 'w', encoding='utf-8') as f:
        for term in sorted(terms):
            f.write(f"{term}\n")

def run_event_ner(data_dir="data", lexicon_dir="lexicons"):
    clean_reviews_path = os.path.join(data_dir, "clean_reviews.parquet")
    if not os.path.exists(clean_reviews_path):
        print(f"Error: {clean_reviews_path} not found. Run ingest stage first.")
        return
        
    df = pd.read_parquet(clean_reviews_path)
    print(f"Loaded {len(df)} cleaned reviews.")
    
    lexicon_path = os.path.join(lexicon_dir, "adverse_event_terms.txt")
    event_list = load_event_lexicon(lexicon_path)
    print(f"Loaded {len(event_list)} adverse event terms from lexicon.")
    
    # Sort terms by length descending to match longer multi-word phrases first
    event_list = sorted(event_list, key=len, reverse=True)
    
    print("Scanning reviews for adverse event mentions...")
    mentions = []
    
    for idx, row in df.iterrows():
        review_id = row['review_id']
        text = row['clean_review']
        text_lower = text.lower()
        
        # Substring filter to speed up regex matching
        possible_events = [e for e in event_list if e in text_lower]
        
        for event in possible_events:
            pattern = r'\b' + re.escape(event) + r'\b'
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for m in matches:
                mentions.append({
                    'review_id': review_id,
                    'event_term': event,
                    'char_span': [m.start(), m.end()]
                })
                
    df_mentions = pd.DataFrame(mentions)
    if df_mentions.empty:
        df_mentions = pd.DataFrame(columns=['review_id', 'event_term', 'char_span'])
        
    output_path = os.path.join(data_dir, "event_mentions.parquet")
    print(f"Found {len(df_mentions)} event mentions.")
    df_mentions.to_parquet(output_path, index=False)
    print(f"Saved event mentions to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Adverse Event Named Entity Recognition")
    parser.add_argument("--data-dir", type=str, default="data", help="Directory for data files")
    parser.add_argument("--lexicon-dir", type=str, default="lexicons", help="Directory for lexicons")
    args = parser.parse_args()
    
    run_event_ner(data_dir=args.data_dir, lexicon_dir=args.lexicon_dir)
