import os
import argparse
import pandas as pd
import numpy as np
import re

def split_into_sentences(text):
    # A simple regex sentence tokenizer
    # Splitting on periods, exclamation marks, question marks followed by spaces/capital letters
    sentences = []
    # Find all sentence boundary indices
    span_starts = [0]
    for m in re.finditer(r'(?<=[.!?])\s+', text):
        span_starts.append(m.end())
    span_starts.append(len(text))
    
    sentence_spans = []
    for i in range(len(span_starts) - 1):
        start = span_starts[i]
        end = span_starts[i+1]
        if start < end:
            sentence_spans.append((start, end))
    return sentence_spans

def get_sentence_idx(char_idx, sentence_spans):
    for idx, (start, end) in enumerate(sentence_spans):
        if start <= char_idx <= end:
            return idx
    return -1

def run_relation_linker(data_dir="data", max_char_distance=150):
    clean_reviews_path = os.path.join(data_dir, "clean_reviews.parquet")
    drug_mentions_path = os.path.join(data_dir, "drug_mentions.parquet")
    event_mentions_path = os.path.join(data_dir, "event_mentions.parquet")
    
    if not (os.path.exists(clean_reviews_path) and os.path.exists(drug_mentions_path) and os.path.exists(event_mentions_path)):
        print("Error: Missing input files. Run ingest, drug_ner, and event_ner stages first.")
        return
        
    df_reviews = pd.read_parquet(clean_reviews_path)
    df_drugs = pd.read_parquet(drug_mentions_path)
    df_events = pd.read_parquet(event_mentions_path)
    
    print(f"Loaded {len(df_drugs)} drug mentions and {len(df_events)} event mentions.")
    
    # Index reviews for quick lookup of text
    reviews_dict = df_reviews.set_index('review_id')['clean_review'].to_dict()
    
    # Group drug mentions and event mentions by review_id
    drugs_by_review = df_drugs.groupby('review_id')
    events_by_review = df_events.groupby('review_id')
    
    candidate_pairs = []
    
    # We only care about reviews that have both drug and event mentions
    common_review_ids = set(df_drugs['review_id']).intersection(set(df_events['review_id']))
    print(f"Processing relations in {len(common_review_ids)} reviews with co-mentions...")
    
    for rid in common_review_ids:
        review_drugs = drugs_by_review.get_group(rid)
        review_events = events_by_review.get_group(rid)
        text = reviews_dict.get(rid, "")
        
        # Tokenize into sentence spans
        sentence_spans = split_into_sentences(text)
        
        for _, drug_row in review_drugs.iterrows():
            drug_name = drug_row['drug_name']
            d_span = drug_row['char_span'] # [start, end]
            d_start, d_end = d_span[0], d_span[1]
            
            d_sent_idx = get_sentence_idx(d_start, sentence_spans)
            
            for _, event_row in review_events.iterrows():
                event_term = event_row['event_term']
                e_span = event_row['char_span'] # [start, end]
                e_start, e_end = e_span[0], e_span[1]
                
                e_sent_idx = get_sentence_idx(e_start, sentence_spans)
                
                # Compute distance
                if d_end <= e_start:
                    distance = e_start - d_end
                elif e_end <= d_start:
                    distance = d_start - e_end
                else:
                    distance = 0 # overlap
                    
                same_sentence = (d_sent_idx == e_sent_idx and d_sent_idx != -1)
                
                # Check proximity window
                # We include pair if it's within same sentence OR within max character distance
                if same_sentence or distance <= max_char_distance:
                    candidate_pairs.append({
                        'review_id': rid,
                        'drug_name': drug_name,
                        'event_term': event_term,
                        'distance': int(distance),
                        'same_sentence': bool(same_sentence),
                        'drug_span': [int(d_start), int(d_end)],
                        'event_span': [int(e_start), int(e_end)]
                    })
                    
    df_candidates = pd.DataFrame(candidate_pairs)
    if df_candidates.empty:
        df_candidates = pd.DataFrame(columns=['review_id', 'drug_name', 'event_term', 'distance', 'same_sentence', 'drug_span', 'event_span'])
    else:
        # De-duplicate candidate pairs within the same review to avoid duplicate scoring
        # (e.g. if drug and event are co-mentioned multiple times in a review, we can aggregate or keep the minimum distance one)
        df_candidates = df_candidates.sort_values(by='distance')
        df_candidates = df_candidates.drop_duplicates(subset=['review_id', 'drug_name', 'event_term'], keep='first')
        
    output_path = os.path.join(data_dir, "candidate_pairs.parquet")
    print(f"Generated {len(df_candidates)} unique candidate drug-event pairs.")
    df_candidates.to_parquet(output_path, index=False)
    print(f"Saved candidate pairs to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Relation Linking between Drug and Event Mentions")
    parser.add_argument("--data-dir", type=str, default="data", help="Directory for data files")
    parser.add_argument("--max-distance", type=int, default=150, help="Maximum character distance for pairing")
    args = parser.parse_args()
    
    run_relation_linker(data_dir=args.data_dir, max_char_distance=args.max_distance)
