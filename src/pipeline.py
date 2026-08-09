import os
import argparse
import json
import pandas as pd
import numpy as np

# Import our stages
from ingest import ingest_data
from drug_ner import run_drug_ner
from event_ner import run_event_ner
from relation_linker import run_relation_linker
from classifier import run_classifier
from faers_validator import run_faers_validation

def export_to_json(data_dir="data", public_dir="public/data"):
    print("Exporting data to JSON for React/Next.js dashboard...")
    os.makedirs(public_dir, exist_ok=True)
    
    reviews_path = os.path.join(data_dir, "clean_reviews.parquet")
    validated_path = os.path.join(data_dir, "validated_signals.parquet")
    metrics_path = os.path.join(data_dir, "classifier_metrics.json")

    if not (os.path.exists(reviews_path) and os.path.exists(validated_path)):
        print("Error: validated_signals.parquet or clean_reviews.parquet not found. Cannot export.")
        return

    df_reviews = pd.read_parquet(reviews_path)
    df_signals = pd.read_parquet(validated_path)

    classifier_metrics = {}
    if os.path.exists(metrics_path):
        with open(metrics_path, 'r', encoding='utf-8') as f:
            classifier_metrics = json.load(f)

    total_reviews = len(df_reviews)
    
    if df_signals.empty:
        # Save empty files
        with open(os.path.join(public_dir, "stats.json"), "w") as f:
            json.dump({
                "total_reviews": total_reviews,
                "total_pairs": 0,
                "pct_known": 0,
                "pct_novel": 0,
                "classifier_metrics": classifier_metrics
            }, f, indent=2)
        with open(os.path.join(public_dir, "signals.json"), "w") as f:
            json.dump([], f, indent=2)
        return
        
    # Standardize columns to avoid numpy types in JSON serialization
    df_signals['confidence_score'] = df_signals['confidence_score'].astype(float)
    df_signals['distance'] = df_signals['distance'].astype(int)
    df_signals['same_sentence'] = df_signals['same_sentence'].astype(bool)
    df_signals['faers_known'] = df_signals['faers_known'].astype(bool)
    df_signals['faers_report_count'] = df_signals['faers_report_count'].astype(int)
    
    # Merge review rating into signals for context
    ratings_dict = df_reviews.set_index('review_id')['rating'].to_dict()
    df_signals['rating'] = df_signals['review_id'].map(ratings_dict).fillna(5.0).astype(float)
    
    # Group by drug_name and event_term to form unique signals
    grouped = df_signals.groupby(['drug_name', 'event_term'])
    
    unique_signals = []
    
    for (drug, event), group in grouped:
        # Calculate stats for this specific drug-event pair
        mention_count = len(group)
        max_conf = float(group['confidence_score'].max())
        avg_conf = float(group['confidence_score'].mean())
        
        # FAERS info (should be identical for same pair, take first)
        faers_known = bool(group['faers_known'].iloc[0])
        faers_report_count = int(group['faers_report_count'].iloc[0])
        
        # Extract reviews/sentences for drilldown (limit to top 10)
        drilldowns = []
        for idx, row in group.sort_values(by='confidence_score', ascending=False).head(10).iterrows():
            drilldowns.append({
                "review_id": int(row['review_id']),
                "rating": float(row['rating']),
                "context_text": str(row['context_text']),
                "distance": int(row['distance']),
                "same_sentence": bool(row['same_sentence']),
                "confidence": float(row['confidence_score'])
            })
            
        unique_signals.append({
            "drug_name": drug,
            "event_term": event,
            "mention_count": mention_count,
            "max_confidence": max_conf,
            "avg_confidence": avg_conf,
            "faers_known": faers_known,
            "faers_report_count": faers_report_count,
            "drilldowns": drilldowns
        })
        
    # Sort signals by mention count descending, then by confidence score descending
    unique_signals.sort(key=lambda x: (x['mention_count'], x['max_confidence']), reverse=True)
    
    # Calculate global stats
    total_pairs = len(unique_signals)
    
    # High confidence thresholds for dashboard summary stats
    high_conf_signals = [s for s in unique_signals if s['max_confidence'] >= 0.4]
    total_high_conf = len(high_conf_signals)
    
    if total_high_conf > 0:
        known_count = sum(1 for s in high_conf_signals if s['faers_known'])
        novel_count = total_high_conf - known_count
        pct_known = (known_count / total_high_conf) * 100
        pct_novel = (novel_count / total_high_conf) * 100
    else:
        pct_known = 0
        pct_novel = 0
        
    stats = {
        "total_reviews": total_reviews,
        "total_pairs": total_pairs,
        "total_high_confidence_pairs": total_high_conf,
        "pct_known": round(pct_known, 1),
        "pct_novel": round(pct_novel, 1),
        "classifier_metrics": classifier_metrics
    }
    
    # Write files
    stats_file = os.path.join(public_dir, "stats.json")
    signals_file = os.path.join(public_dir, "signals.json")
    
    with open(stats_file, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2)
    with open(signals_file, 'w', encoding='utf-8') as f:
        json.dump(unique_signals, f, indent=2)
        
    print(f"Stats written to {stats_file}")
    print(f"Signals list with drilldowns written to {signals_file}")
    print(f"Export complete. Total unique signals: {total_pairs}")

def run_pipeline(sample_size=5000, threshold=0.3, max_queries=100, data_dir="data"):
    print("="*60)
    print("STARTING PHARMASAFE NLP PIPELINE")
    print("="*60)
    
    # Step 1: Ingest
    print("\n--- STAGE 1: INGESTION ---")
    ingest_data(sample_size=sample_size, data_dir=data_dir)
    
    # Step 2: Drug NER
    print("\n--- STAGE 2: DRUG NER ---")
    run_drug_ner(data_dir=data_dir)
    
    # Step 3: Event NER
    print("\n--- STAGE 3: ADVERSE EVENT NER ---")
    run_event_ner(data_dir=data_dir)
    
    # Step 4: Relation Linking
    print("\n--- STAGE 4: RELATION LINKING ---")
    run_relation_linker(data_dir=data_dir)
    
    # Step 5: Classifier
    print("\n--- STAGE 5: ML CONFIDENCE CLASSIFICATION ---")
    run_classifier(data_dir=data_dir)
    
    # Step 6: FAERS Cross-Validation
    print("\n--- STAGE 6: FDA FAERS CROSS VALIDATION ---")
    run_faers_validation(data_dir=data_dir, confidence_threshold=threshold, max_queries=max_queries)
    
    # JSON Export
    print("\n--- JSON EXPORT ---")
    export_to_json(data_dir=data_dir, public_dir="public/data")
    
    print("\n" + "="*60)
    print("PHARMASAFE NLP PIPELINE COMPLETED SUCCESSFULLY")
    print("="*60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Orchestrate the PharmaSafe NLP Pipeline")
    parser.add_argument("--sample-size", type=int, default=500, help="Number of reviews to sample (0 for all)")
    parser.add_argument("--threshold", type=float, default=0.3, help="Confidence threshold to query openFDA")
    parser.add_argument("--max-queries", type=int, default=100, help="Maximum number of fresh API queries to perform")
    parser.add_argument("--data-dir", type=str, default="data", help="Directory for data files")
    args = parser.parse_args()
    
    run_pipeline(
        sample_size=args.sample_size,
        threshold=args.threshold,
        max_queries=args.max_queries,
        data_dir=args.data_dir
    )
