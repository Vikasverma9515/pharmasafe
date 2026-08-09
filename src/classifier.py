import os
import json
import argparse
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
import re

def get_sentence_context(text, drug_span, event_span):
    if not text:
        return ""
    # Split text into sentences and get the sentence containing each span
    # For simplicity, we can also just take a character window around the spans
    # Let's take the window from min(start) - 60 chars to max(end) + 60 chars
    start = min(drug_span[0], event_span[0])
    end = max(drug_span[1], event_span[1])
    
    start_idx = max(0, start - 60)
    end_idx = min(len(text), end + 60)
    
    context = text[start_idx:end_idx]
    return context.strip()

def run_classifier(data_dir="data"):
    reviews_path = os.path.join(data_dir, "clean_reviews.parquet")
    candidates_path = os.path.join(data_dir, "candidate_pairs.parquet")
    
    if not (os.path.exists(reviews_path) and os.path.exists(candidates_path)):
        print("Error: Missing input files. Run ingest and relation_linker first.")
        return
        
    df_reviews = pd.read_parquet(reviews_path)
    df_candidates = pd.read_parquet(candidates_path)
    
    if df_candidates.empty:
        print("No candidate pairs to classify.")
        df_candidates['confidence_score'] = []
        df_candidates.to_parquet(os.path.join(data_dir, "scored_pairs.parquet"), index=False)
        return
        
    # Map review rating and review text to candidate pairs
    reviews_dict = df_reviews.set_index('review_id')[['clean_review', 'rating']].to_dict('index')
    
    print("Extracting sentence contexts for candidate pairs...")
    contexts = []
    ratings = []
    
    for idx, row in df_candidates.iterrows():
        rid = row['review_id']
        rev_info = reviews_dict.get(rid, {'clean_review': "", 'rating': 5.0})
        
        context = get_sentence_context(
            rev_info['clean_review'], 
            row['drug_span'], 
            row['event_span']
        )
        contexts.append(context)
        ratings.append(rev_info['rating'])
        
    df_candidates['context_text'] = contexts
    df_candidates['rating'] = ratings
    
    # Weak supervision labeling
    # Label 1 (likely genuine side effect): low rating (<= 4)
    # Label 0 (likely co-mention / no side effect): high rating (>= 7)
    df_candidates['weak_label'] = -1
    df_candidates.loc[df_candidates['rating'] <= 4, 'weak_label'] = 1
    df_candidates.loc[df_candidates['rating'] >= 7, 'weak_label'] = 0
    
    # Prepare training set (only rows with valid weak labels)
    df_train = df_candidates[df_candidates['weak_label'] != -1].copy()
    
    print(f"Weak labels created: {len(df_train)} labeled out of {len(df_candidates)} total candidates.")
    print(f"Positive labels (rating <= 4): {sum(df_train['weak_label'] == 1)}")
    print(f"Negative labels (rating >= 7): {sum(df_train['weak_label'] == 0)}")
    
    # Check if we have both classes represented to train the model
    has_two_classes = (df_train['weak_label'] == 1).any() and (df_train['weak_label'] == 0).any()
    
    metrics = {"model": "heuristic_fallback", "trained": False}

    if has_two_classes and len(df_train) >= 10:
        print("Training Logistic Regression classifier with TF-IDF features...")

        def make_pipeline():
            return Pipeline([
                ('tfidf', TfidfVectorizer(ngram_range=(1, 2), max_features=1000, stop_words='english')),
                ('clf', LogisticRegression(C=1.0, class_weight='balanced', random_state=42))
            ])

        # Hold out a stratified slice to report real (non-training) accuracy/AUC.
        # This is what proves the model learned something beyond the training data,
        # rather than just reporting fit-time scores.
        can_holdout = len(df_train) >= 20 and df_train['weak_label'].value_counts().min() >= 2
        if can_holdout:
            X_train, X_holdout, y_train, y_holdout = train_test_split(
                df_train['context_text'], df_train['weak_label'],
                test_size=0.2, random_state=42, stratify=df_train['weak_label']
            )
            eval_pipeline = make_pipeline()
            eval_pipeline.fit(X_train, y_train)
            holdout_probs = eval_pipeline.predict_proba(X_holdout)[:, list(eval_pipeline.classes_).index(1)]
            holdout_preds = (holdout_probs >= 0.5).astype(int)

            metrics = {
                "model": "tfidf_logreg",
                "trained": True,
                "train_size": int(len(X_train)),
                "holdout_size": int(len(X_holdout)),
                "holdout_accuracy": round(float(accuracy_score(y_holdout, holdout_preds)), 4),
                "holdout_roc_auc": round(float(roc_auc_score(y_holdout, holdout_probs)), 4),
                "holdout_f1": round(float(f1_score(y_holdout, holdout_preds)), 4),
            }
            print(f"Holdout evaluation (never seen during training): "
                  f"accuracy={metrics['holdout_accuracy']}, "
                  f"roc_auc={metrics['holdout_roc_auc']}, "
                  f"f1={metrics['holdout_f1']} "
                  f"(n={metrics['holdout_size']})")
        else:
            print("Warning: too few labeled examples per class for a meaningful holdout split; "
                  "skipping evaluation and training on all labeled data.")
            metrics = {"model": "tfidf_logreg", "trained": True, "train_size": int(len(df_train)),
                       "holdout_size": 0, "holdout_accuracy": None, "holdout_roc_auc": None, "holdout_f1": None}

        # Final model used for scoring is fit on all available weakly-labeled data
        pipeline = make_pipeline()
        pipeline.fit(df_train['context_text'], df_train['weak_label'])

        # Predict probability for all candidates
        # class 1 corresponds to index 1 in classes_
        class_1_idx = list(pipeline.classes_).index(1)
        probs = pipeline.predict_proba(df_candidates['context_text'])[:, class_1_idx]
        df_candidates['confidence_score'] = probs
        print("Classification complete using trained model.")
    else:
        print("Warning: Not enough diverse weak labels to train classifier. Using heuristic confidence scoring...")
        # Fallback to a distance-based and rating-based heuristic
        # - Higher rating = lower confidence
        # - Shorter distance = higher confidence
        # - Same sentence = boost
        heuristics = []
        for idx, row in df_candidates.iterrows():
            rating = row['rating']
            distance = row['distance']
            same_sent = row['same_sentence']
            
            # base score from rating: rating 1 -> 0.8, rating 10 -> 0.2
            score = 1.0 - (rating / 11.0)
            # distance penalty: max 150 distance -> subtract up to 0.2
            dist_penalty = (distance / 150.0) * 0.2
            score -= dist_penalty
            # sentence boost
            if same_sent:
                score += 0.1
            
            # Bound score between 0.05 and 0.95
            score = max(0.05, min(0.95, score))
            heuristics.append(score)
            
        df_candidates['confidence_score'] = heuristics
        print("Heuristic scoring complete.")
        
    # Drop temp columns before saving
    output_df = df_candidates.drop(columns=['weak_label', 'rating'])

    output_path = os.path.join(data_dir, "scored_pairs.parquet")
    output_df.to_parquet(output_path, index=False)
    print(f"Saved scored pairs to {output_path}")

    metrics_path = os.path.join(data_dir, "classifier_metrics.json")
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved classifier evaluation metrics to {metrics_path}")

    return metrics

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Classify Candidate Drug-Event Pairs")
    parser.add_argument("--data-dir", type=str, default="data", help="Directory for data files")
    args = parser.parse_args()
    
    run_classifier(data_dir=args.data_dir)
