import os
import json
import time
import urllib.parse
import argparse
import hashlib
import requests
import pandas as pd

def get_cache_filename(drug, event):
    # Create a safe, unique filename using drug and event
    combined = f"{drug.lower().strip()}_{event.lower().strip()}"
    # Use MD5 hash to prevent filename issues with special characters or lengths
    h = hashlib.md5(combined.encode('utf-8')).hexdigest()
    return f"{h}.json"

def query_openfda(drug, event, cache_dir="data/faers_cache"):
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = os.path.join(cache_dir, get_cache_filename(drug, event))
    
    # Check cache first
    if os.path.exists(cache_file):
        try:
            with open(cache_file, 'r', encoding='utf-8') as f:
                cached_data = json.load(f)
            return cached_data['faers_known'], cached_data['faers_report_count'], True
        except Exception as e:
            print(f"Error reading cache for {drug}-{event}: {e}")
            
    # Normalize drug and event for openFDA
    # openFDA is case-insensitive but quote-sensitive
    drug_escaped = urllib.parse.quote(f'"{drug}"')
    event_escaped = urllib.parse.quote(f'"{event}"')
    
    url = f'https://api.fda.gov/drug/event.json?search=patient.drug.medicinalproduct:{drug_escaped}+AND+patient.reaction.reactionmeddrapt.exact:{event_escaped}'
    
    # Respect rate limiting (40 req/min is ~1.5s per request)
    # We will sleep inside the caller to be safe.
    
    try:
        response = requests.get(url, timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            total = data.get('meta', {}).get('results', {}).get('total', 0)
            faers_known = total > 0
            report_count = total
        elif response.status_code == 404:
            # 404 means no records found
            faers_known = False
            report_count = 0
        elif response.status_code == 429:
            print("Rate limit hit! Sleeping for 10 seconds...")
            time.sleep(10)
            # Retry once
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                data = response.json()
                total = data.get('meta', {}).get('results', {}).get('total', 0)
                faers_known = total > 0
                report_count = total
            elif response.status_code == 404:
                faers_known = False
                report_count = 0
            else:
                print(f"Failed again with status code {response.status_code} for {drug}-{event}")
                return False, 0, False
        else:
            print(f"openFDA API error {response.status_code} for {drug}-{event}")
            return False, 0, False
            
        # Write to cache
        cache_data = {
            'drug': drug,
            'event': event,
            'faers_known': faers_known,
            'faers_report_count': report_count,
            'query_timestamp': time.time()
        }
        with open(cache_file, 'w', encoding='utf-8') as f:
            json.dump(cache_data, f, indent=2)
            
        return faers_known, report_count, False
        
    except Exception as e:
        print(f"Connection error querying openFDA for {drug}-{event}: {e}")
        return False, 0, False

def run_faers_validation(data_dir="data", confidence_threshold=0.3, max_queries=100):
    scored_path = os.path.join(data_dir, "scored_pairs.parquet")
    if not os.path.exists(scored_path):
        print(f"Error: {scored_path} not found. Run classifier stage first.")
        return
        
    df = pd.read_parquet(scored_path)
    print(f"Loaded {len(df)} scored candidate pairs.")
    
    if df.empty:
        df['faers_known'] = []
        df['faers_report_count'] = []
        df.to_parquet(os.path.join(data_dir, "validated_signals.parquet"), index=False)
        return
        
    # We validate pairs with confidence >= threshold
    # To avoid querying thousands of things on the first run, we limit queries and print warning
    high_conf_mask = df['confidence_score'] >= confidence_threshold
    df_high_conf = df[high_conf_mask].copy()
    
    print(f"Found {len(df_high_conf)} pairs above confidence threshold {confidence_threshold}.")
    
    faers_known_list = []
    report_count_list = []
    
    # Cache directory
    cache_dir = os.path.join(data_dir, "faers_cache")
    
    query_count = 0
    
    for idx, row in df.iterrows():
        drug = row['drug_name']
        event = row['event_term']
        conf = row['confidence_score']
        
        # If it's below the confidence threshold, we skip querying openFDA and assume unknown/0
        # to save API limit. Or we can just set them to False/0.
        if conf < confidence_threshold:
            faers_known_list.append(False)
            report_count_list.append(0)
            continue
            
        # Check cache or query API
        # Limit the number of fresh API queries in one run to avoid getting blocked
        cache_filename = get_cache_filename(drug, event)
        cache_exists = os.path.exists(os.path.join(cache_dir, cache_filename))
        
        if not cache_exists and query_count >= max_queries:
            # We reached the query limit for this run, default to false/0 for now
            faers_known_list.append(False)
            report_count_list.append(0)
            continue
            
        known, count, from_cache = query_openfda(drug, event, cache_dir)
        faers_known_list.append(known)
        report_count_list.append(count)
        
        if not from_cache:
            query_count += 1
            print(f"Queried openFDA for {drug} + {event} -> Found {count} reports. (API hit #{query_count})")
            # Sleep 1.5 seconds to respect rate limit of 40 req/min
            time.sleep(1.5)
            
    df['faers_known'] = faers_known_list
    df['faers_report_count'] = report_count_list
    
    output_path = os.path.join(data_dir, "validated_signals.parquet")
    df.to_parquet(output_path, index=False)
    print(f"Saved {len(df)} validated signals to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cross-validate drug-event pairs against openFDA FAERS")
    parser.add_argument("--data-dir", type=str, default="data", help="Directory for data files")
    parser.add_argument("--threshold", type=float, default=0.3, help="Confidence threshold to query openFDA")
    parser.add_argument("--max-queries", type=int, default=100, help="Maximum number of fresh API queries to perform")
    args = parser.parse_args()
    
    run_faers_validation(data_dir=args.data_dir, confidence_threshold=args.threshold, max_queries=args.max_queries)
