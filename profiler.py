import os
import json
import numpy as np

def compute_stats(samples):
    latencies = [s["metrics"]["latency"] if "latency" in s["metrics"] else s["metrics"]["total_latency_seconds"] for s in samples]
    tokens = [s["metrics"]["total_tokens"] for s in samples]
    correct = sum(1 for s in samples if s["correct"])
    total = len(samples)
    
    accuracy = correct / total if total > 0 else 0
    p50_lat = np.percentile(latencies, 50) if latencies else 0
    p95_lat = np.percentile(latencies, 95) if latencies else 0
    avg_tok = np.mean(tokens) if tokens else 0
    
    # Assume arbitrary cost factor: $0.15 per 1M input/output tokens for demonstration
    avg_cost = (avg_tok / 1_000_000) * 0.15
    
    return {
        "accuracy": accuracy,
        "p50_latency": p50_lat,
        "p95_latency": p95_lat,
        "avg_tokens": avg_tok,
        "avg_cost": avg_cost
    }

def main():
    results_file = "evaluation_results.json"
    if not os.path.exists(results_file):
        print(f"Error: {results_file} not found. Please run run_eval.py first.")
        return
        
    with open(results_file, "r") as f:
        data = json.load(f)
        
    stats = {}
    for config_name in ["single_pass", "self_consistency", "self_correction"]:
        if config_name in data and data[config_name]["samples"]:
            stats[config_name] = compute_stats(data[config_name]["samples"])
            
    print("\n================ PROFILING REPORT ================")
    print(f"{'Configuration':<20} | {'Acc (%)':<7} | {'P50 Lat':<7} | {'P95 Lat':<7} | {'Avg Tok':<7} | {'Cost/Q ($)':<10}")
    print("-" * 72)
    for config, s in stats.items():
        print(f"{config.upper():<20} | {s['accuracy']*100:6.1f}% | {s['p50_latency']:6.2f}s | {s['p95_latency']:6.2f}s | {s['avg_tokens']:6.1f} | ${s['avg_cost']:.6f}")
    print("==================================================")
    
    output_file = "profile_summary.json"
    with open(output_file, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"Profiling summary saved to {output_file}")

if __name__ == "__main__":
    main()
