import os
import json
import matplotlib.pyplot as plt

def main():
    summary_file = "profile_summary.json"
    if not os.path.exists(summary_file):
        print(f"Error: {summary_file} not found. Please run profiler.py first.")
        return
        
    with open(summary_file, "r") as f:
        stats = json.load(f)
        
    configs = list(stats.keys())
    latencies = [stats[c]["p50_latency"] for c in configs]
    accuracies = [stats[c]["accuracy"] * 100 for c in configs]
    costs = [stats[c]["avg_cost"] for c in configs]
    
    fig, ax1 = plt.subplots(figsize=(8, 6))
    
    # Plot accuracy vs latency
    color_acc = '#1f77b4'
    ax1.set_xlabel('Median Latency (seconds)', fontweight='bold')
    ax1.set_ylabel('Accuracy (%)', color=color_acc, fontweight='bold')
    
    # Scatter plot
    sc = ax1.scatter(latencies, accuracies, color=color_acc, s=200, zorder=5, marker='o')
    ax1.tick_params(axis='y', labelcolor=color_acc)
    
    # Annotate points
    labels_map = {
        "single_pass": "Single Pass (Baseline)",
        "self_consistency": "Self-Consistency (Majority Vote)",
        "self_correction": "VeriSolve (Self-Correction)"
    }
    
    for i, config in enumerate(configs):
        ax1.annotate(
            labels_map.get(config, config),
            (latencies[i], accuracies[i]),
            textcoords="offset points",
            xytext=(0, 10),
            ha='center',
            fontweight='bold',
            fontsize=9
        )
        
    # Draw Pareto boundary line
    sorted_indices = sorted(range(len(latencies)), key=lambda k: latencies[k])
    sorted_lats = [latencies[idx] for idx in sorted_indices]
    sorted_accs = [accuracies[idx] for idx in sorted_indices]
    ax1.plot(sorted_lats, sorted_accs, linestyle='--', color='#9467bd', alpha=0.8, label='Performance Frontier')
    
    plt.title('Accuracy vs. Latency Trade-Off Frontier (Pareto frontier)', fontsize=14, fontweight='bold', pad=15)
    plt.grid(True, linestyle=':', alpha=0.6)
    
    plt.tight_layout()
    output_img = "pareto_frontier.png"
    plt.savefig(output_img, dpi=300)
    print(f"Pareto frontier visualization saved to {output_img}")

if __name__ == "__main__":
    main()
