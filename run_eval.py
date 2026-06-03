import argparse
import os
import json
import collections
from tqdm import tqdm
from datasets import load_dataset
from generator import GeneratorLLM
from verifier import VerifierEngine
from router import VeriSolveRouter

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate VeriSolve Self-Correction and Verification")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-1.5B-Instruct", help="LLM Hugging Face identifier")
    parser.add_argument("--limit", type=int, default=10, help="Number of questions to evaluate (default: 10)")
    parser.add_argument("--max_turns", type=int, default=3, help="Max self-correction turns")
    parser.add_argument("--require_code", action="store_true", help="Require python code verification block in generator")
    parser.add_argument("--use_cpu", action="store_true", help="Force CPU mode")
    parser.add_argument("--output_file", type=str, default="evaluation_results.json", help="Path to save evaluation results")
    return parser.parse_args()

def evaluate_single_pass(problem, ground_truth, generator, verifier):
    """
    Run baseline single-pass generation (no verifier correction).
    """
    prompt = f"Problem:\n{problem}\n\nPlease solve this problem step-by-step. Put your step-by-step thinking process inside <think>...</think> tags. Put your final numerical answer inside <answer>number</answer> tags at the very end of your response."
    messages = [{"role": "user", "content": prompt}]
    
    import time
    start = time.time()
    response = generator.generate(messages, temperature=0.0) # Greedy
    latency = time.time() - start
    
    pred_ans = verifier.extract_numerical_answer(response)
    true_ans = verifier.extract_numerical_answer(ground_truth)
    
    is_correct = False
    if pred_ans is not None and true_ans is not None and abs(pred_ans - true_ans) < 1e-2:
        is_correct = True
        
    input_tokens = len(generator.tokenizer.encode(prompt))
    output_tokens = len(generator.tokenizer.encode(response))
    
    return {
        "response": response,
        "pred_ans": pred_ans,
        "true_ans": true_ans,
        "correct": is_correct,
        "metrics": {
            "latency": latency,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens
        }
    }

def evaluate_self_consistency(problem, ground_truth, generator, verifier, num_samples=3):
    """
    Run self-consistency (majority voting) using multiple samples.
    """
    prompt = f"Problem:\n{problem}\n\nPlease solve this problem step-by-step. Put your step-by-step thinking process inside <think>...</think> tags. Put your final numerical answer inside <answer>number</answer> tags at the very end of your response."
    messages = [{"role": "user", "content": prompt}]
    
    import time
    start = time.time()
    
    responses = []
    answers = []
    total_input = 0
    total_output = 0
    
    input_tokens = len(generator.tokenizer.encode(prompt))
    
    for _ in range(num_samples):
        # Sample with temperature 0.7 to generate diverse paths
        resp = generator.generate(messages, temperature=0.7)
        responses.append(resp)
        ans = verifier.extract_numerical_answer(resp)
        answers.append(ans)
        
        total_input += input_tokens
        total_output += len(generator.tokenizer.encode(resp))
        
    latency = time.time() - start
    
    # Filter out None answers and run majority vote
    valid_answers = [a for a in answers if a is not None]
    if valid_answers:
        counter = collections.Counter(valid_answers)
        majority_ans = counter.most_common(1)[0][0]
    else:
        majority_ans = None
        
    true_ans = verifier.extract_numerical_answer(ground_truth)
    is_correct = False
    if majority_ans is not None and true_ans is not None and abs(majority_ans - true_ans) < 1e-2:
        is_correct = True
        
    return {
        "responses": responses,
        "answers": answers,
        "pred_ans": majority_ans,
        "true_ans": true_ans,
        "correct": is_correct,
        "metrics": {
            "latency": latency,
            "input_tokens": total_input,
            "output_tokens": total_output,
            "total_tokens": total_input + total_output
        }
    }

def main():
    args = parse_args()
    
    print("Loading GSM8K dataset...")
    # GSM8K main test split is standard for evaluations
    dataset = load_dataset("gsm8k", "main", split=f"test[:{args.limit}]")
    
    print(f"Initializing Generator ({args.model_name})...")
    generator = GeneratorLLM(model_name=args.model_name, use_cpu=args.use_cpu)
    verifier = VerifierEngine()
    router = VeriSolveRouter(generator, verifier)
    
    results = {
        "metadata": {
            "model_name": args.model_name,
            "limit": args.limit,
            "max_turns": args.max_turns,
            "require_code": args.require_code
        },
        "single_pass": {"correct": 0, "total_latency": 0.0, "total_tokens": 0, "samples": []},
        "self_correction": {"correct": 0, "total_latency": 0.0, "total_tokens": 0, "samples": []},
        "self_consistency": {"correct": 0, "total_latency": 0.0, "total_tokens": 0, "samples": []}
    }
    
    print(f"Starting evaluation on {args.limit} samples...")
    for idx, item in enumerate(tqdm(dataset)):
        problem = item["question"]
        ground_truth = item["answer"]
        
        # 1. Single Pass
        print(f"\n--- Item {idx+1}/{args.limit} | Single Pass ---")
        sp_res = evaluate_single_pass(problem, ground_truth, generator, verifier)
        results["single_pass"]["samples"].append({
            "problem": problem,
            "ground_truth": ground_truth,
            "pred_answer": sp_res["pred_ans"],
            "correct": sp_res["correct"],
            "metrics": sp_res["metrics"]
        })
        if sp_res["correct"]:
            results["single_pass"]["correct"] += 1
        results["single_pass"]["total_latency"] += sp_res["metrics"]["latency"]
        results["single_pass"]["total_tokens"] += sp_res["metrics"]["total_tokens"]
        
        # 2. Self-Consistency (Majority Voting - 3 paths)
        print(f"--- Item {idx+1}/{args.limit} | Self-Consistency ---")
        sc_res = evaluate_self_consistency(problem, ground_truth, generator, verifier, num_samples=3)
        results["self_consistency"]["samples"].append({
            "problem": problem,
            "ground_truth": ground_truth,
            "pred_answer": sc_res["pred_ans"],
            "correct": sc_res["correct"],
            "metrics": sc_res["metrics"]
        })
        if sc_res["correct"]:
            results["self_consistency"]["correct"] += 1
        results["self_consistency"]["total_latency"] += sc_res["metrics"]["latency"]
        results["self_consistency"]["total_tokens"] += sc_res["metrics"]["total_tokens"]

        # 3. VeriSolve Self-Correction
        print(f"--- Item {idx+1}/{args.limit} | VeriSolve Self-Correction ---")
        verisolve_res = router.solve(
            problem, 
            ground_truth=ground_truth, 
            max_turns=args.max_turns, 
            require_code=args.require_code
        )
        
        # We verify final correct answer
        pred_ans = verifier.extract_numerical_answer(verisolve_res["final_response"])
        true_ans = verifier.extract_numerical_answer(ground_truth)
        is_correct = False
        if pred_ans is not None and true_ans is not None and abs(pred_ans - true_ans) < 1e-2:
            is_correct = True
            
        results["self_correction"]["samples"].append({
            "problem": problem,
            "ground_truth": ground_truth,
            "pred_answer": pred_ans,
            "correct": is_correct,
            "turns_taken": verisolve_res["turns_taken"],
            "success_verified": verisolve_res["success"],
            "metrics": verisolve_res["metrics"]
        })
        if is_correct:
            results["self_correction"]["correct"] += 1
        results["self_correction"]["total_latency"] += verisolve_res["metrics"]["total_latency_seconds"]
        results["self_correction"]["total_tokens"] += verisolve_res["metrics"]["total_tokens"]
        
    # Print results summary
    print("\n================ EVALUATION SUMMARY ================")
    for config_name in ["single_pass", "self_consistency", "self_correction"]:
        correct_cnt = results[config_name]["correct"]
        total = args.limit
        acc = (correct_cnt / total) * 100 if total > 0 else 0
        avg_lat = results[config_name]["total_latency"] / total if total > 0 else 0
        avg_tok = results[config_name]["total_tokens"] / total if total > 0 else 0
        print(f"{config_name.upper():<20} | Accuracy: {acc:6.2f}% | Avg Latency: {avg_lat:5.2f}s | Avg Tokens: {avg_tok:6.1f}")
    print("====================================================")
    
    with open(args.output_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {args.output_file}")

if __name__ == "__main__":
    main()
