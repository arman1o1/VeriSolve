import time
from generator import GeneratorLLM
from verifier import VerifierEngine

class VeriSolveRouter:
    def __init__(self, generator: GeneratorLLM, verifier: VerifierEngine):
        self.generator = generator
        self.verifier = verifier

    def get_initial_prompt(self, problem, require_code=False):
        """
        Formulate initial prompt instructing formatting constraints.
        If require_code is True, we enforce embedding python verification script.
        """
        if require_code:
            prompt = (
                f"Problem:\n{problem}\n\n"
                f"Please solve this problem step-by-step. To verify your solution, write a clean Python code block "
                f"enclosed in ```python ... ``` at the end. The code should contain assertion checks to verify "
                f"the mathematical correctness of your solution. If any assertion fails, the code will crash "
                f"indicating an incorrect step. Finally, output your numerical answer inside <answer>number</answer> tags.\n"
                f"Format details:\n"
                f"- Use <think>...</think> for reasoning steps.\n"
                f"- Provide python code to double-check calculations.\n"
                f"- Conclude with <answer>final_number</answer>."
            )
        else:
            prompt = (
                f"Problem:\n{problem}\n\n"
                f"Please solve this problem step-by-step. Put your step-by-step thinking process inside <think>...</think> tags. "
                f"Put your final numerical answer inside <answer>number</answer> tags at the very end of your response."
            )
        return prompt

    def solve(self, problem, ground_truth=None, max_turns=3, require_code=False):
        """
        Execute the self-correction loop.
        Returns:
            dict containing:
                "final_response": text response of the last turn,
                "history": list of messages exchanged,
                "success": bool indicating if verification passed,
                "turns_taken": int,
                "metrics": dict with token counts and latency
        """
        messages = [
            {"role": "user", "content": self.get_initial_prompt(problem, require_code=require_code)}
        ]
        
        start_time = time.time()
        turns_taken = 0
        success = False
        total_input_tokens = 0
        total_output_tokens = 0
        history = []
        last_response = ""
        verifier_feedback = ""

        # Let's count initial input tokens
        tokenizer = self.generator.tokenizer
        initial_prompt_tokens = len(tokenizer.encode(messages[0]["content"]))
        total_input_tokens += initial_prompt_tokens

        for turn in range(max_turns):
            turns_taken += 1
            print(f"  --- Turn {turns_taken} of max {max_turns} ---")
            
            # 1. Generate response from the LLM
            # Set temperature higher for later correction turns to encourage exploration/self-correction
            temp = 0.0 if turn == 0 else 0.5
            
            turn_start = time.time()
            response = self.generator.generate(messages, temperature=temp)
            turn_latency = time.time() - turn_start
            
            # Track response tokens
            resp_tokens = len(tokenizer.encode(response))
            total_output_tokens += resp_tokens
            
            last_response = response
            print(f"  LLM Generated {resp_tokens} tokens in {turn_latency:.2f}s.")
            
            # Save history
            messages.append({"role": "assistant", "content": response})
            history.append({"role": "assistant", "content": response})
            
            # 2. Verify response
            is_valid, feedback_msg = self.verifier.verify(problem, response, ground_truth)
            verifier_feedback = feedback_msg
            print(f"  Verification result: {is_valid} ({feedback_msg})")
            
            if is_valid:
                success = True
                break
                
            # 3. If failed and we have turns left, append feedback to conversation
            if turn < max_turns - 1:
                correction_prompt = (
                    f"Verification failed.\n"
                    f"Feedback details:\n"
                    f"{feedback_msg}\n\n"
                    f"Please review your prior response carefully, correct any errors in code, math reasoning, or arithmetic, "
                    f"and write a revised step-by-step solution. Conclude again with <answer>final_number</answer>."
                )
                messages.append({"role": "user", "content": correction_prompt})
                history.append({"role": "user", "content": correction_prompt})
                
                # Count feedback input tokens
                fb_tokens = len(tokenizer.encode(correction_prompt))
                total_input_tokens += fb_tokens
                
        total_latency = time.time() - start_time
        
        return {
            "final_response": last_response,
            "success": success,
            "turns_taken": turns_taken,
            "history": history,
            "verifier_feedback": verifier_feedback,
            "metrics": {
                "total_latency_seconds": total_latency,
                "input_tokens": total_input_tokens,
                "output_tokens": total_output_tokens,
                "total_tokens": total_input_tokens + total_output_tokens
            }
        }
