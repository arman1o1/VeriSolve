"""Multi-turn self-correction orchestrator pairing a generator with a verifier."""

from __future__ import annotations

import logging
import time
from typing import Any

from verisolve.engine import VerifierEngine
from verisolve.types import GeneratorBackend, Message

logger = logging.getLogger(__name__)


class VeriSolveRouter:
    """Orchestrate iterative generate-verify-correct loops."""

    def __init__(self, generator: GeneratorBackend, verifier: VerifierEngine) -> None:
        self.generator = generator
        self.verifier = verifier

    def get_initial_prompt(self, problem: str, *, require_code: bool = False) -> str:
        """Build the initial prompt instructing formatting and optional Python verification."""
        if require_code:
            return (
                f"Problem:\n{problem}\n\n"
                "Please solve this problem step-by-step. To verify your solution, write a clean Python code block "
                "enclosed in ```python ... ``` at the end. The code should contain assertion checks to verify "
                "the mathematical correctness of your solution. If any assertion fails, the code will crash "
                "indicating an incorrect step. Finally, output your numerical answer inside <answer>number</answer> tags.\n"
                "Format details:\n"
                "- Use <think>...</think> for reasoning steps.\n"
                "- Provide python code to double-check calculations.\n"
                "- Conclude with <answer>final_number</answer>."
            )
        return (
            f"Problem:\n{problem}\n\n"
            "Please solve this problem step-by-step. Put your step-by-step thinking process inside <think>...</think> tags. "
            "Put your final numerical answer inside <answer>number</answer> tags at the very end of your response."
        )

    def solve(
        self,
        problem: str,
        *,
        ground_truth: str | None = None,
        max_turns: int = 3,
        require_code: bool = False,
        correction_temperature: float = 0.5,
    ) -> dict[str, Any]:
        """Execute the iterative self-correction loop.

        Returns a dictionary with ``final_response``, ``success``, ``turns_taken``,
        ``history``, ``verifier_feedback``, and ``metrics``.
        """
        if max_turns < 1:
            raise ValueError("max_turns must be at least 1.")

        initial_prompt = self.get_initial_prompt(problem, require_code=require_code)
        messages: list[Message] = [Message(role="user", content=initial_prompt)]

        start_time = time.perf_counter()
        turns_taken = 0
        success = False
        new_input_tokens = self.generator.count_tokens(initial_prompt)
        billed_input_tokens = 0
        total_output_tokens = 0
        history: list[Message] = []
        last_response = ""
        verifier_feedback = ""

        for turn in range(max_turns):
            turns_taken += 1
            logger.debug("Turn %d of max %d", turns_taken, max_turns)

            # Account for full conversation context sent to the model on this turn
            billed_input_tokens += sum(self.generator.count_tokens(m["content"]) for m in messages)

            temp = 0.0 if turn == 0 else correction_temperature
            turn_start = time.perf_counter()
            response = self.generator.generate(messages, temperature=temp)
            turn_latency = time.perf_counter() - turn_start

            resp_tokens = self.generator.count_tokens(response)
            total_output_tokens += resp_tokens
            last_response = response
            logger.debug("Generated %d tokens in %.2fs", resp_tokens, turn_latency)

            assistant_msg = Message(role="assistant", content=response)
            messages.append(assistant_msg)
            history.append(assistant_msg)

            is_valid, feedback_msg = self.verifier.verify(problem, response, ground_truth)
            verifier_feedback = feedback_msg
            logger.debug("Verification result: %s (%s)", is_valid, feedback_msg)

            if is_valid:
                success = True
                break

            if turn < max_turns - 1:
                correction_prompt = (
                    "Verification failed.\n"
                    "Feedback details:\n"
                    f"{feedback_msg}\n\n"
                    "Please review your prior response carefully, correct any errors in code, math reasoning, "
                    "or arithmetic, and write a revised step-by-step solution. "
                    "Conclude again with <answer>final_number</answer>."
                )
                user_msg = Message(role="user", content=correction_prompt)
                messages.append(user_msg)
                history.append(user_msg)
                new_input_tokens += self.generator.count_tokens(correction_prompt)

        total_latency = time.perf_counter() - start_time

        return {
            "final_response": last_response,
            "success": success,
            "turns_taken": turns_taken,
            "history": history,
            "verifier_feedback": verifier_feedback,
            "metrics": {
                "total_latency_seconds": total_latency,
                "input_tokens": new_input_tokens,
                "billed_input_tokens": billed_input_tokens,
                "output_tokens": total_output_tokens,
                "total_tokens": billed_input_tokens + total_output_tokens,
            },
        }
