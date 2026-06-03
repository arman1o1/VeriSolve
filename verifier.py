import re
import sys
import io
import traceback
import sympy

class VerifierEngine:
    def __init__(self):
        pass

    def extract_numerical_answer(self, text):
        """
        Extract numerical answer. Looks for:
        1. <answer>value</answer>
        2. \boxed{value}
        3. #### value (GSM8K style)
        4. Last number in text (fallback)
        """
        if not text:
            return None
        
        # 1. Check <answer> tag
        match = re.search(r"<answer>\s*(-?\d+(?:\.\d+)?)\s*</answer>", text, re.IGNORECASE)
        if match:
            try:
                return float(match.group(1).replace(",", ""))
            except ValueError:
                pass
                
        # 2. Check \boxed{}
        match = re.search(r"\\boxed\{\s*(-?\d+(?:\.\d+)?)\s*\}", text)
        if match:
            try:
                return float(match.group(1).replace(",", ""))
            except ValueError:
                pass

        # 3. Check GSM8K marker
        match = re.search(r"####\s*(-?\d+(?:\.\d+)?)", text)
        if match:
            try:
                return float(match.group(1).replace(",", ""))
            except ValueError:
                pass
                
        # 4. Fallback to last number in the generated text
        numbers = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
        if numbers:
            try:
                return float(numbers[-1])
            except ValueError:
                pass
                
        return None

    def extract_code(self, text):
        """
        Extracts the first python code block from the text.
        """
        if not text:
            return None
        match = re.search(r"```python\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1)
        return None

    def run_code_sandbox(self, code, timeout_seconds=2):
        """
        Executes Python code in a restricted local sandbox with a timeout and AST security checks.
        Captures output, errors, and return values.
        """
        if not code:
            return False, "No Python code found to run."

        import threading
        import ast

        # AST safety check to prevent attribute crawling/sandbox escape (double underscores)
        try:
            tree = ast.parse(code)
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
                    return False, "SecurityError: Double underscores (__) are restricted in the sandbox."
                if isinstance(node, ast.Name) and node.id.startswith("__"):
                    return False, "SecurityError: Double underscores (__) are restricted in the sandbox."
        except SyntaxError as se:
            return False, f"SyntaxError: {str(se)}"

        # Setup standard output redirect
        stdout_capture = io.StringIO()
        stderr_capture = io.StringIO()
        
        # Create a restricted global namespace
        # We allow standard mathematical functions and safe libraries
        safe_globals = {
            "__builtins__": {
                "abs": abs, "all": all, "any": any, "bin": bin, "bool": bool,
                "dict": dict, "divmod": divmod, "enumerate": enumerate, "filter": filter,
                "float": float, "format": format, "hash": hash, "hex": hex, "int": int,
                "len": len, "list": list, "map": map, "max": max, "min": min,
                "next": next, "oct": oct, "pow": pow, "print": print, "range": range,
                "reversed": reversed, "round": round, "set": set, "slice": slice,
                "sorted": sorted, "str": str, "sum": sum, "tuple": tuple, "zip": zip,
                "ValueError": ValueError, "TypeError": TypeError, "IndexError": IndexError,
                "KeyError": KeyError, "AssertionError": AssertionError, "ZeroDivisionError": ZeroDivisionError
            },
            "math": __import__("math"),
            "sympy": sympy,
            "re": re
        }
        
        local_vars = {}
        exec_result = {"success": True, "error_msg": "", "stdout": "", "stderr": ""}

        def execute():
            old_stdout = sys.stdout
            old_stderr = sys.stderr
            sys.stdout = stdout_capture
            sys.stderr = stderr_capture
            try:
                compiled_code = compile(code, "<sandbox>", "exec")
                exec(compiled_code, safe_globals, local_vars)
            except AssertionError as ae:
                exec_result["success"] = False
                tb = traceback.extract_tb(sys.exc_info()[2])
                line_no = tb[-1].lineno if tb else "unknown"
                exec_result["error_msg"] = f"AssertionError on line {line_no}: {str(ae) or 'Assertion failed'}"
            except Exception as e:
                exec_result["success"] = False
                tb = traceback.extract_tb(sys.exc_info()[2])
                line_no = tb[-1].lineno if tb else "unknown"
                exec_result["error_msg"] = f"RuntimeError [{type(e).__name__}] on line {line_no}: {str(e)}"
            finally:
                sys.stdout = old_stdout
                sys.stderr = old_stderr
                exec_result["stdout"] = stdout_capture.getvalue()
                exec_result["stderr"] = stderr_capture.getvalue()

        exec_thread = threading.Thread(target=execute)
        exec_thread.daemon = True
        exec_thread.start()
        exec_thread.join(timeout=timeout_seconds)

        if exec_thread.is_alive():
            return False, f"TimeoutError: Execution exceeded time limit of {timeout_seconds} seconds."

        if not exec_result["success"]:
            full_feedback = f"{exec_result['error_msg']}\nStdout:\n{exec_result['stdout']}\nStderr:\n{exec_result['stderr']}"
            return False, full_feedback.strip()

        return True, exec_result["stdout"].strip()


    def verify_symbolic(self, expr_str1, expr_str2):
        """
        Verify if two math expressions are symbolically equivalent.
        e.g. (x - y)*(x + y) and x**2 - y**2
        """
        try:
            expr1 = sympy.simplify(expr_str1)
            expr2 = sympy.simplify(expr_str2)
            # Check if difference simplifies to zero
            diff = sympy.simplify(expr1 - expr2)
            return diff == 0
        except Exception as e:
            return False

    def verify(self, problem, generation, ground_truth=None):
        """
        Main verify router.
        1. If Python code exists, run code block. If code output violates assertions, return False with details.
        2. If a symbolic expression is expected (e.g. algebra problem), verify symbol equivalence with SymPy.
        3. If a numerical answer is expected, verify numerical equivalence.
        
        Returns: (is_valid, feedback_msg)
        """
        # A. Check if the model generated Python code to verify constraints
        code = self.extract_code(generation)
        if code:
            code_success, code_output = self.run_code_sandbox(code)
            if not code_success:
                # Feedback includes the precise runtime error or assertion failure
                feedback = (
                    f"Verification code execution failed.\n"
                    f"Error Details:\n{code_output}\n"
                    f"Please correct the error, revise your logical steps, and generate a new corrected solution."
                )
                return False, feedback
            
            # If code runs successfully, check if it also has a numerical answer matching the expectation
            if ground_truth is not None:
                pred_ans = self.extract_numerical_answer(generation)
                true_ans = self.extract_numerical_answer(ground_truth)
                if pred_ans is not None and true_ans is not None:
                    if abs(pred_ans - true_ans) > 1e-2:
                        feedback = (
                            f"The code ran successfully but the final answer ({pred_ans}) does not match the expected constraints. "
                            f"Double-check your calculations, reasoning steps, and make sure the logic matches the problem statement."
                        )
                        return False, feedback
            return True, "Verification succeeded."

        # B. No Python code, perform symbolic or numerical verification
        if ground_truth is not None:
            # Extract numerical values
            pred_ans = self.extract_numerical_answer(generation)
            true_ans = self.extract_numerical_answer(ground_truth)
            
            if pred_ans is not None and true_ans is not None:
                if abs(pred_ans - true_ans) < 1e-2:
                    return True, "Numerical verification succeeded."
                else:
                    return False, f"Numerical answer {pred_ans} is incorrect. The expected constraints or value was not met."
            
            # Fallback to symbolic check if expressions can be parsed
            # (Remove common words and try to parse variables)
            try:
                # Basic cleanup of expressions from sentences
                clean_gen = generation.split("####")[-1].strip() if "####" in generation else generation.strip()
                clean_gt = ground_truth.split("####")[-1].strip() if "####" in ground_truth else ground_truth.strip()
                if self.verify_symbolic(clean_gen, clean_gt):
                    return True, "Symbolic verification succeeded."
            except Exception:
                pass
                
            return False, "Could not extract or verify a valid final answer matching constraints. Please format your final answer clearly."
            
        # If no ground truth is provided, but there are format rules (e.g. reasoning tags)
        # Check formatting constraints
        if "<think>" in generation and "</think>" not in generation:
            return False, "Malformed reflection tags: Opened <think> tag but did not close with </think> tag."
        if "<answer>" in generation and "</answer>" not in generation:
            return False, "Malformed answer tags: Opened <answer> tag but did not close with </answer> tag."
            
        return True, "No verification targets violated."
