import unittest
from verifier import VerifierEngine

class TestVerifierEngine(unittest.TestCase):
    def setUp(self):
        self.verifier = VerifierEngine()

    def test_numerical_answer_extraction(self):
        self.assertEqual(self.verifier.extract_numerical_answer("The result is <answer>42</answer>"), 42.0)
        self.assertEqual(self.verifier.extract_numerical_answer("The result is \boxed{3.14}"), 3.14)
        self.assertEqual(self.verifier.extract_numerical_answer("The result is #### -5"), -5.0)
        self.assertEqual(self.verifier.extract_numerical_answer("The answer is 1,234.56"), 1234.56)

    def test_code_extraction(self):
        text = """
Some description here.
```python
def check():
    assert 2 + 2 == 4
```
Concluding text.
"""
        code = self.verifier.extract_code(text)
        self.assertIsNotNone(code)
        self.assertIn("assert 2 + 2 == 4", code)

    def test_run_code_sandbox_success(self):
        code = """
x = 5
y = 10
assert x + y == 15
print("All matched!")
"""
        success, output = self.verifier.run_code_sandbox(code)
        self.assertTrue(success)
        self.assertEqual(output, "All matched!")

    def test_run_code_sandbox_assertion_failure(self):
        code = """
x = 5
assert x == 10
"""
        success, output = self.verifier.run_code_sandbox(code)
        self.assertFalse(success)
        self.assertIn("AssertionError", output)

    def test_run_code_sandbox_runtime_error(self):
        code = """
x = 1 / 0
"""
        success, output = self.verifier.run_code_sandbox(code)
        self.assertFalse(success)
        self.assertIn("ZeroDivisionError", output)

    def test_symbolic_verification(self):
        # Equivalent algebraic representations
        self.assertTrue(self.verifier.verify_symbolic("(x - y)*(x + y)", "x**2 - y**2"))
        self.assertTrue(self.verifier.verify_symbolic("sin(x)**2 + cos(x)**2", "1"))
        self.assertFalse(self.verifier.verify_symbolic("x + y", "x - y"))

    def test_run_code_sandbox_timeout(self):
        code = """
x = 0
while True:
    x += 1
"""
        # Execute with 0.5s timeout
        success, output = self.verifier.run_code_sandbox(code, timeout_seconds=0.5)
        self.assertFalse(success)
        self.assertIn("TimeoutError", output)


    def test_run_code_sandbox_security_escape(self):
        code = """
# Attempt subclass walking escape
().__class__.__base__.__subclasses__()
"""
        success, output = self.verifier.run_code_sandbox(code)
        self.assertFalse(success)
        self.assertIn("SecurityError", output)

if __name__ == "__main__":
    unittest.main()

