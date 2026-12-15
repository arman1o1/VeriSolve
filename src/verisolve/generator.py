"""Hugging Face Transformers LLM generation backend."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

from verisolve.types import Message

logger = logging.getLogger(__name__)


class GeneratorLLM:
    """Hugging Face causal LM wrapper conforming to :class:`verisolve.types.GeneratorBackend`."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
        *,
        use_cpu: bool = False,
        load_in_4bit: bool = False,
        trust_remote_code: bool = False,
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        except ImportError as exc:
            raise ImportError(
                'Hugging Face dependencies are not installed. Install them with: pip install "verisolve[hf]"'
            ) from exc

        self._torch: Any = torch
        self.model_name = model_name
        self.use_cpu = use_cpu
        self.load_in_4bit = load_in_4bit
        self.trust_remote_code = trust_remote_code

        logger.info("Loading tokenizer for %s", model_name)
        self.tokenizer: Any = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=trust_remote_code
        )
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        logger.info("Loading model %s", model_name)
        if use_cpu:
            device_map: str | None = None
            torch_dtype = torch.float32
            bnb_config = None
        else:
            device_map = "auto"
            torch_dtype = (
                torch.bfloat16
                if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
                else torch.float16
            )
            if load_in_4bit:
                logger.info("Configuring 4-bit BitsAndBytes quantization")
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch_dtype,
                )
            else:
                bnb_config = None

        self.model: Any = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map=device_map,
            torch_dtype=torch_dtype,
            trust_remote_code=trust_remote_code,
        )
        self.model.eval()

    def count_tokens(self, text: str) -> int:
        """Return token count using the loaded Hugging Face tokenizer."""
        return len(self.tokenizer.encode(text))

    def generate(
        self,
        messages: Sequence[Message],
        *,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> str:
        """Generate a response for a sequence of chat messages."""
        formatted_prompt = self.tokenizer.apply_chat_template(
            list(messages),
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(formatted_prompt, return_tensors="pt").to(self.model.device)

        do_sample = temperature > 0.0
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "do_sample": do_sample,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p

        with self._torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)

        gen_ids = outputs[0][inputs.input_ids.shape[1] :]
        return str(self.tokenizer.decode(gen_ids, skip_special_tokens=True))
