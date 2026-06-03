import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

class GeneratorLLM:
    def __init__(self, model_name="Qwen/Qwen2.5-1.5B-Instruct", use_cpu=False, load_in_4bit=False):
        self.model_name = model_name
        self.use_cpu = use_cpu
        self.load_in_4bit = load_in_4bit
        
        print(f"Loading tokenizer for {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        print(f"Loading model {model_name}...")
        if use_cpu:
            device_map = None
            torch_dtype = torch.float32
            bnb_config = None
        else:
            device_map = "auto"
            torch_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
            
            if load_in_4bit:
                print("Configuring 4-bit BitsAndBytes quantization (QLoRA)...")
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch_dtype
                )
            else:
                bnb_config = None

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map=device_map,
            torch_dtype=torch_dtype,
            trust_remote_code=True
        )
        self.model.eval()

    def generate(self, messages, max_new_tokens=512, temperature=0.7, top_p=0.9):
        """
        Generate text response for given list of chat messages.
        messages format: [{"role": "user", "content": "..."}] or with assistant history.
        """
        formatted_prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        inputs = self.tokenizer(formatted_prompt, return_tensors="pt").to(self.model.device)
        
        # Determine sampling parameters
        do_sample = temperature > 0.0
        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "do_sample": do_sample
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p
            
        with torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)
            
        # Decode only the newly generated tokens
        gen_ids = outputs[0][inputs.input_ids.shape[1]:]
        gen_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        return gen_text
