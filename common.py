import torch

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"


# Load tokenizer
def get_tokenizer(path=MODEL_ID):

    tokenizer = AutoTokenizer.from_pretrained(path)

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    return tokenizer


# Load base model
def load_base():

    # NVIDIA GPU - Kaggle / Colab
    if torch.cuda.is_available():

        print("Using NVIDIA CUDA GPU")

        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            quantization_config=quant,
            torch_dtype=torch.float16,
            device_map={"": 0},
            attn_implementation="eager",
        )

    # Apple Silicon GPU - MacBook
    elif torch.backends.mps.is_available():

        print("Using Apple Silicon GPU (MPS)")

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float16,
            attn_implementation="eager",
        ).to("mps")

    # CPU fallback
    else:

        print("Using CPU")

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float32,
            attn_implementation="eager",
        ).to("cpu")

    return model


# Generate model response
def generate_answer(
    model,
    tokenizer,
    messages,
    max_new_tokens=256
):

    model.eval()

    input_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(model.device)

    attention_mask = torch.ones_like(input_ids)

    with torch.inference_mode():

        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tokenizer.pad_token_id,
        )

    answer_ids = output[0, input_ids.shape[1]:]

    return tokenizer.decode(
        answer_ids,
        skip_special_tokens=True
    ).strip()