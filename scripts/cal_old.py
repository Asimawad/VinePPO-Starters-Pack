# test_oracle.py (with few-shot prompting)
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import textwrap
import json

# --- Configuration ---
# Change this to any model you want to test. Start with Qwen, then try Mistral or Llama.
CAL_MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"
FEW_SHOT_PATH = "cal_few_shot_examples.json" # The path to your examples
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- Build the Few-Shot Prompt ---
# This replicates the logic from your CALOracle class, now with examples
def get_cal_prompt(question: str, correct_solution: str, incorrect_solution: str, few_shot_examples: list) -> str:
    system_prompt_text = (
        "You are a meticulous Credit Assignment model (CAL). Your job is to identify the single sentence "
        "in the 'Incorrect Solution' that represents the first logical divergence from the 'Correct Solution'.\n\n"
        "Your output should ONLY be the divergent sentence — do NOT explain or reword."
    )

    # --- Construct the few-shot user prompt ---
    prompt_parts = []
    
    # Add the few-shot examples first
    for ex in few_shot_examples:
        prompt_parts.append(
            f"Question: {ex['question']}\n"
            f"Correct Solution: {ex['correct_solution']}\n"
            f"Incorrect Solution: {ex['incorrect_solution']}\n"
            f"Error Segment: {ex['error_segment']}"
        )
    
    # Add the final query that the model needs to answer
    prompt_parts.append(
        f"Question: {question}\n"
        f"Correct Solution: {correct_solution}\n"
        f"Incorrect Solution: {incorrect_solution}\n"
        f"Error Segment:"
    )

    # Join all parts with a separator
    user_content = "\n\n---\n\n".join(prompt_parts)

    # Use the model's chat template
    messages = [
        {"role": "system", "content": system_prompt_text},
        {"role": "user", "content": user_content},
    ]
    
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


# --- Main Test Function ---
def test_oracle(question: str, correct_solution: str, incorrect_solution: str, few_shot_examples: list):
    """
    Tests the CAL model on a single example and analyzes the output.
    """
    print("-" * 80)
    print(f"Testing with Question: {question}")
    print("-" * 80)
    
    full_prompt = get_cal_prompt(question, correct_solution, incorrect_solution, few_shot_examples)
    inputs = tokenizer(full_prompt, return_tensors="pt").to(DEVICE)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    full_output = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    
    try:
        raw_generation = full_output.split("Error Segment:")[-1] 
        generated_segment = raw_generation.split("assistant\n")[-1].strip()
    except IndexError:
        generated_segment = "!! PARSING FAILED !!"

    print(textwrap.fill(f"INCORRECT SOLUTION (Input): '{incorrect_solution}'", width=80))
    print("\n" + "="*30 + " ANALYSIS " + "="*30)
    print(f"CAL PRODUCED SEGMENT: '{generated_segment}'")

    if generated_segment in incorrect_solution:
        print("\n✅ VERDICT: SUCCESS! The generated segment is a verbatim substring of the input.")
    else:
        print("\n❌ VERDICT: FAILURE! The generated segment is NOT a verbatim substring.")
    print("="*72 + "\n")


if __name__ == "__main__":
    # --- A quick note on the model name ---
    # The log shows you are loading "meta-llama/Llama-3.1-8B-Instruct".
    # This is a newer, slightly different model than "Llama-3-8B-Instruct".
    # This is perfectly fine, just be aware of which one you're using! The fix is the same.
    print(f"Loading model: {CAL_MODEL_NAME} to device: {DEVICE}")
    tokenizer = AutoTokenizer.from_pretrained(CAL_MODEL_NAME)
    
    # --- APPLY THE FIX HERE ---
    model = AutoModelForCausalLM.from_pretrained(
        CAL_MODEL_NAME,
        low_cpu_mem_usage=True, # This is the key to preventing the OOM kill
        torch_dtype=torch.bfloat16, # Recommended for faster loading and inference
        device_map="auto" # Let accelerate handle placing the model on the GPU
    )
    model.eval()

    # Load the few-shot examples from the JSON file
    try:
        with open(FEW_SHOT_PATH, "r") as f:
            few_shot_examples = json.load(f)
        print(f"Successfully loaded {len(few_shot_examples)} few-shot examples.")
    except FileNotFoundError:
        print(f"Warning: Could not find '{FEW_SHOT_PATH}'. Running without few-shot examples.")
        few_shot_examples = []


    # --- Test Cases ---
    q1 = "How many days are in June and July?"
    corr1 = "June has 30 days, July has 31 days. The total is 61."
    incorr1 = "June has 30 days, July has 30 days. The total is 60."
    test_oracle(q1, corr1, incorr1, few_shot_examples)

    q2 = "Ashton had 28 pencils. He gave 6 to his brother. How many pencils does he have left?"
    corr2 = "Ashton has 28 - 6 = 22 pencils left."
    incorr2 = "To find the answer we subtract the pencils given away. Ashton had 28 pencils - 6 = 23 pencils. Therefore, the final answer is 23."
    test_oracle(q2, corr2, incorr2, few_shot_examples)

    q3 = "What is the capital of France?"
    corr3 = "The capital of France is Paris."
    incorr3 = "The capital of France is Lyon. This is a common mistake."
    test_oracle(q3, corr3, incorr3, few_shot_examples)