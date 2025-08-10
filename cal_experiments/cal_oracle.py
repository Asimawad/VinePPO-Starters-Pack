# cal_experiments/cal_oracle.py
from understand_r1_zero.math_grader import boxed_reward_fn
from oat.oracles.base import RewardOracleBase


import os
import json
import logging
import torch
import numpy as np

from typing import List, Tuple, Dict, Any

from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

# --- Thread-safe rule-based grading -----------------------------------------
from concurrent.futures import ProcessPoolExecutor, TimeoutError

# ➊  Module-level singleton pool – 1 worker is enough
_RULE_GRADE_POOL = ProcessPoolExecutor(max_workers=1)

def _grade_safe(model_ans, gt_ans, timeout_s=1, fast=False):
    """
    Run math_grader.grade() in a *separate process* so we can still
    enforce a wall-clock timeout even when CALOracle is executed from
    a Launchpad worker thread (where SIGALRM is disallowed).
    """
    from understand_r1_zero.math_grader import grade
    fut = _RULE_GRADE_POOL.submit(grade, model_ans, gt_ans, fast)
    try:
        return fut.result(timeout=timeout_s)
    except TimeoutError:
        # If LaTeX comparison hangs, treat as incorrect but keep going
        return False
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
def _thread_safe_boxed_reward_fn(model_ans, gt_ans, fast=False):
    """
    Drop-in replacement for `boxed_reward_fn` that is safe in worker threads.
    Calls `_grade_safe`, which runs `math_grader.grade` in a separate process.
    Returns the same tuple API: (is_correct, reward).
    """
    is_correct = _grade_safe(model_ans, gt_ans, timeout_s=1, fast=fast)
    return is_correct, 1.0 if is_correct else 0.0
# ---------------------------------------------------------------------------

log = logging.getLogger(__name__)

class CALOracle(RewardOracleBase):
    def __init__(
        self,
        cal_model_name: str,
        few_shot_path: str,
        negative_reward: float = -1.0,
    ):
        """
        Credit Assignment Oracle using a local HuggingFace model.

        Args:
            cal_model_name (str): HuggingFace model name.
            few_shot_path (str): Path to JSON file of few-shot examples.
            negative_reward (float): Reward for incorrect answers.
        """
        super().__init__()
        self.negative_reward = negative_reward
        self.rule_based_checker = _thread_safe_boxed_reward_fn

        # Load local HF model and tokenizer
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(cal_model_name)
        self.model = AutoModelForCausalLM.from_pretrained(cal_model_name).to(self.device)
        self.model.eval()

        # Adding quantization, might affect model behaviour
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16
        )

        use_quantization = "8B" in cal_model_name or "7B" in cal_model_name # Simple heuristic

        if use_quantization:
            log.info(f"Loading large model {cal_model_name} with 4-bit quantization.")
            self.model = AutoModelForCausalLM.from_pretrained(
                cal_model_name,
                quantization_config=quantization_config,
                device_map="auto",  # Handles GPU placement automatically
                low_cpu_mem_usage=True # Prevents RAM OOM kills
            )
        else:
            log.info(f"Loading small model {cal_model_name} without quantization.")
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model = AutoModelForCausalLM.from_pretrained(cal_model_name).to(self.device)

        self.model.eval()

        self.tokenizer = AutoTokenizer.from_pretrained(cal_model_name)

        # Load few-shot examples
        self.few_shot_examples = []
        self.system_prompt_text = ""
        if few_shot_path:
            with open(few_shot_path, "r") as f:
                self.few_shot_examples = json.load(f)
                self.system_prompt_text = self._build_system_prompt_text()

        # Optional: in-memory cache
        self.cache = {}

        log.info(f"[CALOracle] Loaded model: {cal_model_name}")
        log.info(f"[CALOracle] Few-shot examples loaded: {len(self.few_shot_examples)}")

    def _build_system_prompt_text(self) -> str:
        """Builds few-shot prompt instruction."""
        parts = [
            "You are a meticulous Credit Assignment model (CAL). Your job is to identify the single sentence in the 'Incorrect Solution' that represents the first logical divergence from the 'Correct Solution'.",
            "Your output should ONLY be the divergent sentence — do NOT explain or reword.",
            "\nExamples:"
        ]
        for ex in self.few_shot_examples:
            parts.extend([
                "\n---",
                f"Question: {ex['question']}",
                f"Correct Solution: {ex['correct_solution']}",
                f"Incorrect Solution: {ex['incorrect_solution']}",
                f"Error Segment: {ex['error_segment']}"
            ])
        parts.append("\n---")
        parts.append("Now, for this input, only provide the Error Segment.")
        return "\n".join(parts)

    def get_error_segment(self, question: str, correct_solution: str, incorrect_solution: str) -> str:
        cache_key = f"{question}::{incorrect_solution}"
        if cache_key in self.cache:
            return self.cache[cache_key]

        user_prompt = (
            f"Question: {question}\n"
            f"Correct Solution: {correct_solution}\n"
            f"Incorrect Solution: {incorrect_solution}\n"
            f"Error Segment:"
        )

        # Use minimal prompt if few-shot examples are not loaded
        full_prompt = self.system_prompt_text + "\n" + user_prompt if self.system_prompt_text else user_prompt

        inputs = self.tokenizer(full_prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=64,
                do_sample=False,
                temperature=0.0,
                pad_token_id=self.tokenizer.eos_token_id
            )

        decoded = self.tokenizer.decode(output[0], skip_special_tokens=True)
        result = decoded.split("Error Segment:")[-1].strip()
        self.cache[cache_key] = result
        return result
        
    def get_reward(
        self,
        inputs: List[str],
        responses: List[str],
        references: List[str],
        **kwargs,
    ) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
        """Returns reward for each response and logging info."""
        rewards = []
        infos = []

        for i in range(len(inputs)):
            print(f"[CALOracle] Evaluating example {i + 1}/{len(inputs)}")
            response = responses[i]
            reference = references[i]

            # First: fast rule-based check
            _, initial_reward = self.rule_based_checker(response, reference)

            if initial_reward == 1.0:
                # Correct answer: neutral reward
                rewards.append(0.0)
                infos.append({
                    "cal_error_segment": "",
                    "question": inputs[i],
                    "correct_solution": reference,
                    "incorrect_solution": response,
                    "is_correct": True,
                    "formatted": True
                })
            else:
                # Incorrect: get CAL credit
                segment = self.get_error_segment(inputs[i], reference, response)
                rewards.append(self.negative_reward)
                infos.append({
                    "cal_error_segment": segment,
                    "question": inputs[i],
                    "correct_solution": reference,
                    "incorrect_solution": response,
                    "is_correct": False,
                    "formatted": bool(segment)
                })

        return torch.tensor(rewards, dtype=torch.float32), infos

    def compare(
        self,
        inputs: List[str],
        candidates_A: List[str],
        candidates_B: List[str],
        **kwargs,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """Used for pairwise comparison in evaluation."""
        win_probs = []
        infos = [{} for _ in range(len(inputs))]

        for i in range(len(inputs)):
            _, reward_A = self.rule_based_checker(candidates_A[i], candidates_B[i])
            win_probs.append(reward_A)

        return np.array(win_probs), infos