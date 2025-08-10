# cal_experiments/test_actor_flow.py
# FINAL VERSION - Using a proper instruct model and prompt template

print("--- SCRIPT START ---")

import logging
import os
import torch
import dataclasses
import itertools
import time
import tree
import numpy as np
from unittest.mock import MagicMock
from typing import List, Optional, Literal

from oat.actors.base import ActorBase
from oat.algorithms.ppo import PPOActor, PPOArgs
from oat.types import TrajectoryData
from vllm import SamplingParams

from cal_experiments.cal_oracle import CALOracle

class MockMATHOracle:
    def get_reward(self, **kwargs):
        num_responses = len(kwargs.get("responses", []))
        return torch.ones(num_responses), [{"formatted": True}] * num_responses

@dataclasses.dataclass
class TmpCALArgs(PPOArgs):
    # We will now use a proper prompt template
    prompt_template: Literal["qwen_math", "no", "r1"] = "qwen_math"
    use_cal_credit: bool = True
    cal_model_name: str = "gemini-1.5-flash-latest"
    cal_few_shot_path: str = "scripts/cal_few_shot_examples.json"
    negative_reward: float = -1.0
    verifier_version: str = "fast"
    correct_reward: float = 1.0
    incorrect_reward: float = 0.0

# ### FIX 1 ###: Import the real prompt templates
from train_zero_math import TEMPLATE_FACTORY

# The TmpCalActor class is perfect as is. No changes needed.
class TmpCalActor(PPOActor):
    # ... (the full ornate actor code from before) ...
    def init(self, actor_id: int, save_path: str):
        super().init(actor_id, save_path)
        args: TmpCALArgs = self.args
        self.tokenizer.add_bos_token = True
        if args.use_cal_credit:
            self.oracle = CALOracle(
                cal_model_name=args.cal_model_name, few_shot_path=args.cal_few_shot_path,
                negative_reward=args.negative_reward
            )
        else: self.oracle = MockMATHOracle()

    def step(self, prompts: List[str], formatted_prompts: List[str], references: Optional[List[str]] = None) -> List[TrajectoryData]:
        assert not self.eval_mode
        outputs = self.generate(formatted_prompts, self.sampling_params)
        candidates, prompt_ids, no_eos, resp_ids, resp_logps = [], [], [], [], []
        for out in outputs:
            prompt_ids.append(out.prompt_token_ids)
            cand_i, logps_i, ids_i = [], [], []
            for o in out.outputs:
                cand_i.append(o.text)
                no_eos.append(o.finish_reason == "length")
                ids_i.append(o.token_ids)
                logps_i.append([p[tok].logprob for tok, p in zip(o.token_ids, o.logprobs)])
            candidates.append(cand_i)
            resp_ids.append(ids_i)
            resp_logps.append(logps_i)
        flat_rewards, flat_infos = self.oracle.get_reward(
            inputs=list(itertools.chain.from_iterable(itertools.repeat(p, self.sampling_params.n) for p in prompts)),
            responses=tree.flatten(candidates),
            references=list(itertools.chain.from_iterable(itertools.repeat(r, self.sampling_params.n) for r in references)) if references else None
        )
        rewards = flat_rewards.reshape(len(prompts), self.sampling_params.n)
        infos = np.array(flat_infos, dtype=object).reshape(len(prompts), self.sampling_params.n)
        no_eos = np.array(no_eos).reshape(len(prompts), self.sampling_params.n)
        traj = []
        for i, prompt in enumerate(prompts):
            for j in range(self.sampling_params.n):
                r = 0.0 if no_eos[i, j] else rewards[i, j].item()
                dense_r = [0.0] * len(resp_ids[i][j]); 
                if dense_r: dense_r[-1] = r
                traj.append(
                    TrajectoryData(
                        prompt=prompt, prompt_ids=prompt_ids[i],
                        response=candidates[i][j], response_ids=resp_ids[i][j],
                        response_logprobs=resp_logps[i][j], rewards=dense_r,
                        loss_mask=not no_eos[i, j], info=infos[i, j]
                    )
                )
        return traj


def main():
    print("--- MAIN FUNCTION START ---")
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    # ### FIX 2 ###: Use a proper instruction-tuned model
    model_name = "deepseek-ai/deepseek-coder-1.3b-instruct"
    
    vllm_args = {
        "model": model_name, "seed": 42,
        "tensor_parallel_size": 1, "trust_remote_code": True
    }
    cal_args = TmpCALArgs()
    cal_args.pretrain = vllm_args["model"]
    # Let's reduce the workload for a faster test run
    cal_args.num_samples = 1 
    
    if "GEMINI_API_KEY" not in os.environ:
        logging.error("FATAL: GEMINI_API_KEY not set.")
        return

    print("--- INITIALIZING TMPCALACTOR ---")
    fake_ipc_server = MagicMock()
    actor = TmpCalActor(vllm_args=vllm_args, args=cal_args, ipc_server=fake_ipc_server)
    actor.init(actor_id=0, save_path="/tmp/fake_path")
    print("--- TMPCALACTOR INITIALIZED ---")

    # ### FIX 3 ###: Prepare ONE prompt and apply the template
    prompts = ["How many days are in June and July?"]
    template_fn = TEMPLATE_FACTORY[cal_args.prompt_template]
    formatted_prompts = [template_fn(p) for p in prompts]
    references = ["June has 30 days, and July has 31 days. The total number of days is 30 + 31 = 61 days."]

    print(f"--- USING PROMPT TEMPLATE ---\n{formatted_prompts[0]}\n--------------------------")

    print("--- CALLING ACTOR.STEP() ---")
    actor.sampling_params = SamplingParams(n=cal_args.num_samples, max_tokens=128, logprobs=5, temperature=0.0) # Set temp=0 for deterministic output
    trajectory_data_list = actor.step(
        prompts=prompts,
        formatted_prompts=formatted_prompts,
        references=references
    )
    print("--- ACTOR.STEP() COMPLETE ---")

    print("\n" + "="*50 + "\nINSPECTION OF ACTOR OUTPUT\n" + "="*50)
    # ... (rest of the inspection script is the same)
    for traj in trajectory_data_list:
        print(f"\n--- Trajectory ---")
        print(f"  Prompt: {traj.prompt}")
        print(f"  Response: '{traj.response}'")
        print(f"  Info Dictionary: {traj.info}")

if __name__ == "__main__":
    print("--- ENTERING MAIN BLOCK ---")
    main()
    print("--- SCRIPT END ---")