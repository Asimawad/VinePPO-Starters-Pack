# # Copyright 2025 Garena Online Private Limited
# #
# # Licensed under the Apache License, Version 2.0 (the "License");
# # you may not use this file except in compliance with the License.
# # You may obtain a copy of the License at
# #
# #      http://www.apache.org/licenses/LICENSE-2.0
# #
# # Unless required by applicable law or agreed to in writing, software
# # distributed under the License is distributed on an "AS IS" BASIS,
# # WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# # See the License for the specific language governing permissions and
# # limitations under the License.

# <<<<<<< HEAD
# =======

# import torch.multiprocessing as mp
# try:
#     mp.set_start_method("spawn", force=True)
#     print("--- Multiprocessing start method set to 'spawn' ---")
# except RuntimeError:
#     pass
    
# >>>>>>> adfa7f2ab0b8c25f99040cbb0a99176ef4699688
# import functools
# import itertools
# import logging
# import time
# from dataclasses import dataclass, field
# from multiprocessing import Pool, TimeoutError
# from typing import Any, List, Literal, Tuple, Dict, Optional

# import numpy as np
# import torch
# import tree
# from oat.actors.base import ActorBase
# from oat.algorithms.ppo import PPOActor, PPOArgs, PPOLearner
# from oat.args import default_args_validation, get_default_args
# from oat.interface import get_program, lp
# from oat.oracles.base import PreferenceOracleBase, RewardOracleBase
# from oat.types import Metric, TrajectoryData
# from oat.utils.data import PromptDataset, load_data_from_disk_or_hf
# from oat.utils.ops import masked_mean, masked_sum
# from torch.utils.data import DataLoader

# from understand_r1_zero.math_grader import (answer_tag_reward_fn,
#                                             boxed_reward_fn)

# <<<<<<< HEAD
# # Imports for CAL specific requirements
# from cal_experiments.cal_oracle import CALOracle
# import os
# from datasets import load_dataset, load_from_disk
# =======

# from cal_experiments.cal_oracle import CALOracle
# import os
# from datasets import load_dataset

# # Imports for your specific logic/baseline
# from datasets import load_from_disk
# >>>>>>> adfa7f2ab0b8c25f99040cbb0a99176ef4699688
# import google.generativeai as genai
# from tqdm import tqdm


# """
# 1. Define extra arguments needed besides Oat's PPOArgs, mainly about choosing the prompt template.
# """


# def apply_qwen_math_template(question: str):
#     return (
#         "<|im_start|>system\nPlease reason step by step, and put your final answer within \\boxed{}.<|im_end|>\n<|im_start|>user\n"
#         + question
#         + "<|im_end|>\n<|im_start|>assistant\n"
#     )


# def apply_r1_template(question: str):
#     return (
#         "A conversation between User and Assistant. The User asks a question, and the Assistant solves it. The Assistant first thinks about the reasoning process in the mind and then provides the User with the answer. "
#         "The reasoning process is enclosed within <think> </think> and answer is enclosed within <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>.\nUser: "
#         + question
#         + "\nAssistant: <think>"
#     )


# def apply_no_template(question: str):
#     return question


# TEMPLATE_FACTORY = {
#     "qwen_math": apply_qwen_math_template,
#     "r1": apply_r1_template,
#     "no": apply_no_template,
# }


# @dataclass
# class CALArgs(PPOArgs):
#     prompt_template: str = field(default="qwen_math") 
#     use_cal_credit: bool = field(default=True)
#     # cal_model_name: str = field(default="gemini-1.5-flash-latest")
#     cal_model_name: str = field(default="EleutherAI/pythia-160m")
#     cal_few_shot_path: str = field(default="scripts/cal_few_shot_examples.json")
#     negative_reward: float = field(default=-1.0)
#     test_split: Optional[str] = "test"
#     max_eval_samples: Optional[int] = field(default=None)
# <<<<<<< HEAD

# =======
# >>>>>>> adfa7f2ab0b8c25f99040cbb0a99176ef4699688
# """
# 2. Instantiate the actor based on Oat's PPOActor, which controls the reasoning trace generation (`self.sampling_params`) and the rewarding (`self.oracle`).
# """

# class CalActor(PPOActor):
#     def init(self, actor_id, save_path):
#         logging.info(f"--- [ACTOR {actor_id}] STARTING CalActor.init() ---")
        
#         super().init(actor_id, save_path)
#         args: CALArgs = self.args
#         self.tokenizer.add_bos_token = True
# <<<<<<< HEAD
#         self.sampling_params.max_tokens = 48
#         # self.eval_sampling_params.max_tokens = 64
#         self.sampling_params.truncate_prompt_tokens = 512
# =======
#         self.sampling_params.max_tokens = 64
#         self.eval_sampling_params.max_tokens = 64
#         self.sampling_params.truncate_prompt_tokens = 512
#         self.eval_sampling_params.truncate_prompt_tokens = 512
# >>>>>>> adfa7f2ab0b8c25f99040cbb0a99176ef4699688
        
#         logging.info(f"--- [ACTOR {actor_id}] Initializing CALOracle ---")
#         self.oracle = CALOracle(
#         cal_model_name=args.cal_model_name,
#         few_shot_path=args.cal_few_shot_path,
#         negative_reward=args.negative_reward,
#         )
     
#         logging.info(f"--- [ACTOR {actor_id}] CALOracle Initialized ---")
# <<<<<<< HEAD
# =======
        
#         # if self.args.prompt_template == "r1":
#         #     self.sampling_params.stop = ["</answer>"]
#         #     self.sampling_params.include_stop_str_in_output = True
#         #     self.eval_sampling_params.stop = ["</answer>"]
#         #     self.eval_sampling_params.include_stop_str_in_output = True

#         logging.info(f"--- [ACTOR {actor_id}] FINISHED CalActor.init() ---")

# >>>>>>> adfa7f2ab0b8c25f99040cbb0a99176ef4699688

#         # FIX: ADD A WARM-UP CALL: This forces the vLLM engine to compile and initialize before
#         # the learner starts sending requests, preventing a common deadlock.
#         logging.info(f"--- [ACTOR {actor_id}] Performing warm-up generation... ---")
#         try:
#             # We generate a tiny, single-token response.
#             warmup_params = self.sampling_params.clone()
#             warmup_params.max_tokens = 1
#             self.generate(
#                 prompts=["Warming up"], 
#                 sampling_params=warmup_params
#             )
#             logging.info(f"--- [ACTOR {actor_id}] Warm-up generation COMPLETE. ---")
#         except Exception as e:
#             logging.error(f"--- [ACTOR {actor_id}] Warm-up generation FAILED: {e} ---")
#             # This will help us see if the crash is inside `generate` itself.
        
#         # This is the original line from our logging, keep it.
#         logging.info(f"--- [ACTOR {actor_id}] FINISHED CalActor.init() ---")


# <<<<<<< HEAD
# =======

# >>>>>>> adfa7f2ab0b8c25f99040cbb0a99176ef4699688
#     def step(
#         self,
#         prompts: List[str],
#         formatted_prompts: List[str],
#         references: Optional[List[str]] = None,
#     ) -> List[TrajectoryData]:
#         assert not self.eval_mode
#         actor_log_info = {}
        
#         # Ensure logprobs are requested
#         self.sampling_params.logprobs = 5
        
#         # 1. Generate responses
#         t0 = time.time()
#         outputs = self.generate(prompts=formatted_prompts, sampling_params=self.sampling_params)
#         actor_log_info["actor/generate_time"] = time.time() - t0
        
#         # 2. Unpack vLLM outputs into FLAT lists
#         flat_candidates = []
#         prompt_token_ids = []
#         flat_no_eos = []
#         flat_resp_ids = []
#         flat_resp_logps = []
#         flat_resp_lens = []
        
#         for i in range(len(outputs)):
#             prompt_token_ids.append(outputs[i].prompt_token_ids)
#             for k in range(self.sampling_params.n):
#                 output = outputs[i].outputs[k]
#                 flat_candidates.append(output.text)
#                 flat_no_eos.append(output.finish_reason == "length")
#                 flat_resp_ids.append(output.token_ids)
#                 flat_resp_logps.append([p[tok].logprob for tok, p in zip(output.token_ids, output.logprobs)])
#                 flat_resp_lens.append(len(output.token_ids))

#         # 3. Call the oracle with the flat lists
#         t0 = time.time()
#         # The oracle expects flat lists, so this is now much simpler
#         flat_rewards, flat_infos = self.oracle.get_reward(
#             inputs=list(itertools.chain.from_iterable(itertools.repeat(p, self.sampling_params.n) for p in prompts)),
#             responses=flat_candidates,
#             references=list(itertools.chain.from_iterable(itertools.repeat(r, self.sampling_params.n) for r in references)) if references else None,
#         )
#         actor_log_info["actor/verify_time"] = time.time() - t0

#         # 4. Add actor-level stats to the log dictionary
#         actor_log_info["actor/rewards_mean"] = flat_rewards.mean().item()
#         actor_log_info["actor/no_eos_count"] = sum(flat_no_eos)
#         actor_log_info["actor/num_data"] = len(flat_candidates)
#         actor_log_info["actor/response_tok_len_mean"] = np.mean(flat_resp_lens)
        
#         # 5. Package into TrajectoryData
#         trajectory_data = []
#         num_prompts = len(prompts)
#         num_samples = self.sampling_params.n
        
#         for i in range(len(flat_candidates)):
#             prompt_idx = i // num_samples
            
#             # This trajectory's dense reward is just the final reward from the oracle
#             # reward_val = 0.0 if flat_no_eos[i] else flat_rewards[i].item()
#             dense_rewards = [0.0] * len(flat_resp_ids[i])
#             # if dense_rewards: dense_rewards[-1] = reward_val

# <<<<<<< HEAD
#             logging.info(f"🧪 dense_rewards = {dense_rewards}")

# =======
# >>>>>>> adfa7f2ab0b8c25f99040cbb0a99176ef4699688
#             # Create the info dict for logging (numerical only)
#             info_for_logging = actor_log_info.copy()
#             oracle_info_dict = flat_infos[i]
#             info_for_logging['is_correct'] = 1.0 if oracle_info_dict.get('is_correct', False) else 0.0
            
#             # Create the metadata dict for the learner (can contain strings)
#             metadata_for_learner = oracle_info_dict
            
#             trajectory_data.append(
#                 TrajectoryData(
#                     prompt=prompts[prompt_idx],
#                     prompt_ids=prompt_token_ids[prompt_idx],
#                     response=flat_candidates[i],
#                     response_ids=flat_resp_ids[i],
#                     response_logprobs=flat_resp_logps[i],
#                     rewards=dense_rewards,
# <<<<<<< HEAD
#                     loss_mask= True,
# =======
#                     loss_mask=not flat_no_eos[i],
# >>>>>>> adfa7f2ab0b8c25f99040cbb0a99176ef4699688
#                     info=info_for_logging,
#                     metadata=metadata_for_learner
#                 )
#             )
        
#         logging.info(f"Actor generated {len(trajectory_data)} trajectories.")
#         return self.ipc_client.serialize_ipc(trajectory_data)

# <<<<<<< HEAD
#     def get_sampling_params(self):
#         return self.sampling_params

#     def get_oracle(self):
#         return self.oracle

# =======

#     def evaluate(self, dataset, steps):
#         """
#         This is the Actor's own evaluation method. It receives a dataset,
#         creates a dataloader, and runs the generation and oracle scoring loop.
#         """
#         logging.info(f"--- [ACTOR {self.actor_id}] RECEIVED evaluate command for step '{steps}' ---")
        
#         # Define the collate_fn locally inside the actor
#         def eval_dataloader_collate_fn(item_list):
#             formatted_prompts, prompts, references = [], [], []
#             for item in item_list:
#                 formatted_prompts.append(TEMPLATE_FACTORY[self.args.prompt_template](item["question"]))
#                 prompts.append(item["question"])
#                 references.append(item["answer"])
#             return formatted_prompts, prompts, references

#         # Create the dataloader inside the actor process
#         eval_dataloader = DataLoader(
#             dataset,
#             batch_size=self.args.eval_batch_size,
#             collate_fn=eval_dataloader_collate_fn
#         )

#         # --- This logic is adapted from oat.actors.reward.RewardActor ---
#         self.eval_mode = True
#         all_rewards = []
#         response_lens = []

#         for formatted_prompts, prompts, references in tqdm(eval_dataloader, desc=f"Actor evaluating {steps}"):
#             # Use eval_sampling_params for evaluation
#             eval_params = self.sampling_params.clone()
#             eval_params.n = 1 # Typically n=1 for evaluation
#             eval_params.temperature = self.args.eval_temperature
            
#             outputs = self.generate(prompts=formatted_prompts, sampling_params=eval_params)
            
#             responses = [out.outputs[0].text for out in outputs]
#             rewards, _ = self.oracle.get_reward(prompts, responses, references)
            
#             all_rewards.extend(rewards.tolist())
#             response_lens.extend([len(out.outputs[0].token_ids) for out in outputs])

#         self.eval_mode = False
        
#         # Calculate and return the metrics dictionary
#         accuracy = np.mean(all_rewards) if all_rewards else 0
#         score = accuracy # For many tasks, score is just accuracy
        
#         logging.info(f"--- [ACTOR {self.actor_id}] FINISHED evaluation for step '{steps}'. Accuracy: {accuracy:.4f} ---")
#         return {
#             "eval/accuracy": accuracy,
#             "eval/score": score,
#             "eval/response_tok_len": np.mean(response_lens) if response_lens else 0,
#         }
# >>>>>>> adfa7f2ab0b8c25f99040cbb0a99176ef4699688
# """
# 4. Instantiate the learner based on PPOLearner. Here we adapt the `evaluate` logic to run multiple math benchmarks.
# """

# class CALLearner(PPOLearner):
#     """
#     This Learner implements the logic for CAL-based credit assignment.
#     """
#     # In cal.py, inside the CALLearner class

#     def _init(self, args: CALArgs, actors: List[ActorBase]) -> None:
#         logging.info("--- [LEARNER] STARTING CALLearner._init() ---")
        
#         super()._init(args, actors)
#         logging.info("--- [LEARNER] super()._init() COMPLETE ---")
        
#         self.args = args

#         if self.args.use_cal_credit:
#             logging.info("--- [LEARNER] CAL credit mode enabled. Deleting PPO critic network. ---")
#             self.critic = None
#             self.critic_ema = None
#         else:
#             logging.info("--- [LEARNER] Baseline mode. Keeping PPO critic network. ---")

#         logging.info(f"Loading evaluation data '{args.eval_data}'...")
#         eval_dataset = load_data_from_disk_or_hf(args.eval_data)
# <<<<<<< HEAD

#         if hasattr(self.args, 'max_eval_samples') and self.args.max_eval_samples is not None:
#             logging.info(f"--- [LEARNER] Taking a subset of {self.args.max_eval_samples} samples for evaluation. ---")
#             for split in eval_dataset.keys():
#                 if self.args.test_split == "all" or split in self.args.test_split.split(','):
#                     num_samples = min(self.args.max_eval_samples, len(eval_dataset[split]))
#                     eval_dataset[split] = eval_dataset[split].select(range(num_samples))


# =======
# >>>>>>> adfa7f2ab0b8c25f99040cbb0a99176ef4699688
#         self.eval_dataset_dict = {
#             split: ds for split, ds in eval_dataset.items()
#             if args.test_split == "all" or split in args.test_split.split(',')
#         }
#         logging.info(f"Loaded evaluation splits: {list(self.eval_dataset_dict.keys())}")
    
#         self.masked_aggregator = (
#             functools.partial(masked_sum, constant_normalizer=args.generate_max_length)
#             if args.critic_type == "drgrpo"
#             else masked_mean
#         )

# <<<<<<< HEAD
#         self.oracle = CALOracle(
#         cal_model_name=self.args.cal_model_name,
#         few_shot_path=self.args.cal_few_shot_path,
#         negative_reward=self.args.negative_reward)

#         logging.info("--- [LEARNER] FINISHED CALLearner._init() ---")
    

#     def evaluate(self, dataloader, steps):
#         del dataloader # We discard the default dataloader.
#         all_metrics = {}
        
#         logging.info(f"--- [LEARNER] Starting evaluation for step '{steps}' ---")
        
#         oracle = self.oracle
        
#         for benchmark_name, dataset in self.eval_dataset_dict.items():
#             eval_dataloader = DataLoader(
#                 dataset,
#                 batch_size=self.args.eval_batch_size,
#                 collate_fn=self.eval_dataloader_collate_fn
#             )

#             all_rewards = []
#             all_resp_lens = []

#             # Ask the actor for its official, serializable SamplingParams object.
#             eval_params = self.actors[0].get_sampling_params()
            
#             # Now, modify our local copy for evaluation.
#             eval_params.n = 1
#             eval_params.temperature = self.args.eval_temperature

#             for formatted_prompts, prompts, references in tqdm(eval_dataloader, desc=f"Evaluating {benchmark_name}"):
#                 # This will now work because eval_params is the correct object type.
#                 outputs = self.actors[0].generate(prompts=formatted_prompts, sampling_params=eval_params)
                
#                 responses = [out.outputs[0].text for out in outputs]
#                 resp_lens = [len(out.outputs[0].token_ids) for out in outputs]
                
#                 rewards, _ = oracle.get_reward(prompts, responses, references)
                
#                 all_rewards.extend(rewards.tolist())
#                 all_resp_lens.extend(resp_lens)

#             accuracy = np.mean(all_rewards) if all_rewards else 0
#             metrics = {
#                 f"eval/{benchmark_name}/accuracy": accuracy,
#                 f"eval/{benchmark_name}/score": accuracy,
#                 f"eval/{benchmark_name}/response_tok_len": np.mean(all_resp_lens) if all_resp_lens else 0,
#             }
#             all_metrics.update(metrics)

#         accuracies = [v for k, v in all_metrics.items() if 'accuracy' in k]
#         all_metrics['eval/average/accuracy'] = np.mean(accuracies) if accuracies else 0
#         return all_metrics

# =======
#         logging.info("--- [LEARNER] FINISHED CALLearner._init() ---")

#     # --- NEW: Helper function for token mapping ---
# >>>>>>> adfa7f2ab0b8c25f99040cbb0a99176ef4699688
#     def _map_segment_to_tok(self, response_ids: List[int], segment: str) -> tuple[int, int]:
#         """Finds the token indices corresponding to a given string segment."""
#         if not segment: return -1, -1
#         segment_ids = self.tokenizer.encode(segment, add_special_tokens=False)
#         if not segment_ids: return -1, -1

#         for i in range(len(response_ids) - len(segment_ids) + 1):
#             if response_ids[i : i + len(segment_ids)] == segment_ids:
#                 return i, i + len(segment_ids)
        
#         logging.warning(f"Could not map segment to tokens. Segment: '{segment}'")
#         return -1, -1

# <<<<<<< HEAD
# =======
#     # --- NEW: custom advantage calculation logic ---
# >>>>>>> adfa7f2ab0b8c25f99040cbb0a99176ef4699688
#     def compute_cal_advantages(self, trajectory: Dict) -> torch.Tensor:
#         device = self.strategy.device
#         advantages = []
        
#         all_metadata = trajectory["metadata"]

#         for i in range(len(trajectory["response_ids"])):
#             response_ids = trajectory["response_ids"][i]
#             adv = torch.zeros(len(response_ids), device=device)
            
#             # Get the error segment from the metadata dictionary for this sample
#             error_segment = all_metadata[i].get("cal_error_segment", "")

#             if error_segment:
#                 start_idx, end_idx = self._map_segment_to_tok(response_ids, error_segment)
#                 if start_idx != -1:
#                     num_tokens = max(1, end_idx - start_idx)
#                     penalty_per_token = self.args.negative_reward / num_tokens
#                     adv[start_idx:end_idx] = penalty_per_token
#             advantages.append(adv)
        
#         return torch.nn.utils.rnn.pad_sequence(advantages, batch_first=True, padding_value=0.0)

# <<<<<<< HEAD
#     def learning_step(self, trajectory: Dict) -> Dict:
#         """The main learning switch for the experiment."""
#         # --- PRINT 1: PROVE THE METHOD IS BEING CALLED ---
#         print("✅✅✅ --- ENTERED learning_step --- ✅✅✅")

#         if not self.args.use_cal_credit:
#             # This part is unlikely to run, but good to have for completeness
#             print("... Using super().learning_step() ...")
# =======
#     # --- The main learning step override ---
#     def learning_step(self, trajectory: Dict) -> Dict:
#         """The main learning switch for the experiment."""
#         if not self.args.use_cal_credit:
# >>>>>>> adfa7f2ab0b8c25f99040cbb0a99176ef4699688
#             return super().learning_step(trajectory)
        
#         # METHOD'S PATH: Run critic-less PPO with sparse advantages.
#         args: CALArgs = self.args
#         device = self.strategy.device

#         advantages = self.compute_cal_advantages(trajectory)

#         # Unpack data from the trajectory batch
#         input_ids = trajectory["input_ids"].to(device)
#         attention_mask = trajectory["attention_mask"].to(device)
#         response_masks = self.get_completion_mask(attention_mask, trajectory["prompt_ids_lens"])[:, 1:]
#         old_logps = torch.tensor(trajectory["response_logprobs"], device=device)
        
#         # PPO inner optimization loop
#         for _ in range(args.num_ppo_epochs):
#             logits = self.model(input_ids, attention_mask=attention_mask).logits.float()
#             new_logps = self.get_batch_logps(logits, input_ids, response_masks)
            
#             ratio = torch.exp(new_logps - old_logps)
#             pg_loss1 = -advantages * ratio
#             pg_loss2 = -advantages * torch.clamp(ratio, 1.0 - args.cliprange, 1.0 + args.cliprange)
            
#             pg_loss = self.masked_aggregator(torch.max(pg_loss1, pg_loss2), response_masks).mean()

# <<<<<<< HEAD
#             # --- PRINT 2: PROVE THE PPO MATH IS HAPPENING ---
#             print(f"🧠🧠🧠 --- PPO LOSS CALCULATED: {pg_loss.item()} --- 🧠🧠🧠")

#             self.strategy.backward(pg_loss, self.model, self.optimizer)
#             self.strategy.optimizer_step(self.optimizer, self.model, self.scheduler)
            
#         train_info = {
# =======
#             self.strategy.backward(pg_loss, self.model, self.optimizer)
#             self.strategy.optimizer_step(self.optimizer, self.model, self.scheduler)
            
#         return {
# >>>>>>> adfa7f2ab0b8c25f99040cbb0a99176ef4699688
#             "train/policy_loss": pg_loss.item(),
#             "train/adv_mean": advantages.mean().item(),
#             "train/adv_std": advantages.std().item(),
#         }
# <<<<<<< HEAD
        
#         print(f"📈📈📈 --- EXITING learning_step with stats: {train_info} --- 📈📈📈")

#         return train_info
# =======
# >>>>>>> adfa7f2ab0b8c25f99040cbb0a99176ef4699688

#     def _apply_template(self, example):
#         problem = example[self.args.input_key]
#         example[self.args.input_key] = TEMPLATE_FACTORY[self.args.prompt_template](problem)
#         return example

#     def prepare_data(self, strategy, tokenizer):
#         prompt_dataset = load_data_from_disk_or_hf(self.args.prompt_data)
#         prompts_data = prompt_dataset[self.args.train_split].select(
#             range(min(self.args.max_train, len(prompt_dataset[self.args.train_split])))
#         )
#         prompts_data = prompts_data.map(self._apply_template)
#         self.prompts_dataset = PromptDataset(
#             prompts_data, tokenizer, strategy,
#             input_key=self.args.input_key, output_key=self.args.output_key,
#             apply_chat_template=False, get_reference=True,
#         )
#         self.prompts_dataloader = strategy.setup_dataloader(
#             self.prompts_dataset, self.args.rollout_batch_size_per_device
#         )
#         self.eval_prompts_dataset = self.eval_prompts_dataloader = None

#     def eval_dataloader_collate_fn(self, item_list):
#         problems, formatted_problems, answers = [], [], []
#         for item in item_list:
#             problems.append(item["question"])
#             formatted_problems.append(TEMPLATE_FACTORY[self.args.prompt_template](item["question"]))
#             answers.append(item["answer"])
#         return formatted_problems, problems, answers

# <<<<<<< HEAD
# =======
#     def evaluate(self, dataloader, steps):
#         del dataloader
#         all_metrics = {}
        
#         logging.info(f"--- [LEARNER] Starting evaluation for step '{steps}' ---")
#         for benchmark_name, dataset in self.eval_dataset_dict.items():
#             logging.info(f"--- [LEARNER] Sending evaluate command for benchmark '{benchmark_name}' ---")
#             try:
#                 # Send the raw dataset object, which is serializable
#                 metrics = self.actors[0].evaluate(dataset, f"{steps}_{benchmark_name}")
#             except Exception as e:
#                 logging.error(f"--- [LEARNER] CRASHED during actor.evaluate call: {e} ---", exc_info=True)
#                 metrics = {"eval/accuracy": 0, "eval/score": 0, "eval/response_tok_len": 0}

#             all_metrics.update({k.replace("eval/", f"eval/{benchmark_name}/"): v for k, v in metrics.items()})

#         accuracies = [v for k, v in all_metrics.items() if 'accuracy' in k]
#         all_metrics['eval/average/accuracy'] = np.mean(accuracies) if accuracies else 0
#         return all_metrics

# >>>>>>> adfa7f2ab0b8c25f99040cbb0a99176ef4699688
# def run_cal_experiment(args: CALArgs):
#     # Define a distributed program that composes Actors and Learners.
#     program, local_resources = get_program(
#         args, learner_cls=CALLearner, actor_cls=CalActor
#     )
#     # Launch the program in a local, multi-processing way!
#     lp.launch(
#         program,
#         launch_type=args.launch_type,
#         local_resources=local_resources,
#         terminal="current_terminal",
#     )

# <<<<<<< HEAD
# if __name__ == "__main__":
#     args: CALArgs = get_default_args(CALArgs)
#     args.algo = "PPO"
#     args.online_evaluation = True

#     # Added these three lines:
#     args.max_train = 32
#     args.num_prompt_epoch = 2
#     args.max_sgd_steps = 4
#     args.train_batch_size_per_device = 4  # Optional but useful
# =======

# if __name__ == "__main__":
#     args: CALArgs = get_default_args(CALArgs)
#     # Customization:
#     args.algo = "PPO"
#     args.online_evaluation = True  # Use GT answer for online verification.
# >>>>>>> adfa7f2ab0b8c25f99040cbb0a99176ef4699688

#     args = default_args_validation(args)
#     run_cal_experiment(args)