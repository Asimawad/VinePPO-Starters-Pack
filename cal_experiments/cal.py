import logging
from logging.handlers import RotatingFileHandler
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import torch


# ——— GLOBAL LOGGING SETUP ———
root_logger = logging.getLogger()
root_logger.setLevel(logging.DEBUG)

# File handler: rotate after 10 MB, keep 3 backups
file_handler = RotatingFileHandler(
    "cal_experiments.log",
    maxBytes=10 * 1024 * 1024,
    backupCount=3,
)
file_handler.setLevel(logging.DEBUG)
file_handler.setFormatter(
    logging.Formatter("%(asctime)s %(name)s [%(levelname)s] %(message)s")
)
root_logger.addHandler(file_handler)

# Console handler: INFO+
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
console_handler.setFormatter(
    logging.Formatter("%(asctime)s %(name)s [%(levelname)s] %(message)s")
)
root_logger.addHandler(console_handler)

# Imoprts
import functools
import itertools
import time
from dataclasses import dataclass, field
from typing import Any, List, Optional, Dict

import numpy as np
import torch
import tree
import re
from datasets import load_dataset, load_from_disk
from oat.actors.base import ActorBase
from oat.algorithms.ppo import PPOActor, PPOArgs, PPOLearner
from oat.args import default_args_validation, get_default_args
from oat.interface import get_program, lp
from oat.oracles.base import RewardOracleBase
from oat.types import TrajectoryData
from oat.utils.data import PromptDataset, load_data_from_disk_or_hf
from oat.utils.ops import masked_mean, masked_sum
from torch.utils.data import DataLoader
from tqdm import tqdm

from cal_experiments.cal_oracle import CALOracle
from typing import List, Tuple

# -----------------------------------------------------------------------------
# 1. Template functions
# -----------------------------------------------------------------------------

def apply_qwen_math_template(question: str):
    return (
        "<|im_start|>system\nPlease reason step by step, and put your final answer within \\boxed{}." \
        "<|im_end|>\n<|im_start|>user\n"
        + question
        + "<|im_end|>\n<|im_start|>assistant\n"
    )


def apply_r1_template(question: str):
    return (
        "A conversation between User and Assistant. The User asks a question, and the Assistant solves it. "
        "The Assistant first thinks about the reasoning process in the mind and then provides the User with the answer. "
        "The reasoning process is enclosed within <think> </think> and answer is enclosed within <answer> </answer> tags." \
        "User: "
        + question
        + "\nAssistant: <think>"
    )


def apply_no_template(question: str):
    return question


TEMPLATE_FACTORY = {
    "qwen_math": apply_qwen_math_template,
    "r1": apply_r1_template,
    "no": apply_no_template,
}

# -----------------------------------------------------------------------------
# 2. Extended arguments
# -----------------------------------------------------------------------------

@dataclass
class CALArgs(PPOArgs):
    prompt_template: str = field(default="qwen_math")
    use_cal_credit: bool = field(default=True)
    cal_model_name: str = field(default="EleutherAI/pythia-160m")
    cal_few_shot_path: str = field(default="scripts/cal_few_shot_examples.json")
    negative_reward: float = field(default=-1.0)
    test_split: Optional[str] = field(default="test")
    max_eval_samples: Optional[int] = field(default=None)

# -----------------------------------------------------------------------------
# 3. CalActor: generates and packages trajectories with CAL-based rewards
# -----------------------------------------------------------------------------

class CalActor(PPOActor):
    # def _map_segment_to_tok(self, response_ids: List[int], segment: str) -> Tuple[int,int]:
    #     """Map error segment string to token start/end indices."""
    #     if not segment:
    #         return -1, -1
    #     seg_ids = self.tokenizer.encode(segment, add_special_tokens=False)
    #     for i in range(len(response_ids) - len(seg_ids) + 1):
    #         if response_ids[i:i+len(seg_ids)] == seg_ids:
    #             return i, i + len(seg_ids)
    #     return -1, -1

    def _normalize_text(self, text: str) -> str:
        # Replace multiple whitespace characters with a single space
        return re.sub(r'\s+', ' ', text).strip()

    def _manual_map_segment_to_tok(
        self, full_response_text: str, error_segment: str) -> Tuple[Optional[int], Optional[int]]:
        """
        Manually maps an error segment by normalizing both the response and
        the segment to handle minor formatting differences from the CAL model.
        """
        if not error_segment:
            return None, None

        # 1. Normalize both the full text and the segment
        norm_response = self._normalize_text(full_response_text)
        norm_segment = self._normalize_text(error_segment)

        # 2. Find the normalized segment in the normalized response
        char_start_norm = norm_response.find(norm_segment)
        if char_start_norm == -1:
            logging.warning(f"Could not find NORMALIZED error segment. Original segment: '{error_segment}'")
            return None, None
        
        # 3. We now need to map this normalized position back to the ORIGINAL text.
        # This is tricky, but a common way is to count non-space characters.
        non_space_chars_before = len(norm_response[:char_start_norm].replace(' ', ''))
        
        original_char_start = -1
        count = 0
        for i, char in enumerate(full_response_text):
            if not char.isspace():
                count += 1
            if count > non_space_chars_before:
                original_char_start = i
                break
        
        if original_char_start == -1:
             logging.warning("Failed to map normalized position back to original text.")
             return None,None

        char_end = original_char_start + len(error_segment) # Use original segment length for robustness

        # 4. Tokenize prefixes of the ORIGINAL text
        tokens_before = self.tokenizer.encode(
            full_response_text[:original_char_start], add_special_tokens=False
        )
        token_start_idx = len(tokens_before)

        tokens_up_to_end = self.tokenizer.encode(
            full_response_text[:char_end], add_special_tokens=False
        )
        token_end_idx = len(tokens_up_to_end) - 1

        if token_start_idx > token_end_idx:
            return None, None

        return token_start_idx, token_end_idx

    def init(self, actor_id, save_path):
        logging.info(f"--- [ACTOR {actor_id}] STARTING CalActor.init() ---")
        super().init(actor_id, save_path)
        args: CALArgs = self.args

        logging.info(f"--- [ACTOR {actor_id}] Original tokenizer type: {type(self.tokenizer).__name__}")
        logging.info(f"--- [ACTOR {actor_id}] Forcibly reloading with a fast tokenizer.")
        
        # Get the path from the args, just like the base class does
        tokenizer_path = args.tokenizer if args.tokenizer else args.pretrain
        
        # Explicitly import the class needed
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path,
            use_fast=True  # Force the fast version
        )
        logging.info(f"--- [ACTOR {actor_id}] New tokenizer type: {type(self.tokenizer).__name__}")

        # Assert num_samples matches sampling_params.n
        assert args.num_samples == self.sampling_params.n, (
            f"args.num_samples ({args.num_samples}) must equal sampling_params.n "
            f"({self.sampling_params.n})"
        )

        self.tokenizer.add_bos_token = False
        self.sampling_params.max_tokens = 48
        self.sampling_params.truncate_prompt_tokens = 512

        logging.info(f"--- [ACTOR {actor_id}] Initializing CALOracle ---")
        self.oracle = CALOracle(
            cal_model_name=args.cal_model_name,
            few_shot_path=args.cal_few_shot_path,
            negative_reward=args.negative_reward,
        )
        logging.info(f"--- [ACTOR {actor_id}] CALOracle Initialized ---")

        # Warm-up generation to pre-load vLLM
        logging.info(f"--- [ACTOR {actor_id}] Performing warm-up generation... ---")
        try:
            warmup_params = self.sampling_params.clone()
            warmup_params.max_tokens = 1
            self.generate(prompts=["Warming up"], sampling_params=warmup_params)
            logging.info(f"--- [ACTOR {actor_id}] Warm-up generation COMPLETE. ---")
        except Exception as e:
            logging.error(f"--- [ACTOR {actor_id}] Warm-up generation FAILED: {e}")

        logging.info(f"--- [ACTOR {actor_id}] FINISHED CalActor.init() ---")

    def step(
        self,
        prompts: List[str],
        formatted_prompts: List[str],
        references: Optional[List[str]] = None,) -> List[TrajectoryData]:
        assert not self.eval_mode
        logging.debug("CalActor.step() called")
        actor_log_info = {}

        # Ensure logprobs are requested
        self.sampling_params.logprobs = 5

        # 1. Generate responses
        t0 = time.time()
        outputs = self.generate(prompts=formatted_prompts, sampling_params=self.sampling_params)
        actor_log_info["actor/generate_time"] = time.time() - t0
        
        # 2. Unpack to flat lists
        flat_candidates, prompt_token_ids = [], []
        flat_no_eos, flat_resp_ids, flat_resp_logps, flat_resp_lens = [], [], [], []

        for i, out in enumerate(outputs):
            prompt_token_ids.append(out.prompt_token_ids)
            for k in range(self.sampling_params.n):
                cand = out.outputs[k]
                flat_candidates.append(cand.text)
                flat_no_eos.append(cand.finish_reason == "length")
                flat_resp_ids.append(cand.token_ids)
                flat_resp_logps.append([
                    logp[tok].logprob
                    for tok, logp in zip(cand.token_ids, cand.logprobs)
                ])
                flat_resp_lens.append(len(cand.token_ids))

        # 3. Oracle call
        t1 = time.time()
        flat_rewards, flat_infos = self.oracle.get_reward(
            inputs=list(itertools.chain.from_iterable(
                itertools.repeat(p, self.sampling_params.n) for p in prompts
            )),
            responses=flat_candidates,
            references=(
                list(itertools.chain.from_iterable(
                    itertools.repeat(r, self.sampling_params.n) for r in references
                )) if references else None
            ),
        )
        actor_log_info["actor/verify_time"] = time.time() - t1

        # --- Sanity checks on oracle output ---
        B = len(outputs) * self.sampling_params.n
        assert isinstance(flat_rewards, torch.Tensor), "get_reward must return a Tensor"
        assert flat_rewards.dim() == 1 and flat_rewards.size(0) == B, (
            f"Expected rewards of shape ({B},), got {tuple(flat_rewards.shape)}"
        )
        assert flat_rewards.dtype == torch.float32, "Rewards tensor must be float32"

        assert isinstance(flat_infos, list) and len(flat_infos) == B, (
            f"Expected infos list of length {B}, got {len(flat_infos)}"
        )
        for i, info in enumerate(flat_infos):
            assert "cal_error_segment" in info, f"infos[{i}] missing 'cal_error_segment'"
            assert "is_correct" in info,         f"infos[{i}] missing 'is_correct'"
            assert isinstance(info["is_correct"], bool), (
                f"infos[{i}]['is_correct'] must be bool, got {type(info['is_correct'])}"
            )

        # 4. Stats
        actor_log_info["actor/rewards_mean"] = flat_rewards.mean().item()
        actor_log_info["actor/no_eos_count"] = int(sum(flat_no_eos))
        actor_log_info["actor/num_data"] = len(flat_candidates)
        actor_log_info["actor/response_tok_len_mean"] = float(np.mean(flat_resp_lens))

        # 5. Package trajectories
        trajectory_data = []
        num_samples = self.sampling_params.n
        for idx, full_response_text in enumerate(flat_candidates):
            pidx = idx // num_samples
            
            response_token_ids = flat_resp_ids[idx]
            dense_rewards = [0.0] * len(response_token_ids)

            raw_error_segment = flat_infos[idx].get("cal_error_segment", "")
            error_segment_str = raw_error_segment.split("assistant\n")[-1].strip()

            if error_segment_str:
                logging.info(f"[ACTOR] CAL produced error segment: '{error_segment_str}'")
                token_start_idx, token_end_idx = self._manual_map_segment_to_tok(
                    full_response_text, error_segment_str
                )
                if token_start_idx is not None and token_end_idx is not None:
                    num_error_tokens = token_end_idx - token_start_idx + 1
                    
                    if num_error_tokens > 0:
                        # Distribute the single scalar reward across all error tokens
                        distributed_reward = flat_rewards[idx].item() / num_error_tokens
                        logging.info(
                            f"Found {num_error_tokens}-token error segment. "
                            f"Applying distributed reward of {distributed_reward:.4f} to each."
                        )
                        
                        for j in range(token_start_idx, token_end_idx + 1):
                            if j < len(dense_rewards):
                                dense_rewards[j] = distributed_reward

            # merge all oracle info into info_for_logging:
            info_for_logging = actor_log_info.copy()
            info_for_logging["is_correct"] = float(flat_infos[idx]["is_correct"])
            info_for_logging["reward_sum"] = sum(dense_rewards)

            trajectory_data.append(
                TrajectoryData(
                    prompt=prompts[pidx],
                    prompt_ids=prompt_token_ids[pidx],
                    response=full_response_text,
                    response_ids=response_token_ids,
                    response_logprobs=flat_resp_logps[idx],
                    rewards=dense_rewards,
                    loss_mask=True,
                    info=info_for_logging
                )
            )

        logging.info(f"Actor produced {len(trajectory_data)} trajectories")
        return self.ipc_client.serialize_ipc(trajectory_data)


    def get_sampling_params(self):
        return self.sampling_params

    def get_oracle(self):
        return self.oracle
# -----------------------------------------------------------------------------
# 4. CALLearner: overrides PPO to apply CAL-based credit assignment
# -----------------------------------------------------------------------------

class CALLearner(PPOLearner):
    def _init(self, args: CALArgs, actors: List[ActorBase]) -> None:
        logging.info("=== [LEARNER] ENTER CALLearner._init() ===")
        super()._init(args, actors)
        # self.strategy.device = self.strategy.accelerator.device
        logging.info("=== [LEARNER] Base init complete ===")
        self.args = args

        # Assert num_samples consistency
        actor_n = actors[0].get_sampling_params().n
        assert args.num_samples == actor_n, (
            f"args.num_samples ({args.num_samples}) must equal actor.sampling_params.n ({actor_n})"
        )

        if args.use_cal_credit:
            logging.info("Disabling critic network for CAL credit")
            self.critic = None
            self.critic_ema = None

        # Eval data load
        eval_ds = load_data_from_disk_or_hf(args.eval_data)
        if args.max_eval_samples:
            for split in eval_ds:
                if args.test_split in ("all", split):
                    eval_ds[split] = eval_ds[split].select(range(args.max_eval_samples))
        self.eval_dataset_dict = {
            s: ds for s, ds in eval_ds.items()
            if args.test_split in ("all", s)
        }
        logging.info(f"Loaded eval splits: {list(self.eval_dataset_dict.keys())}")

        self.masked_aggregator = (
            functools.partial(masked_sum, constant_normalizer=args.generate_max_length)
            if args.critic_type == "drgrpo"
            else masked_mean
        )

        # Oracle for evaluation
        self.oracle = CALOracle(
            cal_model_name=args.cal_model_name,
            few_shot_path=args.cal_few_shot_path,
            negative_reward=args.negative_reward,
        )

        logging.info("=== [LEARNER] EXIT CALLearner._init() ===")

    def learn(self, learning_round: int):
        logging.info(f">>> ENTER CalLearner.learn(round={learning_round})")
        if not self.pi_buffer:
            logging.warning("Buffer empty; skipping round")
            skip = {"train/skipped_round": 1}
            logging.info(f"<<< EXIT CalLearner.learn -> {skip}")
            return skip

        logging.debug(f"Buffer size: {len(self.pi_buffer)}; building dataset")
        dataset = self.dataset_builder(
            self.pi_buffer,
            self.tokenizer,
            self.strategy,
            keep_keys={"action_ids", "action_logprobs", "rewards"}
        )

        logging.debug(f"Dataset length: {len(dataset)}")

        loader = DataLoader(
            dataset,
            batch_size=self.args.train_batch_size_per_device,
            shuffle=True,
            drop_last=True,
            pin_memory=True,
            collate_fn=dataset.collate_fn,
        )
        logging.debug(f"Dataloader steps: {len(loader)}")

        infos = {}
        for batch in loader:
            logging.debug(f"CALLearning step on batch size {len(batch['input_ids'])}")
            infos = self.learning_step(batch)
            logging.debug(f"learning_step returned keys: {list(infos.keys())}")

        train_info = {f"train/{k}": v for k, v in infos.items()}
        logging.info(f"<<< EXIT CalLearner.learn -> train_info keys: {list(train_info.keys())}")
        return train_info


    def learning_step(self, trajectory: Dict) -> Dict:
        logging.info(">>> ENTER CalLearner.learning_step")
        if not self.args.use_cal_credit:
            logging.info("... Using super().learning_step() for baseline ...")
            return super().learning_step(trajectory)
        
        # --- CAL-based PPO Logic ---
        args: CALArgs = self.args
        device = next(self.model.parameters()).device

        # --- 1. PREPARE DATA FOR THE ENTIRE BATCH ---
        # This part runs only once per batch, before the inner PPO loops.
        input_ids = trajectory["input_ids"].to(device)
        att_mask = trajectory["attention_mask"].to(device)
        
        # Get the log probabilities from the policy that *generated* the data.
        # We need to pad them so they can be batched correctly.
        old_logps_list = [torch.tensor(lp, device=device, dtype=torch.float32) for lp in trajectory["action_logprobs"]]
        old_logps = torch.nn.utils.rnn.pad_sequence(old_logps_list, batch_first=True, padding_value=0.0)
        
        # Calculate our custom, sparse advantages
        advantages = self.compute_cal_advantages(trajectory)

        logging.info(f"VERIFY: Computed advantages shape: {advantages.shape}, non-zero elements: {torch.count_nonzero(advantages)}")

        # --- 2. THE PPO INNER OPTIMIZATION LOOP ---
        infos = {}
        for _ in range(args.num_ppo_epochs):
            # We iterate over the data in mini-batches.
            batch_inds = np.random.permutation(len(input_ids))
            for b_st in range(0, len(input_ids), args.train_batch_size_per_device):
                mini_batch_inds = batch_inds[b_st : b_st + args.train_batch_size_per_device]

                # Slice all tensors to get the mini-batch
                mb_input_ids = input_ids[mini_batch_inds]
                mb_att_mask = att_mask[mini_batch_inds]
                mb_advantages = advantages[mini_batch_inds]
                mb_old_logps = old_logps[mini_batch_inds]
                
                # We re-calculate the response_mask for EACH mini-batch to ensure shapes align.
                mb_prompt_lens = [trajectory["prompt_ids_lens"][i] for i in mini_batch_inds]
                mb_completion_masks = self.get_completion_mask(mb_att_mask, mb_prompt_lens)
                mb_response_masks = mb_completion_masks[:, 1:]

                # Get new logps from the CURRENT policy
                logits = self.model(mb_input_ids, attention_mask=mb_att_mask)["logits"].float()
                new_logps = self.get_batch_logps(logits, mb_input_ids, mb_response_masks)
                
                # --- Shape Alignment ---
                # Ensure logps tensors have the same sequence length by padding the shorter one.
                seq_len = min(mb_old_logps.size(1), new_logps.size(1))
                mb_old_logps = mb_old_logps[:, :seq_len]
                new_logps = new_logps[:, :seq_len]
                mb_advantages = mb_advantages[:, :seq_len]
                mb_response_masks = mb_response_masks[:, :seq_len]
                
                # PPO Policy Loss Calculation
                ratio = torch.exp(new_logps - mb_old_logps)
                pg_losses1 = -mb_advantages * ratio
                pg_losses2 = -mb_advantages * torch.clamp(ratio, 1.0 - args.cliprange, 1.0 + args.cliprange)
                
                pg_loss = self.masked_aggregator(torch.max(pg_losses1, pg_losses2), mb_response_masks).mean()
                
                loss = pg_loss
                
                # Backpropagation and optimizer step
                self.strategy.backward(loss, self.model, self.optimizer)
                self.strategy.optimizer_step(self.optimizer, self.model, self.scheduler)
                
        # Return metrics from the last mini-batch for logging
        infos = {
            "policy_loss": pg_loss.detach(),
            "adv_mean": advantages.mean()
        }
        logging.info(f"<<< EXIT CalLearner.learning_step -> { {k: v.item() for k, v in infos.items()} }")
        return infos

    # def compute_cal_advantages(self, trajectory):
    #     device = next(self.model.parameters()).device

    #     all_rewards = trajectory["rewards"]
        
    #     # 1. Calculate the total return for each trajectory
    #     returns = [sum(r) for r in all_rewards]
    #     adv_s = torch.tensor(returns, device=device, dtype=torch.float32)

    #     # 2. Broadcast the scalar advantage onto the token positions
    #     advantage_vecs = []
    #     for idx, r in enumerate(all_rewards):
    #         seq_len = len(r)
    #         A_i = adv_s[idx].item()
    #         av = torch.zeros(seq_len, device=device)
    #         non_zero_indices = [i for i, v in enumerate(r) if v != 0.0]
    #         if non_zero_indices:
    #             # Apply advantage to the tokens where the reward was non-zero
    #             av[min(non_zero_indices): max(non_zero_indices) + 1] = A_i
    #         advantage_vecs.append(av)

    #     # 3. Pad the sequences to create a single tensor
    #     return torch.nn.utils.rnn.pad_sequence(
    #         advantage_vecs, batch_first=True, padding_value=0.0
    #     )

    def compute_cal_advantages(self, trajectory: Dict) -> torch.Tensor:
        """
        Computes the advantages for CAL-based training.
        
        In this critic-free setup, the advantage is defined directly as the 
        sparse reward signal provided by the CALOracle via the CalActor. A reward 
        of -1.0 on a token means its advantage is -1.0. A reward of 0.0 means its 
        advantage is 0.0.
        
        This function simply takes those reward vectors and pads them into a
        batched tensor for the PPO learning step.
        """
        device = next(self.model.parameters()).device
        
        # The 'rewards' from the trajectory data are now the correct, sparse
        # advantage signals we want to use directly.
        advantage_vecs = [
            torch.tensor(r, device=device, dtype=torch.float32) 
            for r in trajectory["rewards"]
        ]
        
        # Pad the sequences to create a single batched tensor.
        # The padding value of 0.0 is correct, as non-penalized tokens
        # should have zero advantage.
        return torch.nn.utils.rnn.pad_sequence(
            advantage_vecs, batch_first=True, padding_value=0.0
        )

    def evaluate(self, dataloader, steps):
        del dataloader
        metrics = {}
        for name, ds in self.eval_dataset_dict.items():
            loader = DataLoader(ds, batch_size=self.args.eval_batch_size,
                                collate_fn=self.eval_dataloader_collate_fn)
            all_correct, all_len = [], []

            # force n=1, deterministic sampling
            eval_params = self.actors[0].get_sampling_params()
            eval_params.n = 1
            eval_params.temperature = self.args.eval_temperature

            for fprompts, prompts, refs in tqdm(loader, desc=f"Eval {name}"):
                outs = self.actors[0].generate(prompts=fprompts, sampling_params=eval_params)
                resp    = [o.outputs[0].text          for o in outs]
                lengths = [len(o.outputs[0].token_ids) for o in outs]

                _, infos = self.oracle.get_reward(prompts, resp, refs)
                all_correct.extend([info["is_correct"] for info in infos])
                all_len   .extend(lengths)

            accuracy = float(np.mean(all_correct)) if all_correct else 0.0
            metrics[f"eval/{name}/accuracy"]       = accuracy
            metrics[f"eval/{name}/response_tok_len"] = float(np.mean(all_len)) if all_len else 0.0

        # macro‐average across splits
        accs = [v for k,v in metrics.items() if "accuracy" in k]
        metrics["eval/average/accuracy"] = float(np.mean(accs)) if accs else 0.0
        return metrics


    def _apply_template(self, example):
        problem = example[self.args.input_key]
        example[self.args.input_key] = TEMPLATE_FACTORY[self.args.prompt_template](problem)
        return example

    def prepare_data(self, strategy, tokenizer):
        prompt_dataset = load_data_from_disk_or_hf(self.args.prompt_data)
        prompts_data = prompt_dataset[self.args.train_split].select(
            range(min(self.args.max_train, len(prompt_dataset[self.args.train_split])))
        )
        prompts_data = prompts_data.map(self._apply_template)
        self.prompts_dataset = PromptDataset(
                prompts_data, tokenizer, strategy,
                input_key="question",
                output_key="answer",
                apply_chat_template=False,
                get_reference=True,
            )
        self.prompts_dataloader = strategy.setup_dataloader(
            self.prompts_dataset, self.args.rollout_batch_size_per_device
        )
        self.eval_prompts_dataset = self.eval_prompts_dataloader = None

    def eval_dataloader_collate_fn(self, item_list):
        problems, formatted_problems, answers = [], [], []
        for item in item_list:
            problems.append(item["question"])
            formatted_problems.append(TEMPLATE_FACTORY[self.args.prompt_template](item["question"]))
            answers.append(item["answer"])
        return formatted_problems, problems, answers

# -----------------------------------------------------------------------------
# 5. Orchestrator
# -----------------------------------------------------------------------------

def run_cal_experiment(args: CALArgs):
    program, local_resources = get_program(
        args, learner_cls=CALLearner, actor_cls=CalActor
    )
    lp.launch(
        program,
        launch_type=args.launch_type,
        local_resources=local_resources,
        terminal="current_terminal",
    )

if __name__ == "__main__":
    args: CALArgs = get_default_args(CALArgs)
    args.algo = "PPO"
    args.online_evaluation = True
    args.max_train = 32
    args.num_prompt_epoch = 2
    args.max_sgd_steps = 4
    args.train_batch_size_per_device = 4
    args = default_args_validation(args)
    run_cal_experiment(args)
    args.disable_fast_tokenizer = False
    
    
    
    