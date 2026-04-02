#Copyright 2024 Bytedance Ltd. and/or its affiliates
#Licensed under the Apache License, Version 2.0 (the "License");
#you may not use this file except in compliance with the License.
#You may obtain a copy of the License at
#http://www.apache.org/licenses/LICENSE-2.0
#Unless required by applicable law or agreed to in writing, #software
#distributed under the License is distributed on an "AS IS" BASIS,
#WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or #implied.
#See the License for the specific language governing permissions #and
#limitations under the License.
"""
Rollout-only PPO trainer.

This module keeps the Ray worker/bootstrap flow from RayPPOTrainer, but removes
training/update steps in the main loop. It is useful when users only want to
observe rollout generation behavior.
"""

import logging
import os
from pprint import pprint

import numpy as np
import torch
from tqdm import tqdm

from verl import DataProto
from verl.trainer.ppo.metric_utils import compute_throughout_metrics, compute_timing_metrics
from verl.trainer.ppo.ray_trainer import RayPPOTrainer
from verl.utils.debug import marked_timer


class RayPPORolloutOnlyTrainer(RayPPOTrainer):
    """A rollout-only variant of RayPPOTrainer.

    Differences from RayPPOTrainer.fit:
    - Keep only rollout generation in the inner loop.
    - Skip reward/value/advantage computation.
    - Skip critic and actor updates.
    - Keep optional generation dumping and basic timing/throughput logging.
    """

    def fit(self):
        from omegaconf import OmegaConf
        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0

        self.length_logger = logging.getLogger("length_logger_rollout_only")
        self.length_logger.setLevel(logging.INFO)
        self.length_logger.propagate = False
        if not self.length_logger.handlers:
            os.makedirs("/root/workspace/verl/logs", exist_ok=True)
            fh = logging.FileHandler("/root/workspace/verl/logs/zfklen_rollout_only.log", mode="a")
            formatter = logging.Formatter("%(asctime)s - %(message)s")
            fh.setFormatter(formatter)
            self.length_logger.addHandler(fh)

        # Reuse checkpoint loading logic to recover model/dataloader state if needed.
        self._load_checkpoint()

        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Rollout Progress")

        self.global_steps += 1
        self.max_steps_duration = 0

        for epoch in range(self.config.trainer.total_epochs):
            epoch_prompt_max_resp_len_dict = {}

            for batch_dict in self.train_dataloader:
                metrics = {}
                timing_raw = {}

                do_profile = (
                    self.global_steps in self.config.trainer.profile_steps
                    if self.config.trainer.profile_steps is not None
                    else False
                )

                with marked_timer("start_profile", timing_raw):
                    self._start_profiling(do_profile)

                batch: DataProto = DataProto.from_single_dict(batch_dict)

                if epoch >= 2:
                    sample_idx = batch.non_tensor_batch.get("sample_idx")
                    if sample_idx is not None:
                        response_lengths = np.array(
                            [epoch_prompt_max_resp_len_dict.get(str(idx), 0) for idx in sample_idx]
                        )
                        sort_indices = np.argsort(-response_lengths)
                        batch.reorder(torch.tensor(sort_indices, dtype=torch.long))
                        self.length_logger.info(
                            "batch_reordered epoch=%s step=%s original_order=%s sorted_order=%s sorted_lengths=%s",
                            epoch,
                            self.global_steps,
                            str(sample_idx),
                            str(sample_idx[sort_indices]),
                            str(response_lengths[sort_indices]),
                        )

                batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
                non_tensor_batch_keys_to_pop = ["raw_prompt_ids"]
                if "multi_modal_data" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("multi_modal_data")
                if "raw_prompt" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("raw_prompt")
                if "tools_kwargs" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("tools_kwargs")
                if "interaction_kwargs" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("interaction_kwargs")
                if "index" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("index")
                if "agent_name" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("agent_name")

                gen_batch = batch.pop(
                    batch_keys=batch_keys_to_pop,
                    non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
                )

                if "sample_idx" in batch.non_tensor_batch:
                    gen_batch.non_tensor_batch["sample_idx"] = batch.non_tensor_batch["sample_idx"]

                gen_batch.meta_info["global_steps"] = self.global_steps
                gen_batch = gen_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)

                is_last_step = self.global_steps >= self.total_training_steps

                with marked_timer("step", timing_raw):
                    with marked_timer("gen", timing_raw, color="red"):
                        if not self.async_rollout_mode:
                            gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)
                        else:
                            gen_batch_output = self.async_rollout_manager.generate_sequences(gen_batch)

                        timing_raw.update(gen_batch_output.meta_info.get("timing", {}))
                        gen_batch_output.meta_info.pop("timing", None)

                    batch = batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                    batch = batch.union(gen_batch_output)

                    if "response_mask" in batch.batch.keys():
                        response_mask = batch.batch["response_mask"]
                    else:
                        responses = batch.batch["responses"]
                        response_length = responses.size(1)
                        response_mask = batch.batch["attention_mask"][:, -response_length:]
                        batch.batch["response_mask"] = response_mask

                    if "global_token_num" not in batch.meta_info:
                        batch.meta_info["global_token_num"] = torch.sum(
                            batch.batch["attention_mask"], dim=-1
                        ).detach().cpu().tolist()

                    response_lengths = response_mask.sum(dim=-1).detach().cpu().numpy().astype(np.int32)
                    sample_idx = batch.non_tensor_batch.get("sample_idx")

                    batch_prompt_max_resp_len = {}
                    for idx in range(len(response_lengths)):
                        curr_length = int(response_lengths[idx])
                        prompt_id = str(sample_idx[idx]) if sample_idx is not None else "na"
                        prev = batch_prompt_max_resp_len.get(prompt_id)
                        if prev is None or curr_length > prev:
                            batch_prompt_max_resp_len[prompt_id] = curr_length

                    for prompt_id, curr_length in batch_prompt_max_resp_len.items():
                        prev_max_length = epoch_prompt_max_resp_len_dict.get(prompt_id, 0)
                        if curr_length > prev_max_length:
                            epoch_prompt_max_resp_len_dict[prompt_id] = curr_length
                        curr_max_length = epoch_prompt_max_resp_len_dict.get(prompt_id, curr_length)

                        self.length_logger.info(
                            "event=generate epoch=%s step=%s sample_idx=%s max_response_length=%s",
                            epoch,
                            self.global_steps,
                            prompt_id,
                            curr_max_length,
                        )

                    rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                    if rollout_data_dir:
                        with marked_timer("dump_rollout_generations", timing_raw, color="green"):
                            inputs = self.tokenizer.batch_decode(batch.batch["prompts"], skip_special_tokens=True)
                            outputs = self.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)
                            scores = [0.0] * len(outputs)
                            reward_extra_infos_dict = {}
                            if "request_id" in batch.non_tensor_batch:
                                reward_extra_infos_dict["request_id"] = batch.non_tensor_batch["request_id"].tolist()
                            self._dump_generations(
                                inputs=inputs,
                                outputs=outputs,
                                scores=scores,
                                reward_extra_infos_dict=reward_extra_infos_dict,
                                dump_path=rollout_data_dir,
                            )

                with marked_timer("stop_profile", timing_raw):
                    self._stop_profiling(do_profile)

                steps_duration = timing_raw["step"]
                self.max_steps_duration = max(self.max_steps_duration, steps_duration)

                metrics.update(
                    {
                        "rollout/global_step": self.global_steps,
                        "rollout/epoch": epoch,
                    }
                )
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))

                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))

                logger.log(data=metrics, step=self.global_steps)

                progress_bar.update(1)
                self.global_steps += 1

                if is_last_step:
                    pprint("Rollout-only run finished")
                    progress_bar.close()
                    return

                if hasattr(self.train_dataset, "on_batch_end"):
                    self.train_dataset.on_batch_end(batch=batch)
