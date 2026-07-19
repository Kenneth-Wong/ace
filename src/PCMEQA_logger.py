import os
import json
import pickle
import logging
import numpy as np
import glob
import re
from typing import TYPE_CHECKING, Union
import pandas as pd

if TYPE_CHECKING:
    from .PCM_tsdf import TSDFPlanner, Frontier, SnapShot


class PCMEQALogger:
    def __init__(
        self,
        voxel_size,  # used for calculating the moving distance
        log_freq,
        output_dir,
        inner_name
    ):
        self.voxel_size = voxel_size
        self.log_freq = log_freq

        self.output_dir = output_dir
        self.inner_name = inner_name
        self.top_level_prefix_dir = os.path.join(self.output_dir, self.inner_name+'_{}.{}')

        if os.path.exists(self.top_level_prefix_dir.format('success_list', 'json')):
            with open(self.top_level_prefix_dir.format('success_list', 'json'), 'r') as f:
                self.success_list = json.load(f)
        else:
            self.success_list = []

        if os.path.exists(self.top_level_prefix_dir.format('fail_list', 'json')):
            with open(self.top_level_prefix_dir.format('fail_list', 'json'), 'r') as f:
                self.fail_list = json.load(f)
        else:
            self.fail_list = []

        if os.path.exists(self.top_level_prefix_dir.format('path_length_list', 'pkl')):
            with open(self.top_level_prefix_dir.format('path_length_list', 'pkl'), 'rb') as f:
                self.path_length_list = pickle.load(f)
        else:
            self.path_length_list = {}

        if os.path.exists(self.top_level_prefix_dir.format('gpt_answer', 'json')):
            with open(self.top_level_prefix_dir.format('gpt_answer', 'json'), 'r') as f:
                self.gpt_answer_list = json.load(f)
        else:
            self.gpt_answer_list = []

        n_success = len(self.success_list)
        n_fail = len(self.fail_list)
        self.n_total = n_success + n_fail

        # some sanity check
        assert n_success == len(
            self.path_length_list
        ), f"{n_success} != {len(self.path_length_list)}"
        assert n_success == len(
            self.gpt_answer_list
        ), f"{n_success} != {len(self.gpt_answer_list)}"

        # logging for episode
        self.episode_dir = None
        self.pts_voxels = np.empty((0, 2))
        self.explore_dist = 0
        self.step_meta_df = pd.DataFrame({})

    def save_results(self):
        # sanity check
        assert len(self.success_list) == len(self.path_length_list)
        assert len(self.success_list) == len(self.gpt_answer_list)

        with open(self.top_level_prefix_dir.format('success_list', 'json'), 'w') as f:
            json.dump(self.success_list, f, indent=4)
        with open(self.top_level_prefix_dir.format('path_length_list', 'pkl'), 'wb') as f:
            pickle.dump(self.path_length_list, f)
        with open(self.top_level_prefix_dir.format('fail_list', 'json'), 'w') as f:
            json.dump(self.fail_list, f, indent=4)
        with open(self.top_level_prefix_dir.format('gpt_answer', 'json'), 'w') as f:
            json.dump(self.gpt_answer_list, f, indent=4)

    def aggregate_results(self):
        # aggregate the results from different splits into a single file
        def instance_result_paths(suffix):
            pattern = os.path.join(self.output_dir, f'*_{suffix}')
            instance_re = re.compile(rf'^(\d+)_of_(\d+)_{re.escape(suffix)}$')

            def sort_key(path):
                match = instance_re.match(os.path.basename(path))
                return int(match.group(1)), int(match.group(2))

            paths = [
                path for path in glob.glob(pattern)
                if instance_re.match(os.path.basename(path))
            ]
            return sorted(paths, key=sort_key)

        def append_unique(target, values):
            seen = set(target)
            for value in values:
                if value not in seen:
                    target.append(value)
                    seen.add(value)

        success_list = []
        fail_list = []
        path_length_list = {}
        all_success_list_paths = instance_result_paths('success_list.json')
        all_fail_list_paths = instance_result_paths('fail_list.json')
        all_path_length_list_paths = instance_result_paths('path_length_list.pkl')
        for success_list_path in all_success_list_paths:
            with open(success_list_path, "r") as f:
                append_unique(success_list, json.load(f))
        for fail_list_path in all_fail_list_paths:
            with open(fail_list_path, "r") as f:
                append_unique(fail_list, json.load(f))
        for path_length_list_path in all_path_length_list_paths:
            with open(path_length_list_path, "rb") as f:
                path_length_list.update(pickle.load(f))

        with open(os.path.join(self.output_dir, "success_list.json"), "w") as f:
            json.dump(success_list, f, indent=4)
        with open(os.path.join(self.output_dir, "fail_list.json"), "w") as f:
            json.dump(fail_list, f, indent=4)
        with open(os.path.join(self.output_dir, self.output_dir.split("/")[-1]+"_path_length_list.pkl"), "wb") as f:
            pickle.dump(path_length_list, f)

        gpt_answer_list = []
        seen_question_ids = set()
        all_gpt_answer_list_paths = instance_result_paths('gpt_answer.json')
        for gpt_answer_list_path in all_gpt_answer_list_paths:
            with open(gpt_answer_list_path, "r") as f:
                for item in json.load(f):
                    question_id = item.get("question_id") if isinstance(item, dict) else None
                    if question_id is not None:
                        if question_id in seen_question_ids:
                            continue
                        seen_question_ids.add(question_id)
                    gpt_answer_list.append(item)

        with open(os.path.join(self.output_dir, self.output_dir.split("/")[-1]+"_gpt_answer.json"), "w") as f:
            json.dump(gpt_answer_list, f, indent=4)

    def log_episode_result(
        self,
        success: bool,
        question,
        answer,
        question_id,
        extra_answers,
        question_category,
        explore_dist,
        gpt_answer,
        n_total_snapshots,
        n_total_frames,
    ):
        if success:
            if question_id not in self.success_list:
                self.success_list.append(question_id)
            self.path_length_list[question_id] = explore_dist
            self.gpt_answer_list.append({"question_id": question_id, "answer": gpt_answer, "question": question,
                                         "gt_answer": answer,
                                         "extra_answers": extra_answers,
                                         "category": question_category})
            logging.info(
                f"Question id {question_id} finish successfully, {explore_dist} length"
            )
        else:
            if question_id not in self.fail_list:
                self.fail_list.append(question_id)
            logging.info(f"Question id {question_id} failed, {explore_dist} length")

        logging.info(
            f"Mean path length for success exploration: {np.mean(list(self.path_length_list.values()))}"
        )
        logging.info(
            f"Total snapshots/Total frames: /{n_total_snapshots}/{n_total_frames}"
        )

        self.step_meta_df.to_pickle(os.path.join(self.episode_dir, 'step_meta_df_results.pkl'))

        self.n_total += 1

        # clear up the episode log
        self.episode_dir = None
        self.pts_voxels = np.empty((0, 2))
        self.explore_dist = 0
        self.step_meta_df = pd.DataFrame({})

    def init_episode(
        self,
        episode_dir,
        eps_chosen_snapshot_dir,
        eps_frontier_dir,
        eps_snapshot_dir,
        eps_frontier_video_dir,
        eps_visualization_dir,
        init_pts_voxel,
    ):
        self.episode_dir = episode_dir
        self.eps_chosen_snapshot_dir = eps_chosen_snapshot_dir
        self.eps_frontier_dir = eps_frontier_dir
        self.eps_snapshot_dir = eps_snapshot_dir
        self.eps_frontier_video_dir = eps_frontier_video_dir
        self.eps_visualization_dir = eps_visualization_dir

        self.pts_voxels = np.empty((0, 2))
        self.pts_voxels = np.vstack([self.pts_voxels, init_pts_voxel])

        self.explore_dist = 0
        self.step_meta_df = pd.DataFrame({})

    def log_step(self, cnt_step, pts_voxel, step_metadata: dict, logging_data: dict, all_scores: dict=None):
        self.pts_voxels = np.vstack([self.pts_voxels, pts_voxel])
        self.explore_dist += (
            np.linalg.norm(self.pts_voxels[-1] - self.pts_voxels[-2]) * self.voxel_size
        )

        step_metadata.update(dict(explore_dist=np.linalg.norm(self.pts_voxels[-1] - self.pts_voxels[-2]) * self.voxel_size,
                                  acc_explore_dist=self.explore_dist))
        self.step_meta_df = pd.concat([self.step_meta_df, pd.DataFrame([step_metadata])], ignore_index=True)
        # save every step
        self.step_meta_df.to_pickle(os.path.join(self.episode_dir, 'step_meta_df_results.pkl'))

        if cnt_step % self.log_freq == 0:
            # eps_cur_step_dir = os.path.join(self.episode_dir, f"step{cnt_step}")
            # assert os.path.isdir(eps_cur_step_dir), f"The dir for step {cnt_step} is not created."

            with open(f'{self.episode_dir}/details.txt', 'a') as file:
                file.write(f'==> step {cnt_step}: \n\n')
                for k, v in logging_data.items():
                    file.write(f'{k}\n{v}\n\n')
            if all_scores:
                with open(f'{self.episode_dir}/frontier_scores.jsonl', 'a') as file:
                    for fid, item in all_scores.items():
                        record = {
                            "step": cnt_step,
                            "frontier_id": fid,
                            "image": item["frontier"].image,
                            "task_cue": item["task_cue"],
                            "active_value": item["active_value"],
                            "task_cue_active_combined": item["task_cue_active_combined"],
                            "osc_penalty": item["osc_penalty"],
                            "loop_penalty": item["loop_penalty"],
                            "low_progress_penalty": item["low_progress_penalty"],
                            "final_score": item["final_score"],
                        }
                        for optional_key in (
                            "visual_reject_score",
                            "visual_seen_ratio",
                            "visual_exit_likeness",
                            "visual_place_type",
                            "frontier_place_confidence",
                            "frontier_place_cache_hit",
                            "frontier_place_cache_key",
                            "frontier_place_reject_count",
                            "frontier_stale_count",
                            "frontier_productive_count",
                            "frontier_selected_count",
                            "frontier_delta_seen_ratio",
                            "frontier_successor_reason",
                            "frontier_successor_dist_m",
                            "frontier_successor_forward_m",
                            "frontier_successor_lateral_m",
                            "frontier_inherited_from_chosen_id",
                            "frontier_inherited_from_cache_key",
                            "frontier_inherited_prev_stale_count",
                            "frontier_inherited_prev_productive_count",
                            "visual_effective_task_cue",
                            "visual_reject_reason",
                        ):
                            if optional_key in item:
                                record[optional_key] = item[optional_key]
                        file.write(json.dumps(record) + "\n")

    def save_topdown_visualization(self, cnt_step, fig):
        import matplotlib.pyplot as plt

        assert self.episode_dir is not None
        ax1 = fig.axes[0]
        ax1.plot(
            self.pts_voxels[:-1, 1], self.pts_voxels[:-1, 0], linewidth=1, color="white"
        )

        fig.tight_layout()
        plt.savefig(os.path.join(self.eps_visualization_dir, "{}_map.png".format(cnt_step)))
        plt.close()

    def save_frontier_visualization(
        self,
        cnt_step,
        tsdf_planner: "TSDFPlanner",
        max_point_choice: Union["SnapShot", "Frontier"],
        global_caption,
    ):
        import matplotlib.image
        import matplotlib.pyplot as plt

        from .PCM_tsdf import Frontier, SnapShot

        assert self.episode_dir is not None
        num_images = len(tsdf_planner.frontiers)
        if type(max_point_choice) == SnapShot:
            num_images += 1
        side_length = int(np.sqrt(num_images)) + 1
        side_length = max(2, side_length)
        fig, axs = plt.subplots(side_length, side_length, figsize=(20, 20))
        for h_idx in range(side_length):
            for w_idx in range(side_length):
                axs[h_idx, w_idx].axis("off")
                i = h_idx * side_length + w_idx
                if (i < num_images - 1) or (
                    i < num_images and type(max_point_choice) == Frontier
                ):
                    img_path = os.path.join(
                        self.eps_frontier_dir, tsdf_planner.frontiers[i].image
                    )
                    img = matplotlib.image.imread(img_path)
                    axs[h_idx, w_idx].imshow(img)
                    if (
                        type(max_point_choice) == Frontier
                        and max_point_choice.image == tsdf_planner.frontiers[i].image
                    ):
                        axs[h_idx, w_idx].set_title("Chosen")
                elif i == num_images - 1 and type(max_point_choice) == SnapShot:
                    img_path = os.path.join(
                        self.eps_snapshot_dir, max_point_choice.image
                    )
                    img = matplotlib.image.imread(img_path)
                    axs[h_idx, w_idx].imshow(img)
                    axs[h_idx, w_idx].set_title("Snapshot Chosen")
        fig.suptitle(global_caption, fontsize=16)
        plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
        plt.savefig(os.path.join(self.eps_frontier_video_dir, f"{cnt_step}.png"))
        plt.close()
