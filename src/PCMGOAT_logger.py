import os
import json
import pickle
from collections import defaultdict
import logging
import numpy as np
import glob
import matplotlib.pyplot as plt
import matplotlib.image
from typing import Union

import habitat_sim
import pandas as pd
from .PCM_tsdf import TSDFPlanner, Frontier, SnapShot


class PCMGOATLogger:
    def __init__(
        self,
        voxel_size,
        log_freq,
        output_dir,
        inner_name,
        num_episode_per_scene=1
          # used for calculating the moving distance
    ):
        self.voxel_size = voxel_size
        self.log_freq = log_freq

        self.output_dir = output_dir
        self.inner_name = inner_name
        self.top_level_prefix_dir = os.path.join(self.output_dir, self.inner_name + '_{}.{}')

        if os.path.exists(self.top_level_prefix_dir.format('success_by_snapshot', 'pkl')):
            with open(self.top_level_prefix_dir.format('success_by_snapshot', 'pkl'), 'rb') as f:
                self.success_by_snapshot = pickle.load(f)
        else:
            self.success_by_snapshot = {}  # subtask_id -> success
        if os.path.exists(self.top_level_prefix_dir.format('success_by_distance', 'pkl')):
            with open(self.top_level_prefix_dir.format('success_by_distance', 'pkl'), 'rb') as f:
                self.success_by_distance = pickle.load(f)
        else:
            self.success_by_distance = {}  # subtask id -> success
        if os.path.exists(self.top_level_prefix_dir.format('spl_by_snapshot', 'pkl')):
            with open(self.top_level_prefix_dir.format('spl_by_snapshot', 'pkl'), 'rb') as f:
                self.spl_by_snapshot = pickle.load(f)
        else:
            self.spl_by_snapshot = {}  # subtask id -> spl
        if os.path.exists(self.top_level_prefix_dir.format('spl_by_distance', 'pkl')):
            with open(self.top_level_prefix_dir.format('spl_by_distance', 'pkl'), 'rb') as f:
                self.spl_by_distance = pickle.load(f)
        else:
            self.spl_by_distance = {}  # subtask id -> spl
        if os.path.exists(self.top_level_prefix_dir.format('success_by_task', 'pkl')):
            with open(self.top_level_prefix_dir.format('success_by_task', 'pkl'), 'rb') as f:
                self.success_by_task = pickle.load(f)
        else:
            self.success_by_task = defaultdict(dict)
        if os.path.exists(self.top_level_prefix_dir.format('spl_by_task', 'pkl')):
            with open(self.top_level_prefix_dir.format('spl_by_task', 'pkl'), 'rb') as f:
                self.spl_by_task = pickle.load(f)
        else:
            self.spl_by_task = defaultdict(dict)
        self.success_by_task = self._normalize_task_metric_dict(self.success_by_task)
        self.spl_by_task = self._normalize_task_metric_dict(self.spl_by_task)
        self.spl_by_snapshot = self._sanitize_flat_metric_dict(self.spl_by_snapshot)
        self.spl_by_distance = self._sanitize_flat_metric_dict(self.spl_by_distance)
        self.spl_by_task = self._sanitize_nested_metric_dict(self.spl_by_task)

        self.num_episode_per_scene = num_episode_per_scene

        # some sanity check
        assert (
            len(self.success_by_snapshot)
            == len(self.spl_by_snapshot)
            == len(self.success_by_distance)
            == len(self.spl_by_distance)
        ), f"{len(self.success_by_snapshot)} != {len(self.spl_by_snapshot)} != {len(self.success_by_distance)} != {len(self.spl_by_distance)}"
        assert (
            sum([len(task_res) for task_res in self.success_by_task.values()])
            == sum([len(task_res) for task_res in self.spl_by_task.values()])
            == len(self.success_by_snapshot)
        ), f"{sum([len(task_res) for task_res in self.success_by_task.values()])} != {sum([len(task_res) for task_res in self.spl_by_task.values()])} != {len(self.success_by_snapshot)}"

        # logging for episode
        self.episode_dir = None

        # logging for subtask
        self.subtask_object_observe_dir = None
        self.pts_voxels = np.empty((0, 2))
        self.subtask_explore_dist = 0.0
        self.step_meta_df = pd.DataFrame({})

    @staticmethod
    def _normalize_task_metric_dict(metric_dict):
        normalized = defaultdict(dict)
        if metric_dict is None:
            return normalized
        if not isinstance(metric_dict, dict):
            return normalized
        for task_name, task_res in metric_dict.items():
            if isinstance(task_res, dict):
                normalized[task_name].update(task_res)
            elif isinstance(task_res, (list, tuple)):
                for idx, value in enumerate(task_res):
                    normalized[task_name][str(idx)] = value
            else:
                normalized[task_name][str(task_name)] = task_res
        return normalized

    @staticmethod
    def _sanitize_metric_value(value, default=0.0):
        try:
            value = float(value)
        except (TypeError, ValueError):
            return default
        if not np.isfinite(value):
            return default
        return value

    @classmethod
    def _sanitize_flat_metric_dict(cls, metric_dict):
        if not isinstance(metric_dict, dict):
            return {}
        return {key: cls._sanitize_metric_value(value) for key, value in metric_dict.items()}

    @classmethod
    def _sanitize_nested_metric_dict(cls, metric_dict):
        sanitized = defaultdict(dict)
        if not isinstance(metric_dict, dict):
            return sanitized
        for task_name, task_res in metric_dict.items():
            if not isinstance(task_res, dict):
                continue
            sanitized[task_name].update(cls._sanitize_flat_metric_dict(task_res))
        return sanitized

    @staticmethod
    def _metric_mean(values):
        values = list(values)
        if len(values) == 0:
            return 0.0
        values = [PCMGOATLogger._sanitize_metric_value(value) for value in values]
        return float(np.mean(np.asarray(values)))

    @classmethod
    def _compute_spl(cls, success, gt_distance, explored_distance):
        success = cls._sanitize_metric_value(success)
        gt_distance = cls._sanitize_metric_value(gt_distance)
        explored_distance = cls._sanitize_metric_value(explored_distance)
        denominator = max(gt_distance, explored_distance)
        if denominator <= 0:
            return 0.0
        return cls._sanitize_metric_value(success * gt_distance / denominator)

    def _append_episode_details(self, title, lines):
        if self.episode_dir is None:
            return
        details_path = os.path.join(self.episode_dir, "details.txt")
        with open(details_path, "a") as file:
            file.write(f"\n==> {title}\n")
            for line in lines:
                file.write(f"{line}\n")
            file.write("\n")

    def save_results(self):
        # some sanity check
        assert (
            len(self.success_by_snapshot)
            == len(self.spl_by_snapshot)
            == len(self.success_by_distance)
            == len(self.spl_by_distance)
        ), f"{len(self.success_by_snapshot)} != {len(self.spl_by_snapshot)} != {len(self.success_by_distance)} != {len(self.spl_by_distance)}"
        assert (
            sum([len(task_res) for task_res in self.success_by_task.values()])
            == sum([len(task_res) for task_res in self.spl_by_task.values()])
            == len(self.success_by_snapshot)
        ), f"{sum([len(task_res) for task_res in self.success_by_task.values()])} != {sum([len(task_res) for task_res in self.spl_by_task.values()])} != {len(self.success_by_snapshot)}"

        with open(self.top_level_prefix_dir.format('success_by_snapshot', 'pkl'), "wb") as f:
            pickle.dump(self.success_by_snapshot, f)
        with open(self.top_level_prefix_dir.format('success_by_distance', 'pkl'), "wb") as f:
            pickle.dump(self.success_by_distance, f)
        self.spl_by_snapshot = self._sanitize_flat_metric_dict(self.spl_by_snapshot)
        self.spl_by_distance = self._sanitize_flat_metric_dict(self.spl_by_distance)
        self.spl_by_task = self._sanitize_nested_metric_dict(self.spl_by_task)

        with open(self.top_level_prefix_dir.format('spl_by_snapshot', 'pkl'), "wb") as f:
            pickle.dump(self.spl_by_snapshot, f)
        with open(self.top_level_prefix_dir.format('spl_by_distance', 'pkl'), "wb") as f:
            pickle.dump(self.spl_by_distance, f)
        with open(self.top_level_prefix_dir.format('success_by_task', 'pkl'), "wb") as f:
            pickle.dump(self.success_by_task, f)
        with open(self.top_level_prefix_dir.format('spl_by_task', 'pkl'), "wb") as f:
            pickle.dump(self.spl_by_task, f)

    def aggregate_results(self):
        # aggregate the results into a single file
        filenames_to_merge = [
            "success_by_snapshot",
            "spl_by_snapshot",
            "success_by_distance",
            "spl_by_distance",
        ]
        for filename in filenames_to_merge:
            all_results = {}
            all_results_paths = glob.glob(
                os.path.join(self.output_dir, f"*_{filename}.pkl")
            )
            for results_path in all_results_paths:
                with open(results_path, "rb") as f:
                    all_results.update(pickle.load(f))
            if filename.startswith("spl_"):
                all_results = self._sanitize_flat_metric_dict(all_results)
            logging.info(
                f"Total {filename} results: {100 * self._metric_mean(all_results.values()):.2f}, len: {len(all_results)}"
            )
            with open(os.path.join(self.output_dir, f"{filename}.pkl"), "wb") as f:
                pickle.dump(all_results, f)
        filenames_to_merge = ["success_by_task", "spl_by_task"]
        for filename in filenames_to_merge:
            all_results = {}
            all_results_paths = glob.glob(
                os.path.join(self.output_dir, f"*_{filename}.pkl")
            )
            for results_path in all_results_paths:
                with open(results_path, "rb") as f:
                    separate_stat = self._normalize_task_metric_dict(pickle.load(f))
                    for task_name, task_res in separate_stat.items():
                        if task_name not in all_results:
                            all_results[task_name] = {}
                        all_results[task_name].update(task_res)
            if filename == "spl_by_task":
                all_results = self._sanitize_nested_metric_dict(all_results)
            for task_name, task_res in all_results.items():
                logging.info(
                    f"Total {filename} results for {task_name}: {100 * self._metric_mean(task_res.values()):.2f}, len: {len(task_res)}"
                )
            with open(os.path.join(self.output_dir, f"{filename}.pkl"), "wb") as f:
                pickle.dump(all_results, f)

    def log_subtask_result(
        self,
        success_by_snapshot: bool,
        success_by_distance: bool,
        subtask_id: str,
        gt_subtask_explore_dist: float,
        goal_type: str,
        n_total_snapshots,
        n_total_frames,
    ):
        if success_by_snapshot:
            self.success_by_snapshot[subtask_id] = 1.0
        else:
            self.success_by_snapshot[subtask_id] = 0.0
        if success_by_distance:
            self.success_by_distance[subtask_id] = 1.0
        else:
            self.success_by_distance[subtask_id] = 0.0

        # calculate the SPL
        self.spl_by_snapshot[subtask_id] = self._compute_spl(
            self.success_by_snapshot[subtask_id],
            gt_subtask_explore_dist,
            self.subtask_explore_dist,
        )
        try:
            gt_path_valid = np.isfinite(float(gt_subtask_explore_dist))
        except (TypeError, ValueError):
            gt_path_valid = False
        if self.success_by_distance[subtask_id] > 0 and not gt_path_valid:
            self.spl_by_distance[subtask_id] = 1.0
        else:
            self.spl_by_distance[subtask_id] = self._compute_spl(
                self.success_by_distance[subtask_id],
                gt_subtask_explore_dist,
                self.subtask_explore_dist,
            )

        self.success_by_task.setdefault(goal_type, {})[subtask_id] = self.success_by_distance[subtask_id]
        self.spl_by_task.setdefault(goal_type, {})[subtask_id] = self.spl_by_distance[subtask_id]

        self._append_episode_details(
            f"Subtask {subtask_id} result",
            [
                f"goal_type: {goal_type}",
                f"success_by_snapshot: {self.success_by_snapshot[subtask_id]}",
                f"success_by_distance: {self.success_by_distance[subtask_id]}",
                f"spl_by_snapshot: {self.spl_by_snapshot[subtask_id]}",
                f"spl_by_distance: {self.spl_by_distance[subtask_id]}",
                f"subtask_explore_dist: {self.subtask_explore_dist}",
                f"gt_subtask_explore_dist: {gt_subtask_explore_dist}",
                f"gt_path_valid: {gt_path_valid}",
                f"n_total_snapshots: {n_total_snapshots}",
                f"n_total_frames: {n_total_frames}",
                f"running_success_rate_by_snapshot: {100 * self._metric_mean(self.success_by_snapshot.values()):.2f}",
                f"running_success_rate_by_distance: {100 * self._metric_mean(self.success_by_distance.values()):.2f}",
                f"running_spl_by_snapshot: {100 * self._metric_mean(self.spl_by_snapshot.values()):.2f}",
                f"running_spl_by_distance: {100 * self._metric_mean(self.spl_by_distance.values()):.2f}",
                f"running_success_rate_for_{goal_type}: {100 * self._metric_mean(self.success_by_task[goal_type].values()):.2f}",
                f"running_spl_for_{goal_type}: {100 * self._metric_mean(self.spl_by_task[goal_type].values()):.2f}",
            ],
        )

        logging.info(
            f"Subtask {subtask_id} finished, {self.subtask_explore_dist} length"
        )
        logging.info(
            f"Subtask spl by snapshot: {self.spl_by_snapshot[subtask_id]}, spl by distance: {self.spl_by_distance[subtask_id]}"
        )

        logging.info(
            f"Success rate by snapshot: {100 * self._metric_mean(self.success_by_snapshot.values()):.2f}"
        )
        logging.info(
            f"Success rate by distance: {100 * self._metric_mean(self.success_by_distance.values()):.2f}"
        )
        logging.info(
            f"SPL by snapshot: {100 * self._metric_mean(self.spl_by_snapshot.values()):.2f}"
        )
        logging.info(
            f"SPL by distance: {100 * self._metric_mean(self.spl_by_distance.values()):.2f}"
        )

        for task_name, success_dict in self.success_by_task.items():
            logging.info(
                f"Success rate for {task_name}: {100 * self._metric_mean(success_dict.values()):.2f}"
            )
        for task_name, spl_dict in self.spl_by_task.items():
            logging.info(
                f"SPL for {task_name}: {100 * self._metric_mean(spl_dict.values()):.2f}"
            )

        logging.info(
            f"Total snapshots/Total frames: {n_total_snapshots}/{n_total_frames}"
        )

        # clear the subtask logging
        self.eps_subtask_dir = None
        self.subtask_object_observe_dir = None
        self.pts_voxels = np.empty((0, 2))
        self.subtask_explore_dist = 0.0
        #self.step_meta_df = pd.DataFrame({})

    def init_episode(
        self,
        episode_dir,
        eps_frontier_dir,
        eps_snapshot_dir,
        eps_frontier_video_dir,
        eps_visualization_dir,
    ):
        self.episode_dir = episode_dir
        self.eps_frontier_dir = eps_frontier_dir
        self.eps_snapshot_dir = eps_snapshot_dir
        self.eps_frontier_video_dir = eps_frontier_video_dir
        self.eps_visualization_dir = eps_visualization_dir

    def init_subtask(
        self,
        subtask_id,
        goal_type,
        subtask_goal,
        pts,
        scene,  # used to get image goal observation and use its pathfinder
        tsdf_planner: TSDFPlanner,
    ):
        self.eps_subtask_dir = os.path.join(self.episode_dir, subtask_id)
        self.subtask_object_observe_dir = os.path.join(self.eps_subtask_dir, "object_observations")
        os.makedirs(self.eps_subtask_dir, exist_ok=True)
        os.makedirs(self.subtask_object_observe_dir, exist_ok=True)

        # determine the navigation goals
        goal_category = subtask_goal[0]["object_category"]
        goal_obj_ids = [x["object_id"] for x in subtask_goal]
        goal_obj_ids = [int(x.split("_")[-1]) for x in goal_obj_ids]
        if goal_type != "object":
            assert len(goal_obj_ids) == 1, f"{len(goal_obj_ids)} != 1"

        goal_positions = [x["position"] for x in subtask_goal]
        goal_positions_voxel = [tsdf_planner.habitat2voxel(p) for p in goal_positions]

        viewpoints = [
            view_point["agent_state"]["position"]
            for goal in subtask_goal
            for view_point in goal["view_points"]
        ]
        # get the shortest distance from current position to the viewpoints
        all_distances = []
        for viewpoint in viewpoints:
            path = habitat_sim.ShortestPath()
            path.requested_start = pts
            path.requested_end = viewpoint
            found_path = scene.pathfinder.find_path(path)
            if not found_path:
                all_distances.append(np.inf)
            else:
                all_distances.append(path.geodesic_distance)
        gt_subtask_explore_dist = min(all_distances) + 1e-6

        # Prepare metadata for the subtask
        subtask_metadata = {
            "question_id": subtask_id,
            "question": None,
            "image": None,
            "answer": goal_category,
            "goal_obj_ids": goal_obj_ids,  # this is a list of obj id, since for object class type, there will be multiple target objects
            "class": goal_category,
            "goal_positions_voxel": goal_positions_voxel,  # also a list of positions for possible multiple objects
            "task_type": goal_type,
            "viewpoints": viewpoints,
            "gt_subtask_explore_dist": gt_subtask_explore_dist,
        }
        # format question according to the goal type
        if goal_type == "object":
            subtask_metadata["question"] = f"Can you find the {goal_category}?"
        elif goal_type == "description":
            subtask_metadata["question"] = (
                f"Could you find the object exactly described as the '{subtask_goal[0]['lang_desc']}'?"
            )
        else:
            subtask_metadata["question"] = (
                f"Could you find the exact object captured at the center of the following image? You need to pay attention to the environment and find the exact object."
            )
            view_pos_dict = subtask_goal[0]["view_points"][0]["agent_state"]
            obs, _ = scene.get_observation(
                pts=view_pos_dict["position"], rotation=view_pos_dict["rotation"]
            )
            plt.imsave(
                os.path.join(self.eps_subtask_dir, "image_goal.png"),
                obs["color_sensor"],
            )
            subtask_metadata["image"] = f"{self.eps_subtask_dir}/image_goal.png"

        self.pts_voxels = np.empty((0, 2))
        self.pts_voxels = np.vstack(
            [self.pts_voxels, tsdf_planner.habitat2voxel(pts)[:2]]
        )
        self.subtask_explore_dist = 0.0

        return subtask_metadata

    def log_step(self, global_step, cnt_step, pts_voxel, step_metadata: dict, logging_data: dict, all_scores: dict=None):
        self.pts_voxels = np.vstack([self.pts_voxels, pts_voxel])
        self.subtask_explore_dist += (
            np.linalg.norm(self.pts_voxels[-1] - self.pts_voxels[-2]) * self.voxel_size
        )
        step_metadata.update(
            dict(global_step=global_step,
                 subtask_step=cnt_step,
                 subtask_explore_dist=np.linalg.norm(self.pts_voxels[-1] - self.pts_voxels[-2]) * self.voxel_size,
                 acc_subtask_explore_dist=self.subtask_explore_dist))
        self.step_meta_df = pd.concat([self.step_meta_df, pd.DataFrame([step_metadata])], ignore_index=True)
        # save every step
        self.step_meta_df.to_pickle(os.path.join(self.episode_dir, 'step_meta_df_results.pkl'))
        
        if cnt_step % self.log_freq == 0:
            with open(f'{self.episode_dir}/details.txt', 'a') as file:
                file.write(f'==> global_step {global_step} / step {cnt_step}: \n\n')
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

    def log_pose_cache_jump(
        self,
        global_step,
        cnt_step,
        pts_voxels_path,
        geodesic_distance,
        step_metadata: dict,
        logging_data: dict,
    ):
        pts_voxels_path = np.asarray(pts_voxels_path)
        if pts_voxels_path.ndim != 2 or pts_voxels_path.shape[1] != 2:
            raise ValueError(f"Expected Nx2 voxel path, got {pts_voxels_path.shape}")

        if len(pts_voxels_path) > 1:
            self.pts_voxels = np.vstack([self.pts_voxels, pts_voxels_path[1:]])

        # save_topdown_visualization plots pts_voxels[:-1], so keep a duplicate
        # endpoint for cache jumps to render the final path segment.
        if len(self.pts_voxels) > 0:
            self.pts_voxels = np.vstack([self.pts_voxels, self.pts_voxels[-1]])

        self.subtask_explore_dist += float(geodesic_distance)
        step_metadata.update(
            dict(
                global_step=global_step,
                subtask_step=cnt_step,
                subtask_explore_dist=float(geodesic_distance),
                acc_subtask_explore_dist=self.subtask_explore_dist,
            )
        )
        self.step_meta_df = pd.concat([self.step_meta_df, pd.DataFrame([step_metadata])], ignore_index=True)
        self.step_meta_df.to_pickle(os.path.join(self.episode_dir, 'step_meta_df_results.pkl'))

        if cnt_step % self.log_freq == 0:
            with open(f'{self.episode_dir}/details.txt', 'a') as file:
                file.write(f'==> global_step {global_step} / step {cnt_step}: \n\n')
                for k, v in logging_data.items():
                    file.write(f'{k}\n{v}\n\n')
                    
    def save_topdown_visualization(
        self, global_step, cnt_step, subtask_id, subtask_metadata, goal_obj_ids_mapping, fig
    ):
        assert self.episode_dir is not None
        ax1 = fig.axes[0]
        ax1.plot(
            self.pts_voxels[:-1, 1], self.pts_voxels[:-1, 0], linewidth=1, color="white"
        )
        ax1.scatter(self.pts_voxels[0, 1], self.pts_voxels[0, 0], c="white", s=50)  # 起点画白点

        # add target object bbox
        for goal_id, goal_pos_voxel in zip(
            subtask_metadata["goal_obj_ids"], subtask_metadata["goal_positions_voxel"]
        ):
            color = "green" if len(goal_obj_ids_mapping[goal_id]) > 0 else "red"
            ax1.scatter(goal_pos_voxel[1], goal_pos_voxel[0], c=color, s=120)

        fig.tight_layout()
        plt.savefig(os.path.join(self.eps_visualization_dir, f"{global_step}_{cnt_step}_{subtask_id}.png"))
        plt.close()

    def save_frontier_visualization(
        self,
        global_step,
        cnt_step,
        subtask_id,
        tsdf_planner: TSDFPlanner,
        max_point_choice: Union[SnapShot, Frontier],
        global_caption,
    ):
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
        plt.savefig(
            os.path.join(self.eps_frontier_video_dir, f"{global_step}_{cnt_step}_{subtask_id}.png")
        )
        plt.close()
