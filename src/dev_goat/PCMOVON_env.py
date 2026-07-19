import gzip
import json
import logging
import math
import os

import open_clip
import torch
from ultralytics import SAM, YOLOWorld

from src.PCMGOAT_logger import PCMGOATLogger
from src.dev_goat.PCMGOAT_env import (
    PCMGOATEnv,
    PCMGOATScene,
    HistoricalVisualMemory,
    TSDFPlanner,
    get_pts_angle_goatbench,
    get_scene_bnds,
    reset_frontier_place_cache_feedback,
)
from src.utils.geom import get_cam_intr


def _load_ovon_scene_json(path):
    if path.endswith(".gz"):
        with gzip.open(path, "rt") as f:
            return json.load(f)
    with open(path, "r") as f:
        return json.load(f)


def _scene_name_from_ovon_file(scene_data_file):
    if scene_data_file.endswith(".json.gz"):
        return scene_data_file[:-len(".json.gz")]
    if scene_data_file.endswith(".json"):
        return scene_data_file[:-len(".json")]
    return scene_data_file.split(".")[0]


def _effective_ovon_episode_count(total_episodes, start_eps, max_episodes):
    start_eps = max(0, int(start_eps))
    if start_eps >= total_episodes:
        return 0
    if max_episodes is None or int(max_episodes) <= 0:
        return total_episodes - start_eps
    end_eps = min(total_episodes, start_eps + int(max_episodes))
    return max(0, end_eps - start_eps)


def _make_balanced_scene_bins(scene_episode_counts, num_instances):
    """Pack scenes into contiguous chunks with similar selected-episode totals."""
    num_scenes = len(scene_episode_counts)
    if num_scenes == 0:
        return []
    num_instances = max(1, min(int(num_instances), num_scenes))
    instance_size = int(math.ceil(num_scenes / num_instances))
    bins = []
    for idx in range(num_instances):
        start = idx * instance_size
        if start >= num_scenes:
            break
        target_size = min(instance_size, num_scenes - start)
        bins.append({"items": [], "episodes": 0, "target_size": target_size})

    sorted_scenes = sorted(scene_episode_counts, key=lambda item: (-item[1], item[0]))
    for scene_item in sorted_scenes:
        candidates = [bin_item for bin_item in bins if len(bin_item["items"]) < bin_item["target_size"]]
        target_bin = min(candidates, key=lambda bin_item: (bin_item["episodes"], len(bin_item["items"])))
        target_bin["items"].append(scene_item)
        target_bin["episodes"] += scene_item[1]

    return bins


def _flatten_scene_bins(bins):
    return [scene_file for bin_item in bins for scene_file, _ in bin_item["items"]]


def _log_scene_bins(prefix, bins):
    for idx, bin_item in enumerate(bins):
        scenes = ", ".join(
            f"{scene_file}:{episode_count}" for scene_file, episode_count in bin_item["items"]
        )
        logging.info(
            f"{prefix} instance {idx}: scenes={len(bin_item['items'])}, "
            f"episodes={bin_item['episodes']}, [{scenes}]"
        )


def prepare_ovon_navigation_goal(scene_name, episode, all_navigation_goals):
    """Adapt one HM3D-OVON episode to GOAT-style object navigation subtasks."""
    goal_category = episode["object_category"]
    goal_key = f"{scene_name}.basis.glb_{goal_category}"
    if goal_key not in all_navigation_goals:
        raise KeyError(f"OVON goal key not found: {goal_key}")

    subtask_goal = []
    for goal in all_navigation_goals[goal_key]:
        goal = dict(goal)
        goal.setdefault("children_object_categories", [])
        subtask_goal.append(goal)

    return ["object"], [subtask_goal]


class PCMOVONEnv(PCMGOATEnv):
    """HM3D-OVON adapter that reuses the GOATBench navigation pipeline."""

    def _initialize_experiment(self):
        """Initialize HM3D-OVON data while reusing the GOATBench model stack."""
        self.scene_data_path = os.path.join(os.environ.get("DATA_ROOT"), "hm3d_v0.2")
        self.scene_config_path = os.path.join(
            os.environ.get("DATA_ROOT"),
            "hm3d_annotated_basis.scene_dataset_config.json",
        )
        ovon_dir = self.cfg.get("hm3dovon_test_dir",  None)
        if ovon_dir is None:
            raise ValueError("PCMOVONEnv requires env_cfg.hm3dovon_test_dir or env_cfg.goat_test_dir")
        self.hm3dovon_test_dir = os.path.join(os.environ.get("DATA_ROOT"), ovon_dir)
        self.goat_test_dir = self.hm3dovon_test_dir

        self.sim_cfg.scene_data_path = self.scene_data_path
        self.sim_cfg.scene_config_path = self.scene_config_path

        self.cam_intr = get_cam_intr(self.sim_cfg.hfov, self.sim_cfg.img_height, self.sim_cfg.img_width)

        if self.cfg.get("scene_data_list", None) is not None:
            scene_data_list = list(self.cfg.scene_data_list)
            logging.info(f"Use configured OVON scene_data_list: {scene_data_list}")
        else:
            scene_data_list = [
                f for f in os.listdir(self.hm3dovon_test_dir)
                if f.endswith(".json") or f.endswith(".json.gz")
            ]
            scene_data_list = sorted(scene_data_list)

        num_scene = len(scene_data_list)
        total_raw_episode = 0
        num_episode = 0
        scene_episode_counts = []
        for scene_data_file in scene_data_list:
            scene_data = _load_ovon_scene_json(
                os.path.join(self.hm3dovon_test_dir, scene_data_file)
            )
            raw_count = len(scene_data["episodes"])
            selected_count = _effective_ovon_episode_count(
                raw_count,
                self.sim_cfg.start_eps,
                self.sim_cfg.num_episode_per_scene,
            )
            total_raw_episode += raw_count
            num_episode += selected_count
            scene_episode_counts.append((scene_data_file, selected_count))
        logging.info(f"Total number of OVON scenes: {num_scene};")
        logging.info(f"Total number of OVON raw episodes: {total_raw_episode};")
        logging.info(f"Total number of selected OVON episodes: {num_episode};")
        logging.info(
            "OVON selected episode counts by scene: "
            + ", ".join(f"{scene_file}:{count}" for scene_file, count in scene_episode_counts)
        )

        # actual_instances = max(1, int(self.cfg.instances))
        #if actual_instances > 1:
        #actual_bins = _make_balanced_scene_bins(scene_episode_counts, actual_instances)
        #scene_data_list = _flatten_scene_bins(actual_bins)
        #_log_scene_bins(f"OVON balanced plan for N={actual_instances}", actual_bins)

        preview_instances = int(self.cfg.get("ovon_balance_preview_instances", 12))
        #if preview_instances > 1 and preview_instances != actual_instances:
        preview_bins = _make_balanced_scene_bins(scene_episode_counts, preview_instances)
        scene_data_list = _flatten_scene_bins(preview_bins)
        scene_episode_counts = [
            (scene_file, count)
            for bin_item in preview_bins
            for scene_file, count in bin_item["items"]
        ]
        _log_scene_bins(f"OVON balanced preview for N={preview_instances}", preview_bins)

        self.scene_data_list = scene_data_list
        self.num_scene = num_scene
        self.num_episodes = num_episode
        self.num_running_episodes = num_episode

        self.all_scene_ids = os.listdir(self.scene_data_path + "/train") + os.listdir(
            self.scene_data_path + "/val"
        )

        self.detection_model = YOLOWorld(self.sim_cfg.yolo_model_name)
        logging.info(f"Load YOLO model {self.sim_cfg.yolo_model_name} successful!")
        self.sam_predictor = SAM(self.sim_cfg.sam_model_name)

        self.clip_model, _, self.clip_preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", "laion2b_s34b_b79k"
        )
        self.clip_model = self.clip_model.to(self.device)
        self.clip_tokenizer = open_clip.get_tokenizer("ViT-B-32")
        logging.info("Load CLIP model successful!")

        self.logger = PCMGOATLogger(
            voxel_size=self.sim_cfg.tsdf_grid_size,
            log_freq=self.cfg.log_freq,
            output_dir=os.path.join(os.environ.get("LOG_DIR"), self.outer_run_name),
            inner_name=self.inner_run_name,
            num_episode_per_scene=self.sim_cfg.num_episode_per_scene,
        )

        self.enable_visual_frontier_memory = bool(self.cfg.get("enable_visual_frontier_memory", False))
        self.visual_frontier_memory_cfg = self.cfg.get("visual_frontier_memory", {})
        self.enable_active = bool(self.cfg.get("enable_active", True))
        self.enable_penalty = bool(self.cfg.get("enable_penalty", True))
        self.enable_success_pose_cache = bool(self.cfg.get("enable_success_pose_cache", False))
        self.enable_historical_vp = bool(self.cfg.get("goat_enable_historical_vp", False))
        self.historical_visual_memory = None

    def _run_episode(self, scene_ndx: int):
        """
        Runs one OVON scene file. Each OVON episode is converted to one GOAT-style
        object navigation subtask so that the inherited _run_step logic can be reused.
        """
        scene_data_file = self.scene_data_list[scene_ndx]
        scene_name = _scene_name_from_ovon_file(scene_data_file)
        self.scene_id = [scene_id for scene_id in self.all_scene_ids if scene_name in scene_id][0]
        scene_data = _load_ovon_scene_json(
            os.path.join(self.hm3dovon_test_dir, scene_data_file)
        )

        num_episode_per_scene = len(scene_data["episodes"])
        if self.sim_cfg.num_episode_per_scene > 0:
            num_episode_per_scene = min(len(scene_data["episodes"]), self.sim_cfg.num_episode_per_scene)
        scene_data["episodes"] = scene_data["episodes"][
                                 self.sim_cfg.start_eps: self.sim_cfg.start_eps + num_episode_per_scene]

        all_navigation_goals = scene_data["goals_by_category"]

        logging.info(f"Loaded OVON scene {self.scene_id}")

        for episode_ndx, episode in enumerate(scene_data["episodes"]):
            logging.info(
                f"OVON Episode {episode_ndx + 1} "
                f"(epsid: {episode['episode_id']}, category: {episode['object_category']}) "
                f"/ {len(scene_data['episodes'])}"
            )
            self.episode_id = episode["episode_id"]
            all_subtask_goal_types, all_subtask_goals = prepare_ovon_navigation_goal(
                scene_name=scene_name,
                episode=episode,
                all_navigation_goals=all_navigation_goals,
            )

            finished_subtask_ids = list(self.logger.success_by_snapshot.keys())
            finished_episode_subtask = [
                subtask_id
                for subtask_id in finished_subtask_ids
                if subtask_id.startswith(f"{self.scene_id}_{episode_ndx}_{self.episode_id}_")
            ]
            if len(finished_episode_subtask) >= len(all_subtask_goals):
                logging.info(f"Scene {self.scene_id} Episode {self.episode_id} already done!")
                continue

            self.pts, self.angle = get_pts_angle_goatbench(
                episode["start_position"], episode["start_rotation"]
            )

            try:
                if getattr(self, "scene", None) is not None:
                    if getattr(self.scene, "simulator", None) is not None:
                        self.scene.simulator.close()
                        self.simulator = None
                    self.scene = None
                if getattr(self, "tsdf_planner", None) is not None:
                    self.tsdf_panner = None
            except Exception:
                pass

            scene_cls = PCMGOATScene
            self.scene = scene_cls(
                self.scene_id,
                self.sim_cfg,
                self.cg_cfg,
                self.detection_model.to("cpu"),
                self.sam_predictor,
                self.clip_model,
                self.clip_preprocess,
                self.clip_tokenizer,
            )

            floor_height = self.pts[1]
            tsdf_bnds, scene_size = get_scene_bnds(self.scene.pathfinder, floor_height)
            num_step = int(math.sqrt(scene_size) * self.sim_cfg.max_step_room_size_ratio)
            num_step = max(num_step, self.cfg.max_steps)
            self.tsdf_planner = TSDFPlanner(
                vol_bnds=tsdf_bnds,
                voxel_size=self.sim_cfg.tsdf_grid_size,
                floor_height=floor_height,
                floor_height_offset=0,
                pts_init=self.pts,
                init_clearance=self.sim_cfg.init_clearance * 2,
                save_visualization=self.cfg.save_visualization,
            )

            logging.info(
                f"\n\nScene id: {self.scene_id} - OVON Episode id "
                f"{self.episode_id} initialization successful!"
            )

            self.curr_run_name = f"{self.scene_id}_ep_{episode_ndx}_{self.episode_id}"

            self.episode_dir = os.path.join(
                os.environ.get("LOG_DIR"),
                f"{self.outer_run_name}/{self.inner_run_name}/{self.curr_run_name}",
            )
            self.eps_frontier_dir = os.path.join(self.episode_dir, "frontier")
            self.eps_snapshot_dir = os.path.join(self.episode_dir, "snapshot")
            self.eps_frontier_video_dir = os.path.join(self.episode_dir, "frontier_video")
            self.eps_visulization_dir = os.path.join(self.episode_dir, "visualization")
            self.eps_visual_point_dir = os.path.join(self.episode_dir, "visual_points")

            os.makedirs(self.eps_snapshot_dir, exist_ok=True)
            os.makedirs(self.eps_frontier_dir, exist_ok=True)
            os.makedirs(self.eps_frontier_video_dir, exist_ok=True)
            os.makedirs(self.eps_visulization_dir, exist_ok=True)
            os.makedirs(self.eps_visual_point_dir, exist_ok=True)

            self.logger.init_episode(
                self.episode_dir,
                self.eps_frontier_dir,
                self.eps_snapshot_dir,
                self.eps_frontier_video_dir,
                self.eps_visulization_dir,
            )

            self.visual_seen_mask = None
            self.frontier_place_cache = {}
            self.success_pose_cache = {}
            self.exploration_exhausted = False
            if self.enable_historical_vp:
                self.historical_visual_memory = HistoricalVisualMemory(self.cfg)
                self.historical_visual_memory.reset_episode()
            else:
                self.historical_visual_memory = None

            logging.info(
                f"\n===================STARTING OVON RUN EPISODE: "
                f"{self.curr_run_name} ===================\n"
            )

            global_step = 0
            self.global_frame_idx = 0
            for subtask_idx, (goal_type, subtask_goal) in enumerate(
                zip(all_subtask_goal_types, all_subtask_goals)
            ):
                self.subtask_id = f"{self.scene_id}_{episode_ndx}_{self.episode_id}_{subtask_idx}"
                logging.info(
                    f"\nScene {self.scene_id} Episode {episode_ndx}-{self.episode_id} "
                    f"Subtask {subtask_idx + 1}/{len(all_subtask_goals)}"
                )
                logging.info(
                    f"\nSubtask type: {goal_type}, category: "
                    f"{subtask_goal[0]['object_category']}"
                )

                subtask_metadata = self.logger.init_subtask(
                    subtask_id=self.subtask_id,
                    goal_type=goal_type,
                    subtask_goal=subtask_goal,
                    pts=self.pts,
                    scene=self.scene,
                    tsdf_planner=self.tsdf_planner,
                )
                goal_obj_ids_mapping = {
                    obj_id: [] for obj_id in subtask_metadata["goal_obj_ids"]
                }

                self.tsdf_planner.max_point = None
                self.tsdf_planner.target_point = None
                max_point_choice = None

                self.decision_history = []
                self.pending_visual_frontier_action = None
                if self.enable_visual_frontier_memory:
                    self.frontier_place_cache = reset_frontier_place_cache_feedback(
                        self.frontier_place_cache
                    )
                if self.enable_historical_vp and self.historical_visual_memory is not None:
                    self.historical_visual_memory.reset_subtask()

                subtask_info_dict = dict(
                    task_success=False,
                    reason=None,
                    goal_obj_ids_mapping=goal_obj_ids_mapping,
                    max_point_choice=max_point_choice,
                    no_navigation_target=False,
                    target_obj_ids_estimate=[],
                    locked_target_obj_id=None,
                    locked_target_snapshot_id=None,
                    locked_target_snapshot_image=None,
                    locked_target_fail_count=0,
                    locked_target_verify_fail_count=0,
                    locked_target_last_dist=None,
                    locked_target_force_close=False,
                    locked_visual_point_target=None,
                    pending_visual_point_verify=False,
                    visual_point_fail_count=0,
                    visual_point_close_retry_count=0,
                    locked_visual_point_last_dist=None,
                    visual_point_refine_count=0,
                    failed_visual_points=[],
                    failed_navigation_object_ids=[],
                    failed_navigation_object_counts={},
                    final_selected_obj_id=None,
                    historical_vp_frontier_no_progress_count=0,
                    historical_vp_cooldown=0,
                    historical_vp_last_result=None,
                )

                if self.sim_cfg.clear_up_memory_every_subtask and subtask_idx > 0:
                    self.scene.clear_up_detections()
                    self.tsdf_planner = TSDFPlanner(
                        vol_bnds=tsdf_bnds,
                        voxel_size=self.sim_cfg.tsdf_grid_size,
                        floor_height=floor_height,
                        floor_height_offset=0,
                        pts_init=self.pts,
                        init_clearance=self.sim_cfg.init_clearance * 2,
                        save_visualization=self.cfg.save_visualization,
                    )
                    self.exploration_exhausted = False

                cache_match = self._find_success_pose_cache_match(subtask_metadata)
                if cache_match is not None:
                    self._apply_success_pose_cache_match(
                        cache_match,
                        global_step,
                        subtask_metadata,
                        subtask_info_dict,
                    )
                    global_step += 1
                else:
                    for cnt_step in range(num_step):
                        self._run_step(cnt_step, global_step, subtask_metadata, subtask_info_dict)
                        global_step += 1
                        if subtask_info_dict["task_success"] or subtask_info_dict.get(
                            "no_navigation_target", False
                        ):
                            break

                self._record_success_pose_cache(subtask_metadata, subtask_info_dict)
                self._post_subtask(subtask_info_dict, subtask_metadata, goal_type)
