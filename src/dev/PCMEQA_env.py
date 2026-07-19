import gzip
import json
import logging
import math
import os
import random
import requests
import shutil
import traceback
import habitat_sim
import torch

import pandas as pd
import numpy as np
from omegaconf.dictconfig import DictConfig

import open_clip
from ultralytics import YOLOWorld, SAM

from PIL import Image, ImageDraw
from src.dev.PCMEQA_agent import *
from src.PCM_tsdf import *
from src.utils.geom import get_scene_bnds
from src.utils.utils import get_pts_angle_aeqa
from src.PCMEQA_logger import *
from src.api import *
from src.utils.utils import *
from src.utils.stitch import *
from src.utils.habitat import *
from src.dev.agent_core import agent_snapshot_answer_or_approach, agent_classify_frontier_place_types, \
    select_frontiers, agent_reactive_task_cue, agent_active_hidden_space
from src.dev.visual_frontier_memory import update_frontier_place_cache_from_scores, \
    update_frontier_stale_from_delta, update_visual_seen_mask_from_views


class Env:
    """
    Base class for creating an environment for embodied navigation tasks.
    This class defines the setup, logging, running, and evaluation of episodes.
    """

    def __init__(self, cfg: DictConfig):
        """
        Initializes the environment with the provided configuration.

        Args:
            cfg (dict): Configuration dictionary containing environment, simulation, and agent settings.
        """
        self.task = cfg.task
        self.cfg = cfg.env_cfg
        self.sim_cfg = cfg.sim_cfg
        self.sim_cfg.seed = self.cfg.seed
        self.cg_cfg = cfg.cg_cfg
        self.vlm_cfg = cfg.vlm_cfg
        if self.cfg.name == 'default':
            self.cfg.name = f'default_{random.randint(0, 1000)}'
        self.outer_run_name = self.task + '_' + self.cfg.name
        self.inner_run_name = f'{self.cfg.instance}_of_{self.cfg.instances}'
        self.curr_run_name = "Not initialized"
        self._initialize_logging()
        self.num_episodes = 0
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._initialize_experiment()

    def _initialize_logging(self):
        """
        Initializes logging for the environment.

        Args:
            cfg (dict): Configuration dictionary containing logging settings.
        """
        self.log_file = os.path.join(os.environ.get("LOG_DIR"), f'{self.outer_run_name}/{self.inner_run_name}.txt')
        os.makedirs(os.path.dirname(self.log_file), exist_ok=True)
        if self.cfg.parallel:
            logging.basicConfig(
                filename=self.log_file,
                level=logging.INFO,
                format='%(asctime)s %(levelname)s: %(message)s'
            )
        else:
            logging.basicConfig(
                # filename=self.log_file,
                level=logging.INFO,
                format='%(asctime)s %(levelname)s: %(message)s',
                handlers=[
                    logging.FileHandler(self.log_file),
                    logging.StreamHandler(),
                ],
            )

    def _initialize_experiment(self):
        """
        Abstract method for setting up the environment and initializing all required variables.
        Should be implemented in derived classes.
        """
        raise NotImplementedError

    def run_experiment(self):
        """
        Runs the experiment by iterating over episodes.
        """
        instance_size = math.ceil(self.num_episodes / self.cfg.instances)  # 1000
        start_ndx = self.cfg.instance * instance_size

        if self.cfg.instances > 1:
            end_ndx = min(start_ndx + instance_size, self.num_episodes)
        else:
            end_ndx = min(start_ndx + self.cfg.num_episodes, self.num_episodes)

        for episode_ndx in range(start_ndx, end_ndx):
            # here, self.cfg.num_episodes is num of episodes per instances, while self.num_episodes is
            # num of total episodes
            # if episode_ndx not in [4, 9]:
            #     continue
            # 正式运行时，已经跑的跳过；debug时不执行
            if not self.cfg.debug and (self.all_questions[
                                           episode_ndx]["question_id"] in self.logger.success_list or
                                       self.all_questions[episode_ndx]["question_id"] in self.logger.fail_list):
                continue
            try:
                self._run_episode(episode_ndx)
            except Exception as e:
                log_exception(e)

        self._post_experiments()

    def _post_experiments(self):
        raise NotImplementedError

    def _run_episode(self, episode_ndx: int):
        """
        Runs a single episode.p

        Args:
            episode_ndx (int): The index of the episode to run.
        """
        self._initialize_episode(
            episode_ndx)  # color_sensor(1080, 1920, 4) depth_sensor(1080, 1920) agent_state[position rotation sensor_states]

        logging.info(f'\n===================STARTING RUN: {self.curr_run_name} ===================\n')

        # run steps
        episode_info_dict = dict(task_success=False, gpt_answer=None)

        for cnt_step in range(self.cfg.max_steps):
            self._run_step(cnt_step, episode_info_dict)
            self.step += 1
            self.wandb_log_data['task_success'] = episode_info_dict['task_success']
            if episode_info_dict['task_success']:
                break
        self._post_episode(episode_info_dict)

    def _initialize_episode(self, episode_ndx: int):
        """
        Initializes the episode. This method should be implemented in derived classes.

        Args:
            episode_ndx (int): The index of the episode to initialize.
        """
        self.step = 0
        self.wandb_log_data = dict()
        return

    def _run_step(self, *args, **kwargs):
        raise NotImplementedError

    def _post_episode(self, *args, **kwargs):
        pass


class PCMEQAEnv(Env):

    def _initialize_experiment(self):
        """
        Initializes the experiment by setting up the dataset split, scene configuration, and goals.
        """
        # for AEQA, hm3d_v0.2 is used, the dataset is fixed
        self.scene_data_path = os.path.join(os.environ.get("DATA_ROOT"), "hm3d_v0.2")
        self.scene_config_path = os.path.join(os.environ.get("DATA_ROOT"),
                                              "hm3d_annotated_basis.scene_dataset_config.json")
        questions_list_path = os.path.join(os.environ.get("DATA_ROOT"), self.cfg.questions_list_path)

        self.sim_cfg.scene_data_path = self.scene_data_path
        self.sim_cfg.scene_config_path = self.scene_config_path

        self.cam_intr = get_cam_intr(self.sim_cfg.hfov, self.sim_cfg.img_height, self.sim_cfg.img_width)

        # Load dataset
        questions_list = json.load(open(questions_list_path, "r"))
        total_questions = len(questions_list)
        # sort the data according to the question id
        # questions_list = sorted(questions_list, key=lambda x: x["question_id"])
        logging.info(f"Total number of questions: {total_questions}")

        self.all_questions = questions_list
        self.num_episodes = len(self.all_questions)

        # load detection and segmentation models
        self.detection_model = YOLOWorld(self.sim_cfg.yolo_model_name)
        logging.info(f"Load YOLO model {self.sim_cfg.yolo_model_name} successful!")
        self.sam_predictor = SAM(self.sim_cfg.sam_model_name)

        self.clip_model, _, self.clip_preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", "laion2b_s34b_b79k"  # "ViT-H-14", "laion2b_s32b_b79k"
        )
        self.clip_model = self.clip_model.to(self.device)
        self.clip_tokenizer = open_clip.get_tokenizer("ViT-B-32")
        logging.info(f"Load CLIP model successful!")

        # Initialize the logger, from 3D-Mem
        self.logger = PCMEQALogger(
            voxel_size=self.sim_cfg.tsdf_grid_size,
            log_freq=self.cfg.log_freq,
            output_dir=os.path.join(os.environ.get("LOG_DIR"), self.outer_run_name),
            inner_name=self.inner_run_name  # for creating info file for each trunk like 3_of_40_xxx.txt
        )

        self.enable_visual_frontier_memory = bool(self.cfg.get("enable_visual_frontier_memory", False))
        self.visual_frontier_memory_cfg = self.cfg.get("visual_frontier_memory", {})
        self.enable_active = bool(self.cfg.get("enable_active", True))
        self.enable_penalty = bool(self.cfg.get("enable_penalty", True))

    def _initialize_episode(self, episode_ndx: int):
        """
        Initializes the episode for the BASE task.

        Args:
            episode_ndx (int): The index of the episode to initialize.
        """
        super()._initialize_episode(episode_ndx)
        self.wandb_log_data = {
            'episode_ndx': episode_ndx,  # 0
            'instance': self.inner_run_name,  # 0_of_1
            'total_episodes': self.cfg.instances * self.cfg.num_episodes,  # 1
            'task': self.task,  # AEQA / GOAT
            'task_success': False
        }

        question_data = self.all_questions[episode_ndx]

        self.question_id = question_data["question_id"]
        self.scene_id = question_data["episode_history"]
        logging.info(f"\n========\nIndex: {episode_ndx} Question: {self.question_id} Scene: {self.scene_id}")
        self.question = question_data["question"]
        self.answer = question_data["answer"]
        self.extra_answers = question_data["extra_answers"] if "extra_answers" in question_data else None
        self.question_category = question_data["category"]

        self.pts, self.angle = get_pts_angle_aeqa(
            question_data["position"], question_data["rotation"]
        )

        # load scene
        try:
            if getattr(self, "scene", None) is not None:
                if getattr(self.scene, "simulator", None) is not None:
                    self.scene.simulator.close()
                    self.simulator = None
                self.scene = None
            if getattr(self, "tsdf_planner", None) is not None:
                self.tsdf_panner = None
        except:
            pass
        scene_cls = PCMEQAScene
        self.scene = scene_cls(
            self.scene_id,
            self.sim_cfg,
            self.cg_cfg,
            self.detection_model.to('cpu'),  # may be moved to gpu in the last episode
            self.sam_predictor,
            self.clip_model,
            self.clip_preprocess,
            self.clip_tokenizer,
        )

        # initialize the TSDF
        self.tsdf_planner = TSDFPlanner(
            vol_bnds=get_scene_bnds(self.scene.pathfinder, floor_height=self.pts[1])[0],
            voxel_size=self.sim_cfg.tsdf_grid_size,
            floor_height=self.pts[1],
            floor_height_offset=0,
            pts_init=self.pts,
            init_clearance=self.sim_cfg.init_clearance * 2,
            save_visualization=self.cfg.save_visualization,
        )

        logging.info(f"\n\nQuestion id {self.question_id} initialization successful!")

        self.curr_run_name = f"{episode_ndx}_{self.question_id}_{self.scene_id.split('-')[0][2:]}"

        self.episode_dir = os.path.join(os.environ.get("LOG_DIR"),
                                        f'{self.outer_run_name}/{self.inner_run_name}/{self.curr_run_name}')
        self.eps_chosen_snapshot_dir = os.path.join(self.episode_dir, 'chosen_snapshot')
        self.eps_frontier_dir = os.path.join(self.episode_dir, 'frontier')
        self.eps_ori_snapshot_dir = os.path.join(self.episode_dir, 'ori_snapshot')
        self.eps_snapshot_dir = os.path.join(self.episode_dir, 'snapshot')
        self.eps_frontier_video_dir = os.path.join(self.episode_dir, 'frontier_video')
        self.eps_visulization_dir = os.path.join(self.episode_dir, 'visualization')
        # self.eps_track_vis_dir = os.path.join(self.episode_dir, 'visualization_track')

        os.makedirs(self.eps_snapshot_dir, exist_ok=True)
        os.makedirs(self.eps_ori_snapshot_dir, exist_ok=True)
        os.makedirs(self.eps_chosen_snapshot_dir, exist_ok=True)
        os.makedirs(self.eps_frontier_dir, exist_ok=True)
        os.makedirs(self.eps_frontier_video_dir, exist_ok=True)
        os.makedirs(self.eps_visulization_dir, exist_ok=True)
        # os.makedirs(self.eps_track_vis_dir, exist_ok=True)

        self.logger.init_episode(
            self.episode_dir,
            self.eps_chosen_snapshot_dir,
            self.eps_frontier_dir,
            self.eps_snapshot_dir,
            self.eps_frontier_video_dir,
            self.eps_visulization_dir,
            init_pts_voxel=self.tsdf_planner.habitat2voxel(self.pts)[:2]
        )
        # record decision history
        self.decision_history = []  # KK history

        self.snapshot_evidence_cache = {}
        self.visual_seen_mask = None
        self.frontier_place_cache = {}
        self.pending_visual_frontier_action = None


    def _finish_with_answer_snapshot(
            self,
            cnt_step,
            episode_info_dict,
            snapshot,
            chosen_id,
            gpt_answer,
            history_start_pos,
            history_explored_now,
            evidence_region=None,
            crop_id=None,
            answer_evidence_strength=None,
            snapshot_decision_details=None,
    ):
        snapshot_filename = snapshot.image.split(".")[0]
        shutil.copy(
            os.path.join(self.eps_snapshot_dir, snapshot.image),
            os.path.join(self.eps_chosen_snapshot_dir, f"snapshot_{snapshot_filename}.png"),
        )
        self._save_answer_snapshot_region_overlay(
            snapshot=snapshot,
            snapshot_filename=snapshot_filename,
            evidence_region=evidence_region,
        )

        snapshot_decision_log = {
            "step": cnt_step,
            "snapshot_id": chosen_id,
            "snapshot_image": snapshot.image,
            "answer": gpt_answer,
            "crop_id": crop_id,
            "evidence_region": evidence_region,
            "answer_evidence_strength": answer_evidence_strength,
            "details": snapshot_decision_details,
        }
        logging.info(
            "Final answer snapshot decision details: "
            f"{json.dumps(snapshot_decision_log, ensure_ascii=False, default=str)}"
        )

        episode_info_dict["gpt_answer"] = gpt_answer
        episode_info_dict["task_success"] = True
        self.tsdf_planner.max_point = None
        self.tsdf_planner.target_point = None

        chosen_pos = None
        if getattr(snapshot, "position", None) is not None:
            chosen_pos = np.asarray(snapshot.position).astype(float).tolist()
        elif getattr(snapshot, "cluster", None):
            obj_centers = [
                self.tsdf_planner.habitat2voxel(self.scene.objects[obj_id]["bbox"].center)[:2]
                for obj_id in snapshot.cluster
                if obj_id in self.scene.objects
            ]
            if obj_centers:
                chosen_pos = np.mean(np.asarray(obj_centers), axis=0).astype(float).tolist()

        history_record = {
            "step": cnt_step,
            "decision_source": "vlm_answer_snapshot",
            "chosen_type": "snapshot",
            "chosen_id": chosen_id,
            "chosen_pos": chosen_pos,
            "start_pos": np.asarray(history_start_pos).astype(float).tolist(),
            "end_pos": np.asarray(history_start_pos).astype(float).tolist(),
            "target_arrived": True,
            "gpt_answer": gpt_answer,
            "reason": "answer directly from an already answerable snapshot",
            "explored_area_before_next_observation": int(history_explored_now),
            "observed_explored_area_gain": 0,
            "observed_new_object_instances": 0,
            "observed_new_object_semantics": 0,
            "observation_recorded": True,
            "move_dir": [0.0, 0.0],
            "chosen_frontier_dir": None,
        }
        self.decision_history.append(history_record)
        logging.info(f"Decision history updated: {history_record}")

        step_metadata = dict(
            location=self.pts,
            location_voxel=history_start_pos,
            angle=self.angle,
            target_arrived=True,
            choose_type=str(type(snapshot)),
        )
        logging_data = dict(
            choose_type=str(type(snapshot)),
            gpt_answer=gpt_answer,
            reason="answer directly from an already answerable snapshot",
        )
        self.logger.log_step(
            cnt_step=cnt_step,
            pts_voxel=np.asarray(history_start_pos),
            step_metadata=step_metadata,
            logging_data=logging_data,
            all_scores=None
        )
        logging.info(
            f"Question id {self.question_id} finished by selecting answerable snapshot {chosen_id}."
        )

    def _save_answer_snapshot_region_overlay(self, snapshot, snapshot_filename, evidence_region):
        try:
            region = int(evidence_region)
        except (TypeError, ValueError):
            logging.info(
                f"Skip answer snapshot region overlay for {snapshot.image}: invalid region {evidence_region}"
            )
            return
        if not 0 <= region <= 8:
            logging.info(
                f"Skip answer snapshot region overlay for {snapshot.image}: invalid region {evidence_region}"
            )
            return

        image_path = os.path.join(self.eps_snapshot_dir, snapshot.image)
        if not os.path.exists(image_path):
            logging.warning(f"Cannot save answer snapshot region overlay because image is missing: {image_path}")
            return

        try:
            image = Image.open(image_path).convert("RGB")
            draw = ImageDraw.Draw(image)
            row, col = divmod(region, 3)
            x0 = int(round(col * image.width / 3.0))
            y0 = int(round(row * image.height / 3.0))
            x1 = int(round((col + 1) * image.width / 3.0)) - 1
            y1 = int(round((row + 1) * image.height / 3.0)) - 1
            box_width = max(4, int(round(min(image.width, image.height) * 0.01)))
            color = (0, 96, 255)
            for offset in range(box_width):
                draw.rectangle((x0 + offset, y0 + offset, x1 - offset, y1 - offset), outline=color)
            output_path = os.path.join(
                self.eps_chosen_snapshot_dir,
                f"snapshot_{snapshot_filename}_evidence_region_R{region}.png",
            )
            image.save(output_path)
            logging.info(f"Saved answer snapshot evidence region overlay: {output_path}")
        except Exception as exc:
            logging.warning(f"Failed to save answer snapshot region overlay for {snapshot.image}: {exc}")

    def _run_step(self, cnt_step, episode_info_dict):
        logging.info(f"\n== step: {cnt_step}")
        history_start_pos = self.tsdf_planner.habitat2voxel(self.pts)[:2].copy()  # KK history

        # (1) Observe the surroundings, update the scene graph and occupancy map
        # Determine the viewing angles for the current step
        if cnt_step == 0:
            angle_increment = self.sim_cfg.extra_view_angle_deg_phase_2 * np.pi / 180
            total_views = 1 + self.sim_cfg.extra_view_phase_2
        else:
            angle_increment = self.sim_cfg.extra_view_angle_deg_phase_1 * np.pi / 180
            total_views = 1 + self.sim_cfg.extra_view_phase_1
        all_angles = [
            self.angle + angle_increment * (i - total_views // 2)
            for i in range(total_views)
        ]
        # Let the main viewing angle be the last one to avoid potential overwriting problems
        main_angle = all_angles.pop(total_views // 2)
        all_angles.append(main_angle)

        rgb_egocentric_views = []
        step_visual_views = []
        all_added_obj_ids = (
            []
        )  # Record all the objects that are newly added in this step

        pts_voxel_for_views = self.tsdf_planner.habitat2voxel(self.pts)[:2].copy()
        for view_idx, ang in enumerate(all_angles):
            # For each view
            obs, cam_pose = self.scene.get_observation(self.pts, ang)
            rgb = obs["color_sensor"]
            depth = obs["depth_sensor"]

            obs_file_name = f"{cnt_step}-view_{view_idx}.png"
            step_visual_views.append(
                {
                    "obs_file_name": obs_file_name,
                    "step": int(cnt_step),
                    "view_idx": int(view_idx),
                    "pts_voxel": pts_voxel_for_views.astype(int).tolist(),
                    "angle": float(ang),
                }
            )
            with torch.no_grad():
                # Concept graph pipeline update
                annotated_rgb, added_obj_ids, _ = self.scene.update_scene_graph(
                    image_rgb=rgb[..., :3],
                    depth=depth,
                    intrinsics=self.cam_intr,
                    cam_pos=cam_pose,
                    pts=self.pts,
                    pts_voxel=self.tsdf_planner.habitat2voxel(self.pts),
                    img_path=obs_file_name,
                    frame_idx=cnt_step * total_views + view_idx,
                    target_obj_mask=None,
                )
                resized_rgb = resize_image(rgb, self.sim_cfg.prompt_h, self.sim_cfg.prompt_w)
                self.scene.all_observations[obs_file_name] = resized_rgb
                rgb_egocentric_views.append(resized_rgb)

                if self.cfg.save_visualization:
                    plt.imsave(
                        os.path.join(self.eps_snapshot_dir, obs_file_name), annotated_rgb
                    )
                    plt.imsave(os.path.join(self.eps_ori_snapshot_dir, obs_file_name), rgb)
                else:
                    pass
                    plt.imsave(os.path.join(self.eps_snapshot_dir, obs_file_name), rgb)
                all_added_obj_ids += added_obj_ids

            # Clean up or merge redundant objects periodically
            self.scene.periodic_cleanup_objects(
                frame_idx=cnt_step * total_views + view_idx, pts=self.pts
            )

            # Update depth map, occupancy map
            self.tsdf_planner.integrate(
                color_im=rgb,
                depth_im=depth,
                cam_intr=self.cam_intr,
                cam_pose=pose_habitat_to_tsdf(cam_pose),
                obs_weight=1.0,
                margin_h=int(self.sim_cfg.margin_h_ratio * self.sim_cfg.img_height),
                margin_w=int(self.sim_cfg.margin_w_ratio * self.sim_cfg.img_width),
                explored_depth=self.sim_cfg.explored_depth,
            )

        # (2) Update Memory Snapshots with hierarchical clustering
        # Choose all the newly added objects as well as the objects nearby as the cluster targets
        all_added_obj_ids = [
            obj_id for obj_id in all_added_obj_ids if obj_id in self.scene.objects
        ]
        # KK history
        # object instance add
        if cnt_step > 0:
            previous_object_list = [obj_id for obj_id in self.scene.objects if obj_id not in all_added_obj_ids]
            previous_object_classes = [self.scene.objects[obj_id]["class_name"] for obj_id in previous_object_list]
            added_ins_num = len(all_added_obj_ids)
            added_object_classes = [self.scene.objects[obj_id]["class_name"] for obj_id in all_added_obj_ids]
            # semantic adds:
            added_sem_num = len(set(added_object_classes)) - len(
                set(added_object_classes).intersection(set(previous_object_classes)))

        for obj_id, obj in self.scene.objects.items():
            if (
                    np.linalg.norm(obj["bbox"].center[[0, 2]] - self.pts[[0, 2]])
                    < self.sim_cfg.scene_graph.obj_include_dist + 0.5
            ):
                all_added_obj_ids.append(obj_id)
        self.scene.update_snapshots(
            obj_ids=set(all_added_obj_ids), min_detection=self.sim_cfg.min_detection
        )
        logging.info(
            f"Step {cnt_step}, update snapshots, {len(self.scene.objects)} objects, {len(self.scene.snapshots)} snapshots"
        )

        # (3) Update the Frontier Snapshots
        update_success = self.tsdf_planner.update_frontier_map(
            pts=self.pts,
            cfg=self.sim_cfg.planner,
            scene=self.scene,
            cnt_step=cnt_step,
            save_frontier_image=self.cfg.save_visualization,
            eps_frontier_dir=self.eps_frontier_dir,
            prompt_img_size=(self.sim_cfg.prompt_h, self.sim_cfg.prompt_w),
        )
        if not update_success:
            logging.info("Warning! Update frontier map failed!")
            if cnt_step == 0:  # if the first step fails, we should stop
                logging.info(
                    f"Question id {self.question_id} invalid: update_frontier_map failed!"
                )
                return

        if self.enable_visual_frontier_memory:
            vf_cfg = self.visual_frontier_memory_cfg
            visual_range_m = float(
                vf_cfg.get(
                    "max_visible_range_m",
                    max(float(self.sim_cfg.explored_depth), float(self.sim_cfg.scene_graph.obj_include_dist)),
                )
            )
            self.visual_seen_mask = update_visual_seen_mask_from_views(
                visual_seen_mask=self.visual_seen_mask,
                tsdf_planner=self.tsdf_planner,
                view_metas=step_visual_views,
                hfov_deg=float(vf_cfg.get("hfov_deg", self.sim_cfg.hfov)),
                max_visible_range_m=visual_range_m,
                ray_step_vox=int(vf_cfg.get("ray_step_vox", 1)),
            )
            logging.info(
                f"Visual frontier memory: "
                f"seen_cells={int(np.sum(self.visual_seen_mask)) if self.visual_seen_mask is not None else 0}"
            )

        # 至此，前三步观察结束，一次完整的决策后果在此写入
        history_explored_now = int(np.sum(self.tsdf_planner._explore_vol_cpu > 0))  # KK history
        if cnt_step > 0:
            if self.decision_history and not self.decision_history[-1]["observation_recorded"]:
                last = self.decision_history[-1]
                last["observed_explored_area_gain"] = history_explored_now - last[
                    "explored_area_before_next_observation"]
                last["observed_new_object_instances"] = added_ins_num
                last["observed_new_object_semantics"] = added_sem_num
                last["observation_recorded"] = True

        # (u4) 调用vlm，确定当前的snapshot是否能够回答问题

        # 如果上一步选择的max_point不是None，是一个Frontier，证明上一步没有到达（arrived=False），因为到达会被清除掉
        # 一个没有到达的Frontier，如果又要求每一步都调用vlm，所以就把它废掉。重新选择。这里也有疑问，frontier能否继续走到
        if self.tsdf_planner.max_point is not None and type(self.tsdf_planner.max_point) == Frontier:
            # reset target point to allow the model to choose again
            self.tsdf_planner.max_point = None
            self.tsdf_planner.target_point = None
        # 如果选择的max_point是一个Snapshot，证明已经看到目标，但上一步没有到达，这里是否需要重新计算target_pont有待商榷；
        # 或者max_point是空。
        # 20260526备注：实际上不会走到这里，因为对于EQA问题，没有到达一说，只要vlm判断可以回答，下面立刻会终止跳出循环
        else:
            self.tsdf_planner.target_point = None

        # max_point和target_point都是空，证明是一开始，或者上一步选择的frontier已经被清除掉，此时需重新调用决策
        if self.tsdf_planner.max_point is None and self.tsdf_planner.target_point is None:
            # (1) 判断当前snapshot是否能够回答问题
            # agent_answer_region_found(self.question, self.question_category, self.scene, self.cfg, self.vlm_cfg)
            response_action = agent_snapshot_answer_or_approach(
                self.question,
                self.question_category,
                self.scene,
                self.cfg,
                self.vlm_cfg,
                evidence_cache=self.snapshot_evidence_cache,
                current_step=cnt_step,
                max_step=self.cfg.max_steps,
            )

            # 已经能够回答，结束
            if response_action["decision"] == "answer":
                self.tsdf_planner.max_point = response_action["snapshot"]
                self._finish_with_answer_snapshot(
                    cnt_step=cnt_step,
                    episode_info_dict=episode_info_dict,
                    snapshot=response_action["snapshot"],
                    chosen_id=response_action["snapshot_id"],
                    gpt_answer=response_action["answer"],
                    history_start_pos=history_start_pos,
                    history_explored_now=history_explored_now,
                    evidence_region=response_action.get("evidence_region"),
                    crop_id=response_action.get("crop_id"),
                    answer_evidence_strength=response_action.get("answer_evidence_strength"),
                    snapshot_decision_details=response_action.get("details"),
                )
                return

            # 选择frontier
            elif response_action["decision"] == "frontier" or response_action["decision"] == "approach":
                # 选择frontier
                # 从当前位置，预想计算走每个frontier要到达的位置，因为frontier.position本身并不是真实的下一时刻位置
                frontiers_next_pos = []
                for frontier in self.tsdf_planner.frontiers:
                    _target_point = self.tsdf_planner.pretend_set_next_navigation_point(frontier)
                    if _target_point is None:
                        return
                    _next_point = self.tsdf_planner.pretend_agent_step(
                        pts=self.pts,
                        target_point=_target_point,
                        pathfinder=self.scene.pathfinder,
                        cfg=self.sim_cfg.planner
                    )
                    frontiers_next_pos.append(_next_point)

                frontier_agent_task_cue_scores, task_cue_reasons = agent_reactive_task_cue(self.question,
                                                                                           self.tsdf_planner, self.cfg,
                                                                                           self.vlm_cfg)
                frontier_place_types = {}
                if self.enable_visual_frontier_memory:
                    frontier_place_types, self.frontier_place_cache = agent_classify_frontier_place_types(
                        self.tsdf_planner,
                        self.cfg,
                        self.vlm_cfg,
                        frontier_place_cache=self.frontier_place_cache,
                        current_step=cnt_step,
                    )
                    logging.info(
                        f"Visual frontier memory frontier place types: {frontier_place_types}"
                    )
                    pending = self.pending_visual_frontier_action
                    if (
                            pending is not None
                            and self.visual_seen_mask is not None
                            and pending.get("visual_seen_mask_before") is not None
                            and pending["visual_seen_mask_before"].shape == self.visual_seen_mask.shape
                    ):
                        visual_seen_delta = self.visual_seen_mask & np.logical_not(
                            pending["visual_seen_mask_before"]
                        )
                        self.frontier_place_cache, stale_feedback = update_frontier_stale_from_delta(
                            self.frontier_place_cache,
                            self.tsdf_planner.frontiers,
                            visual_seen_delta,
                            response_action,
                            pending_frontier_action=pending,
                            cfg=self.visual_frontier_memory_cfg,
                            current_step=cnt_step,
                            voxel_size=self.tsdf_planner._voxel_size,
                        )
                        for fid, feedback_item in stale_feedback.items():
                            if fid in frontier_place_types:
                                frontier_place_types[fid].update(feedback_item)
                        logging.info(
                            f"Visual frontier memory stale feedback from "
                            f"{pending.get('chosen_id')}: {stale_feedback}"
                        )
                        self.pending_visual_frontier_action = None

                if self.enable_active:
                    frontier_agent_hidden_space_scores, hidden_space_reasons = agent_active_hidden_space(self.tsdf_planner,
                                                                                                         self.cfg,
                                                                                                         self.vlm_cfg)


                    active_scores = [frontier_agent_hidden_space_scores]
                else:
                    active_scores = None
                    hidden_space_reasons = None
                max_point_choice, chosen_id, all_scores = select_frontiers(self.tsdf_planner,
                                                                           frontier_agent_task_cue_scores,
                                                                           frontiers_next_pos,
                                                                           active_scores,
                                                                           decision_history=self.decision_history,
                                                                           current_pos=history_start_pos,
                                                                           visual_seen_mask=self.visual_seen_mask if self.enable_visual_frontier_memory else None,
                                                                           frontier_place_types=frontier_place_types if self.enable_visual_frontier_memory else None,
                                                                           visual_frontier_memory_cfg=self.visual_frontier_memory_cfg,
                                                                           enable_penalty=self.enable_penalty,
                                                                           enable_visual_frontier_mask=self.enable_visual_frontier_memory,
                                                                           )
                if self.enable_visual_frontier_memory:
                    self.frontier_place_cache = update_frontier_place_cache_from_scores(
                        self.frontier_place_cache,
                        all_scores,
                        cnt_step,
                        chosen_id=chosen_id,
                    )
                reason = ""
                for fid, r in task_cue_reasons.items():
                    hidden_append_reason = hidden_space_reasons[fid] if hidden_space_reasons else " "
                    reason += f"{fid}: {r} // {hidden_append_reason} \n"
                episode_info_dict["gpt_answer"] = reason

                history_decision_source = "vlm_decision"  # KK history
                history_chosen_id = chosen_id  # KK history
                history_gpt_answer = None  # KK history
                history_reason = reason

                # 根据frontier 开始移动
                update_success = self.tsdf_planner.set_next_navigation_point(
                    choice=max_point_choice,
                    pts=self.pts,
                    objects=self.scene.objects,
                    cfg=self.sim_cfg.planner,
                    pathfinder=self.scene.pathfinder,
                    random_position=False,
                )
                if not update_success:
                    logging.info(
                        f"Question id {self.question_id} invalid: set_next_navigation_point failed!"
                    )
                    return

                history_chosen_pos = np.asarray(max_point_choice.position).astype(float).tolist()  # KK history
                if (
                        self.enable_visual_frontier_memory
                        and type(max_point_choice) == Frontier
                        and self.visual_seen_mask is not None
                ):
                    chosen_place_info = frontier_place_types.get(chosen_id, {})
                    self.pending_visual_frontier_action = {
                        "step": int(cnt_step),
                        "chosen_id": chosen_id,
                        "visual_seen_mask_before": self.visual_seen_mask.copy(),
                        "agent_position": np.asarray(history_start_pos[:2]).astype(float).tolist(),
                        "frontier_position": np.asarray(max_point_choice.position[:2]).astype(float).tolist(),
                        "frontier_orientation": np.asarray(max_point_choice.orientation[:2]).astype(float).tolist(),
                        "place_type": chosen_place_info.get("place_type", "unknown"),
                        "cache_key": chosen_place_info.get("cache_key"),
                        "stale_count": int(chosen_place_info.get("stale_count", 0)),
                        "productive_count": int(chosen_place_info.get("productive_count", 0)),
                    }

                # (5) Agent navigate to the target point for one step
                return_values = self.tsdf_planner.agent_step(
                    pts=self.pts,
                    angle=self.angle,
                    objects=self.scene.objects,
                    snapshots=self.scene.snapshots,
                    pathfinder=self.scene.pathfinder,
                    cfg=self.sim_cfg.planner,
                    path_points=None,
                    save_visualization=self.cfg.save_visualization,
                )
                if return_values[0] is None:
                    logging.info(f"Question id {self.question_id} invalid: agent_step failed!")
                    return

                # update agent's position and rotation, and log the step
                pts, angle, pts_voxel, fig, _, target_arrived = return_values
                self.pts, self.angle = pts, angle
                # KK history
                history_record = {
                    "step": cnt_step,
                    # 以下是当前决策立刻出结果
                    "decision_source": history_decision_source,
                    "chosen_type": "frontier" if type(max_point_choice) == Frontier else "snapshot",
                    "chosen_id": history_chosen_id,
                    "chosen_pos": history_chosen_pos,
                    "start_pos": np.asarray(history_start_pos).astype(float).tolist(),
                    "end_pos": np.asarray(pts_voxel).astype(float).tolist(),
                    "target_arrived": bool(target_arrived),
                    "gpt_answer": history_gpt_answer,
                    "reason": history_reason,
                    # 以下是下一时刻的前三步，即观察后才出结果，因为是过程量，此处先记录基础值，即决策之前的值
                    "explored_area_before_next_observation": int(history_explored_now),
                    "observed_explored_area_gain": None,
                    "observed_new_object_instances": None,
                    "observed_new_object_semantics": None,
                    "observation_recorded": False
                }
                move_dir = np.asarray(pts_voxel).astype(float) - np.asarray(history_start_pos).astype(float)
                move_dir = move_dir / (np.linalg.norm(move_dir) + 1e-7)
                history_record["move_dir"] = move_dir.tolist()
                history_record["chosen_frontier_dir"] = max_point_choice.orientation.tolist() if type(
                    max_point_choice) == Frontier else None
                self.decision_history.append(history_record)  # KK history
                logging.info(f"Decision history updated: {history_record}")  # KK history

                step_metadata = dict(
                    location=pts,
                    location_voxel=pts_voxel,
                    angle=angle,
                    target_arrived=target_arrived,
                    choose_type=str(type(max_point_choice))
                )
                logging_data = dict(
                    choose_type=str(type(max_point_choice)),
                    gpt_answer=None,
                    reason=reason)
                self.logger.log_step(cnt_step=cnt_step,
                                     pts_voxel=pts_voxel,
                                     step_metadata=step_metadata,
                                     logging_data=logging_data,
                                     all_scores=all_scores
                                     )

                logging.info(f"Current position: {pts}, {self.logger.explore_dist:.3f}")

                # sanity check about objects, scene graph, snapshots, ...
                self.scene.sanity_check(cfg=self.sim_cfg)

                if self.cfg.save_visualization:
                    # save the top-down visualization
                    self.logger.save_topdown_visualization(
                        cnt_step=cnt_step,
                        fig=fig,
                    )
                    # save the visualization of vlm's choice at each step
                    self.logger.save_frontier_visualization(
                        cnt_step=cnt_step,
                        tsdf_planner=self.tsdf_planner,
                        max_point_choice=max_point_choice,
                        global_caption=f"{self.question}\n{self.answer}",
                    )

            # target_found_response = agent_target_found(self.question, self.scene, self.cfg, self.vlm_cfg)
            # if target_found_response is None:
            #    logging.info(f"Question id {self.question_id}, step {cnt_step} is not valid.")
            #    return
            # target_found, max_point_choice, chosen_id, gpt_answer, evid_region = target_found_response
            # 如果找到target，选择的应该是snapshot，gpt_answer就是答案

            # episode_info_dict["gpt_answer"] = gpt_answer if target_found else None
            # if target_found:
            #     self._finish_with_answer_snapshot(
            #         cnt_step=cnt_step,
            #         episode_info_dict=episode_info_dict,
            #         snapshot=max_point_choice,
            #         chosen_id=chosen_id,
            #         gpt_answer=gpt_answer,
            #         history_start_pos=history_start_pos,
            #         history_explored_now=history_explored_now,
            #     )
            #     return

            # 如果不能回答问题，那么继续从frontiers中选择
            # reason = None
            # if not target_found:
            #     # 从当前位置，预想计算走每个frontier要到达的位置，因为frontier.position本身并不是真实的下一时刻位置
            #     frontiers_next_pos = []
            #     for frontier in self.tsdf_planner.frontiers:
            #         _target_point = self.tsdf_planner.pretend_set_next_navigation_point(frontier)
            #         if _target_point is None:
            #             return
            #         _next_point = self.tsdf_planner.pretend_agent_step(
            #             pts=self.pts,
            #             target_point=_target_point,
            #             pathfinder=self.scene.pathfinder,
            #             cfg=self.sim_cfg.planner
            #         )
            #         frontiers_next_pos.append(_next_point)
            #
            #     frontier_agent_task_cue_scores, task_cue_reasons = agent_reactive_task_cue(self.question,
            #                                                                                self.tsdf_planner, self.cfg,
            #                                                                                self.vlm_cfg)
            #     frontier_agent_hidden_space_scores, hidden_space_reasons = agent_active_hidden_space(self.tsdf_planner,
            #                                                                                          self.cfg,
            #                                                                                          self.vlm_cfg)
            #
            #     active_scores = [frontier_agent_hidden_space_scores]
            #     max_point_choice, chosen_id = select_frontiers(self.tsdf_planner,
            #                                                    frontier_agent_task_cue_scores,
            #                                                    active_scores,
            #                                                    frontiers_next_pos,
            #                                                    decision_history=self.decision_history,
            #                                                    current_pos=history_start_pos,
            #                                                    )
            #     reason = ""
            #     for fid, r in task_cue_reasons.items():
            #         reason += f"{fid}: {r} // {hidden_space_reasons[fid]} \n"
            #     episode_info_dict["gpt_answer"] = reason

            # history_decision_source = "vlm_decision"  # KK history
            # history_chosen_id = chosen_id  # KK history
            # history_gpt_answer = gpt_answer  # KK history
            # history_reason = reason

        # max_point非空，target_point空，此时max_point就是snapshot，也就是没有到达，可以不用调用
        # else:
        #     max_point_choice = self.tsdf_planner.max_point
        #     self.tsdf_planner.max_point = None
        #     assert max_point_choice is not None
        #     gpt_answer = episode_info_dict['gpt_answer']  # from the last run
        #
        #     history_decision_source = "previous_snapshot_target"  # KK history
        #     history_chosen_id = getattr(max_point_choice, "image")  # KK history
        #     history_chosen_id = "S-{}-{}".format(history_chosen_id.split('-')[0], history_chosen_id.split('_')[1][:-4])
        #     history_gpt_answer = gpt_answer
        #     reason = None
        #     history_reason = None  # KK history

        # 根据选择的max_point
        # update_success = self.tsdf_planner.set_next_navigation_point(
        #     choice=max_point_choice,
        #     pts=self.pts,
        #     objects=self.scene.objects,
        #     cfg=self.sim_cfg.planner,
        #     pathfinder=self.scene.pathfinder,
        #     random_position=False,
        # )
        # if not update_success:
        #     logging.info(
        #         f"Question id {self.question_id} invalid: set_next_navigation_point failed!"
        #     )
        #     return
        #
        # history_chosen_pos = None  # KK history
        # if type(max_point_choice) == Frontier:  # KK history
        #     history_chosen_pos = np.asarray(max_point_choice.position).astype(float).tolist()  # KK history
        # elif type(max_point_choice) == SnapShot and getattr(max_point_choice, "position",
        #                                                     None) is not None:  # KK history
        #     history_chosen_pos = np.asarray(max_point_choice.position).astype(float).tolist()  # KK history
        #
        # # (5) Agent navigate to the target point for one step
        # return_values = self.tsdf_planner.agent_step(
        #     pts=self.pts,
        #     angle=self.angle,
        #     objects=self.scene.objects,
        #     snapshots=self.scene.snapshots,
        #     pathfinder=self.scene.pathfinder,
        #     cfg=self.sim_cfg.planner,
        #     path_points=None,
        #     save_visualization=self.cfg.save_visualization,
        # )
        # if return_values[0] is None:
        #     logging.info(f"Question id {self.question_id} invalid: agent_step failed!")
        #     return
        #
        # # update agent's position and rotation, and log the step
        # pts, angle, pts_voxel, fig, _, target_arrived = return_values
        # self.pts, self.angle = pts, angle
        # # KK history
        # history_record = {
        #     "step": cnt_step,
        #     # 以下是当前决策立刻出结果
        #     "decision_source": history_decision_source,
        #     "chosen_type": "frontier" if type(max_point_choice) == Frontier else "snapshot",
        #     "chosen_id": history_chosen_id,
        #     "chosen_pos": history_chosen_pos,
        #     "start_pos": np.asarray(history_start_pos).astype(float).tolist(),
        #     "end_pos": np.asarray(pts_voxel).astype(float).tolist(),
        #     "target_arrived": bool(target_arrived),
        #     "gpt_answer": history_gpt_answer,
        #     "reason": history_reason,
        #     # 以下是下一时刻的前三步，即观察后才出结果，因为是过程量，此处先记录基础值，即决策之前的值
        #     "explored_area_before_next_observation": int(history_explored_now),
        #     "observed_explored_area_gain": None,
        #     "observed_new_object_instances": None,
        #     "observed_new_object_semantics": None,
        #     "observation_recorded": False
        # }
        # move_dir = np.asarray(pts_voxel).astype(float) - np.asarray(history_start_pos).astype(float)
        # move_dir = move_dir / (np.linalg.norm(move_dir) + 1e-7)
        # history_record["move_dir"] = move_dir.tolist()
        # history_record["chosen_frontier_dir"] = max_point_choice.orientation.tolist() if type(
        #     max_point_choice) == Frontier else None
        # self.decision_history.append(history_record)  # KK history
        # logging.info(f"Decision history updated: {history_record}")  # KK history
        #
        # step_metadata = dict(
        #     location=pts,
        #     location_voxel=pts_voxel,
        #     angle=angle,
        #     target_arrived=target_arrived,
        #     choose_type=str(type(max_point_choice))
        # )
        # logging_data = dict(
        #     choose_type=str(type(max_point_choice)),
        #     gpt_answer=gpt_answer,
        #     reason=reason)
        # self.logger.log_step(cnt_step=cnt_step,
        #                      pts_voxel=pts_voxel,
        #                      step_metadata=step_metadata,
        #                      logging_data=logging_data
        #                      )
        #
        # logging.info(f"Current position: {pts}, {self.logger.explore_dist:.3f}")
        #
        # # sanity check about objects, scene graph, snapshots, ...
        # self.scene.sanity_check(cfg=self.sim_cfg)
        #
        # if self.cfg.save_visualization:
        #     # save the top-down visualization
        #     self.logger.save_topdown_visualization(
        #         cnt_step=cnt_step,
        #         fig=fig,
        #     )
        #     # save the visualization of vlm's choice at each step
        #     self.logger.save_frontier_visualization(
        #         cnt_step=cnt_step,
        #         tsdf_planner=self.tsdf_planner,
        #         max_point_choice=max_point_choice,
        #         global_caption=f"{self.question}\n{self.answer}",
        #     )
        # # (6) Check if the agent has arrived at the target to finish the question
        # if type(max_point_choice) == SnapShot and target_arrived:
        #     # when the target is a snapshot, and the agent arrives at the target
        #     # we consider the question is finished and save the chosen target snapshot
        #     snapshot_filename = max_point_choice.image.split(".")[0]
        #     os.system(
        #         f"cp {os.path.join(self.eps_snapshot_dir, max_point_choice.image)} {os.path.join(self.eps_chosen_snapshot_dir, f'snapshot_{snapshot_filename}.png')}"
        #     )
        #
        #     episode_info_dict["task_success"] = True
        #     logging.info(
        #         f"Question id {self.question_id} finished after arriving at target!"
        #     )
        # else:
        #     if cnt_step == self.cfg.max_steps - 1 and type(max_point_choice) == SnapShot:
        #         # when the target is a snapshot, but finally do not arrives at the target, it can be finished
        #         snapshot_filename = max_point_choice.image.split(".")[0]
        #         os.system(
        #             f"cp {os.path.join(self.eps_snapshot_dir, max_point_choice.image)} {os.path.join(self.eps_chosen_snapshot_dir, f'snapshot_{snapshot_filename}.png')}"
        #         )
        #
        #         episode_info_dict["task_success"] = True
        #
        #         # find the earliest step that choose the snapshot, and roll back to that point
        #         earliest_step = min(self.logger.step_meta_df.index[
        #                                 self.logger.step_meta_df['choose_type'].str.contains("SnapShot",
        #                                                                                      na=False)].tolist())
        #         self.logger.explore_dist = self.logger.step_meta_df["acc_explore_dist"][earliest_step]
        #         logging.info(
        #             f"Question id {self.question_id} finished, but not arrive at target!"
        #         )

    def _post_episode(self, episode_info_dict):
        """
        Called after the episode is complete, saves the dataframe log, and resets the environment.
        Sends a request to the aggregator server if parallel is set to True.
        """
        self.logger.log_episode_result(
            success=episode_info_dict["task_success"],
            question=self.question,
            answer=self.answer,
            question_id=self.question_id,
            extra_answers=self.extra_answers,
            question_category=self.question_category,
            explore_dist=self.logger.explore_dist,
            gpt_answer=episode_info_dict["gpt_answer"],
            n_total_snapshots=len(self.scene.snapshots),
            n_total_frames=len(self.scene.frames),
        )

        logging.info(f"Scene graph of question {self.question_id}:")
        logging.info(f"Question: {self.question}")
        logging.info(f"Answer: {self.answer}")
        logging.info(f"Prediction: {episode_info_dict['gpt_answer']}")
        self.scene.print_scene_graph()

        # update the saved results after each episode
        self.logger.save_results()

        ######################

        if self.cfg.parallel:
            try:
                response = requests.post(f'http://localhost:{self.cfg.port}/log', json=self.wandb_log_data)
                if response.status_code != 200:
                    logging.error(f"Failed to send metrics: {response.text}")
            except Exception as e:
                log_exception(e)

        logging.info(f"Success: {self.wandb_log_data['task_success']}")
        logging.info('\n===================RUN COMPLETE===================\n')
        # if self.cfg.log_freq == 1:
        #     create_gif(
        #         os.path.join(os.environ.get("LOG_DIR"), f'{self.outer_run_name}/{self.inner_run_name}/{self.curr_run_name}'), self.agent.cfg['sensor_cfg']['img_height'], self.agent.cfg['sensor_cfg']['img_width'], agent_cls=self.agent_cls
        #     )
        #     create_gif_nav(
        #             os.path.join(os.environ.get("LOG_DIR"), f'{self.outer_run_name}/{self.inner_run_name}/{self.curr_run_name}'),
        #             1800, 1800
        #     )
        #     create_gif_cvalue(
        #         os.path.join(os.environ.get("LOG_DIR"), f'{self.outer_run_name}/{self.inner_run_name}/{self.curr_run_name}'),
        #         1800, 1800
        #     )

    def _post_experiments(self):
        self.logger.save_results()
        if self.cfg.instances == 1:
            self.logger.aggregate_results()
