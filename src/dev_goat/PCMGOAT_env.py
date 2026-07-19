import requests
import shutil

import habitat_sim
import open_clip
from PIL import Image, ImageDraw
from ultralytics import YOLOWorld, SAM

from src.dev_goat.PCMGOAT_agent import *
from src.PCM_tsdf import *
from src.utils.geom import get_scene_bnds, correct_target_to_visible_surface
from src.PCMGOAT_logger import *
from src.utils.utils import *
from src.utils.stitch import *
from src.utils.habitat import *
from src.dev_goat.agent_core_goat import agent_object_candidate_select, agent_reactive_task_cue, \
    agent_active_hidden_space, agent_classify_frontier_place_types, select_frontiers, \
    agent_local_object_verify, make_object_snapshot, object_distance_to_agent, \
    agent_visual_point_recall, agent_visual_point_local_verify, agent_visual_point_arbitrate
from src.dev_goat.historical_visual_memory import HistoricalVisualMemory

from src.dev.PCMEQA_env import Env
from .visual_frontier_memory import update_frontier_place_cache_from_scores, \
    update_frontier_stale_from_delta, update_visual_seen_mask_from_views, \
    agent_frontier_evidence_feedback, reset_frontier_place_cache_feedback


class PCMGOATEnv(Env):

    def _initialize_experiment(self):
        """
        Initializes the experiment by setting up the dataset split, scene configuration, and goals.
        """
        # for goatbench, hm3d_v0.2 is used, the dataset is fixed
        self.scene_data_path = os.path.join(os.environ.get("DATA_ROOT"), "hm3d_v0.2")
        self.scene_config_path = os.path.join(os.environ.get("DATA_ROOT"), "hm3d_annotated_basis.scene_dataset_config.json")
        self.goat_test_dir = os.path.join(os.environ.get("DATA_ROOT"), self.cfg.goat_test_dir)

        self.sim_cfg.scene_data_path = self.scene_data_path
        self.sim_cfg.scene_config_path = self.scene_config_path

        self.cam_intr = get_cam_intr(self.sim_cfg.hfov, self.sim_cfg.img_height, self.sim_cfg.img_width)

        # Load dataset
        if self.cfg.get("scene_data_list", None) is not None:
            scene_data_list = self.cfg.scene_data_list
            logging.info(f"Use configured GOAT scene_data_list: {scene_data_list}")
        else:
            scene_data_list = os.listdir(self.goat_test_dir)
            scene_data_list = sorted(scene_data_list)
        num_scene = len(scene_data_list)  # 36 scenes
        #random.shuffle(scene_data_list)

        num_episode = 0
        for scene_data_file in scene_data_list:
            with open(os.path.join(self.goat_test_dir, scene_data_file), "r") as f:
                num_episode += len(json.load(f)["episodes"])
        logging.info(f"Total number of scenes: {num_scene};")  # 36 scenes,
        logging.info(f"Total number of episodes: {num_episode};")  # 10 eps for each, 360 total

        self.scene_data_list = scene_data_list
        self.num_scene = num_scene  # 36
        self.num_episodes = num_episode
        self.num_running_episodes = num_scene * self.sim_cfg.num_episode_per_scene  # actual: 36 eps

        self.all_scene_ids = os.listdir(self.scene_data_path + "/train") + os.listdir(
            self.scene_data_path + "/val")  # 800 train + 100 val = 900 ids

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

        # load vlm models
        # self.vlm = VLM(self.vlm_cfg)

        # Initialize the logger, from 3D-Mem
        self.logger = PCMGOATLogger(
            voxel_size=self.sim_cfg.tsdf_grid_size,
            log_freq=self.cfg.log_freq,
            output_dir=os.path.join(os.environ.get("LOG_DIR"), self.outer_run_name),
            inner_name=self.inner_run_name,  # for creating info file for each trunk like 3_of_40_xxx.txt
            num_episode_per_scene=self.sim_cfg.num_episode_per_scene,  # default is 1
        )

        self.enable_visual_frontier_memory = bool(self.cfg.get("enable_visual_frontier_memory", False))
        self.visual_frontier_memory_cfg = self.cfg.get("visual_frontier_memory", {})
        self.enable_active = bool(self.cfg.get("enable_active", True))
        self.enable_penalty = bool(self.cfg.get("enable_penalty", True))
        self.enable_success_pose_cache = bool(self.cfg.get("enable_success_pose_cache", False))
        self.enable_historical_vp = bool(self.cfg.get("goat_enable_historical_vp", False))
        self.historical_visual_memory = None

    def _build_visual_point_image_items(self, step_visual_views):
        image_items = []
        for meta in step_visual_views:
            image_id = meta["obs_file_name"]
            if image_id not in self.scene.all_observations:
                continue
            image_items.append(
                {
                    "image_id": image_id,
                    "image": resize_image(
                        self.scene.all_observations[image_id],
                        self.sim_cfg.prompt_h,
                        self.sim_cfg.prompt_w,
                    ),
                }
            )
        return image_items

    def _snapshot_navigation_object_id(self, snapshot):
        if type(snapshot) != SnapShot:
            return None
        cluster = getattr(snapshot, "cluster", None)
        if not cluster:
            return None
        try:
            return int(cluster[0])
        except Exception:
            return None

    def _record_failed_snapshot_navigation(self, subtask_info_dict, snapshot):
        obj_id = self._snapshot_navigation_object_id(snapshot)
        if obj_id is None:
            return None, 0, False

        counts = subtask_info_dict.setdefault("failed_navigation_object_counts", {})
        key = str(obj_id)
        count = int(counts.get(key, 0)) + 1
        counts[key] = count

        failed_ids = subtask_info_dict.setdefault("failed_navigation_object_ids", [])
        blacklisted = count >= 2
        if blacklisted and obj_id not in failed_ids:
            failed_ids.append(obj_id)
            logging.info(
                f"Blacklist GOAT object {obj_id} for this subtask after "
                f"{count} navigation target setup failures."
            )
        else:
            logging.info(
                f"Record GOAT object {obj_id} navigation target setup failure: "
                f"count={count}."
            )

        return obj_id, count, blacklisted

    def _is_failed_navigation_object(self, subtask_info_dict, obj_id):
        try:
            obj_id = int(obj_id)
        except Exception:
            return False
        return obj_id in set(subtask_info_dict.get("failed_navigation_object_ids", []))

    def _update_historical_vp_progress(self, subtask_info_dict, has_current_evidence):
        if not self.enable_historical_vp:
            return

        cooldown = int(subtask_info_dict.get("historical_vp_cooldown", 0))
        if cooldown > 0:
            subtask_info_dict["historical_vp_cooldown"] = cooldown - 1

        if has_current_evidence:
            subtask_info_dict["historical_vp_frontier_no_progress_count"] = 0
            return

        if not self.decision_history:
            return
        last_record = self.decision_history[-1]
        if last_record.get("chosen_type") != "frontier":
            return

        subtask_info_dict["historical_vp_frontier_no_progress_count"] = int(
            subtask_info_dict.get("historical_vp_frontier_no_progress_count", 0)
        ) + 1
        logging.info(
            "Historical VP frontier no-progress count: "
            f"{subtask_info_dict['historical_vp_frontier_no_progress_count']}"
        )

    def _maybe_recall_historical_visual_point(
            self,
            subtask_metadata,
            subtask_info_dict,
            current_visual_image_items,
            global_step,
            cnt_step,
    ):
        if not self.enable_historical_vp or self.historical_visual_memory is None:
            return None
        patience = int(self.cfg.get("goat_history_vp_frontier_patience", 3))
        if int(subtask_info_dict.get("historical_vp_frontier_no_progress_count", 0)) < patience:
            return None
        if int(subtask_info_dict.get("historical_vp_cooldown", 0)) > 0:
            return None

        current_image_ids = {item["image_id"] for item in current_visual_image_items}
        history_items = self.historical_visual_memory.build_recall_image_items(
            self.scene,
            self.sim_cfg,
            current_image_ids=current_image_ids,
        )
        subtask_info_dict["historical_vp_frontier_no_progress_count"] = 0
        subtask_info_dict["historical_vp_cooldown"] = int(
            self.cfg.get("goat_history_vp_cooldown_steps", 3)
        )
        if not history_items:
            logging.info("Skip historical VP recall because no historical image is available.")
            return None

        recall_result = agent_visual_point_recall(
            subtask_metadata=subtask_metadata,
            image_items=history_items,
            cfg=self.sim_cfg,
            vlm_cfg=self.vlm_cfg,
            image_context_label=(
                "Historical ordinary observations from earlier in this episode/subtask, "
                "plus a few recent views, without relying on detector boxes"
            ),
        )
        subtask_info_dict["historical_vp_last_result"] = recall_result
        logging.info(f"GOAT historical visual point recall: {recall_result}")

        if recall_result.get("decision") == "visual_point" and recall_result.get("point") is not None:
            self._save_visual_point_overlay(
                image_id=recall_result.get("image_id"),
                point=recall_result.get("point"),
                global_step=global_step,
                cnt_step=cnt_step,
                subtask_id=getattr(
                    self,
                    "subtask_id",
                    subtask_metadata.get("question_id", "unknown_subtask"),
                ),
                stage="history_recall",
                confidence=recall_result.get("confidence"),
                verified=None,
                evidence_region=recall_result.get("evidence_region"),
            )

        recall_threshold = float(self.cfg.get("visual_point_recall_conf_threshold", 0.70))
        if (
                recall_result.get("decision") != "visual_point"
                or float(recall_result.get("confidence", 0.0)) < recall_threshold
        ):
            return None
        if self._is_failed_visual_point(
                subtask_info_dict,
                recall_result["image_id"],
                recall_result["point"],
        ):
            logging.info(
                "Skip historical VP recall because it matches a failed point cache: "
                f"image={recall_result['image_id']}, point={recall_result['point']}"
            )
            return None

        visual_target = self._project_visual_point_to_target(
            image_id=recall_result["image_id"],
            point=recall_result["point"],
            confidence=recall_result.get("confidence", 0.0),
            reason=f"Historical visual point recall: {recall_result.get('reason', '')}",
        )
        if visual_target is None:
            self._remember_failed_visual_point(
                subtask_info_dict,
                recall_result["image_id"],
                recall_result["point"],
                reason="historical visual point projection failed",
                step=global_step,
            )
            return None

        subtask_info_dict["visual_point_close_retry_count"] = 0
        subtask_info_dict["locked_visual_point_last_dist"] = None
        subtask_info_dict["visual_point_refine_count"] = 0
        return {
            "decision": "visual_point",
            "max_point_choice": visual_target,
            "image_id": recall_result["image_id"],
            "reason": f"Historical visual point recall: {recall_result.get('reason', '')}",
        }

    def _build_visual_point_arbitration_candidates(self, visual_target, refined_target, verify_result):
        candidates = []

        def add_candidate(candidate_id, source, image_id, point, target, confidence, reason):
            if image_id is None or point is None or image_id not in self.scene.all_observations:
                return
            candidates.append(
                {
                    "candidate_id": candidate_id,
                    "source": source,
                    "image_id": image_id,
                    "point": [
                        float(np.clip(point[0], 0.0, 1.0)),
                        float(np.clip(point[1], 0.0, 1.0)),
                    ],
                    "image": self.scene.all_observations[image_id],
                    "target": target,
                    "confidence": float(confidence or 0.0),
                    "reason": reason or "",
                }
            )

        add_candidate(
            "VP1",
            "initial",
            getattr(visual_target, "projection_source_image", getattr(visual_target, "image", None)),
            getattr(visual_target, "projection_source_point", None),
            visual_target,
            getattr(visual_target, "confidence", 0.0),
            getattr(visual_target, "reason", ""),
        )
        add_candidate(
            "VP2",
            "verify",
            verify_result.get("image_id"),
            verify_result.get("point"),
            refined_target,
            max(
                float(verify_result.get("point_confidence", 0.0) or 0.0),
                float(verify_result.get("confidence", 0.0) or 0.0),
            ),
            verify_result.get("reason", ""),
        )
        return candidates

    def _save_visual_point_overlay(
            self,
            image_id,
            point,
            global_step,
            cnt_step,
            subtask_id,
            stage,
            confidence=None,
            verified=None,
            evidence_region=None,
    ):
        if not getattr(self.cfg, "save_visualization", False):
            return
        if image_id is None or point is None:
            return
        if not hasattr(self, "eps_visual_point_dir"):
            return
        if image_id not in self.scene.all_observations:
            logging.warning(f"Cannot save visual point overlay because image is missing: {image_id}")
            return

        try:
            rgb = np.asarray(self.scene.all_observations[image_id])
            if rgb.dtype != np.uint8:
                if np.nanmax(rgb) <= 1.0:
                    rgb = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
                else:
                    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
            if rgb.ndim == 2:
                image = Image.fromarray(rgb).convert("RGB")
            else:
                image = Image.fromarray(rgb[:, :, :3]).convert("RGB")

            x_norm = float(np.clip(point[0], 0.0, 1.0))
            y_norm = float(np.clip(point[1], 0.0, 1.0))
            x = int(round(x_norm * (image.width - 1)))
            y = int(round(y_norm * (image.height - 1)))

            draw = ImageDraw.Draw(image)
            radius = max(8, int(round(min(image.width, image.height) * 0.018)))
            color = (255, 128, 0) if stage == "recall" else (0, 160, 255)
            if verified is False:
                color = (255, 64, 64)
            try:
                region = int(evidence_region) if evidence_region is not None else None
            except (TypeError, ValueError):
                region = None
            if region is not None and 0 <= region <= 8:
                row, col = divmod(region, 3)
                x0 = int(round(col * image.width / 3.0))
                y0 = int(round(row * image.height / 3.0))
                x1 = int(round((col + 1) * image.width / 3.0)) - 1
                y1 = int(round((row + 1) * image.height / 3.0)) - 1
                box_width = max(4, radius // 3)
                for offset in range(box_width):
                    draw.rectangle((x0 + offset, y0 + offset, x1 - offset, y1 - offset), outline=color)
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline=color, width=max(3, radius // 3))
            draw.line((x - radius * 2, y, x + radius * 2, y), fill=color, width=max(2, radius // 4))
            draw.line((x, y - radius * 2, x, y + radius * 2), fill=color, width=max(2, radius // 4))

            label_parts = [stage, f"({x_norm:.3f},{y_norm:.3f})"]
            if region is not None and 0 <= region <= 8:
                label_parts.append(f"region={region}")
            if confidence is not None:
                label_parts.append(f"conf={float(confidence):.2f}")
            if verified is not None:
                label_parts.append(f"verified={bool(verified)}")
            label = " ".join(label_parts)
            text_box = draw.textbbox((0, 0), label)
            text_w = text_box[2] - text_box[0]
            text_h = text_box[3] - text_box[1]
            text_x = min(max(4, x + radius + 4), max(4, image.width - text_w - 8))
            text_y = min(max(4, y - radius - text_h - 6), max(4, image.height - text_h - 8))
            draw.rectangle((text_x - 3, text_y - 3, text_x + text_w + 3, text_y + text_h + 3), fill=(0, 0, 0))
            draw.text((text_x, text_y), label, fill=(255, 255, 255))

            image_stem = os.path.splitext(os.path.basename(image_id))[0]
            file_name = f"{global_step}_{cnt_step}_{subtask_id}_{stage}_{image_stem}.png"
            image.save(os.path.join(self.eps_visual_point_dir, file_name))
        except Exception as exc:
            logging.warning(f"Failed to save visual point overlay for {image_id}: {exc}")

    def _project_visual_point_to_target(self, image_id, point, confidence=0.0, reason=""):
        if (
                image_id not in self.scene.all_depths
                or image_id not in self.scene.all_cam_poses
        ):
            logging.info(f"Cannot project visual point because depth/pose is missing for {image_id}.")
            return None

        depth = self.scene.all_depths[image_id]
        cam_pose = self.scene.all_cam_poses[image_id]
        h, w = depth.shape[:2]
        px = int(np.clip(float(point[0]), 0.0, 1.0) * (w - 1))
        py = int(np.clip(float(point[1]), 0.0, 1.0) * (h - 1))

        patch_radius = int(self.cfg.get("visual_point_depth_patch_radius", 5))
        x1, x2 = max(0, px - patch_radius), min(w, px + patch_radius + 1)
        y1, y2 = max(0, py - patch_radius), min(h, py + patch_radius + 1)
        depth_patch = np.asarray(depth[y1:y2, x1:x2], dtype=float)
        valid_depth = depth_patch[np.isfinite(depth_patch) & (depth_patch > 0.05)]
        if valid_depth.size == 0:
            logging.info(f"Cannot project visual point because no valid depth is near {image_id}:{point}.")
            return None

        center_depth = float(depth[py, px]) if np.isfinite(depth[py, px]) else 0.0
        if center_depth > 0.05:
            z = center_depth
            depth_source = "center"
        else:
            z = float(np.quantile(valid_depth, 0.20))
            depth_source = "near_quantile"
        cam_ray = self.tsdf_planner.pix2cam(np.asarray([[px, py]], dtype=float), self.cam_intr)[0]
        cam_point = cam_ray * z
        target_tsdf = rigid_transform(cam_point[None, :], pose_habitat_to_tsdf(cam_pose))[0]
        if np.any(target_tsdf < self.tsdf_planner._vol_bnds[:, 0]) or np.any(
                target_tsdf >= self.tsdf_planner._vol_bnds[:, 1]
        ):
            logging.info(
                f"Cannot project visual point because target is outside TSDF bounds: "
                f"image={image_id}, point={point}, target_tsdf={target_tsdf.tolist()}"
            )
            return None

        target_voxel = self.tsdf_planner.normal2voxel(target_tsdf)[:2].astype(float)
        camera_habitat = np.asarray(cam_pose[:3, 3], dtype=float)
        camera_voxel = self.tsdf_planner.habitat2voxel(camera_habitat)[:2].astype(float)
        raw_target_voxel = target_voxel.copy()
        # Temporarily keep the raw projected visual point. Navigation still uses
        # a same-side observation point for VisualPointTarget in PCM_tsdf.py.
        # if getattr(self.tsdf_planner, "occupied", None) is not None:
        #     target_voxel = correct_target_to_visible_surface(
        #         camera_voxel=camera_voxel,
        #         target_voxel=target_voxel,
        #         occupied_map=self.tsdf_planner.occupied,
        #         step=float(self.cfg.get("visual_point_visibility_ray_step", 0.5)),
        #         surface_backoff=float(self.cfg.get("visual_point_surface_backoff", 1.0)),
        #     )

        target_tsdf_corrected = np.array(
            [
                target_voxel[0] * self.tsdf_planner._voxel_size + self.tsdf_planner._vol_origin[0],
                target_voxel[1] * self.tsdf_planner._voxel_size + self.tsdf_planner._vol_origin[1],
                target_tsdf[2],
            ],
            dtype=float,
        )
        target_habitat = pos_normal_to_habitat(target_tsdf_corrected)
        if np.linalg.norm(raw_target_voxel - target_voxel) > 1e-3:
            logging.info(
                f"Visual point target corrected to visible side: image={image_id}, "
                f"point={point}, pixel={[px, py]}, depth={z:.3f} ({depth_source}), "
                f"camera={camera_voxel.tolist()}, raw_target={raw_target_voxel.tolist()}, "
                f"corrected_target={target_voxel.tolist()}"
            )
        else:
            logging.info(
                f"Visual point projected: image={image_id}, point={point}, pixel={[px, py]}, "
                f"depth={z:.3f} ({depth_source}), camera={camera_voxel.tolist()}, "
                f"target={target_voxel.tolist()}"
            )
        visual_target = VisualPointTarget(
            image=image_id,
            color=(1.0, 0.0, 0.0),
            obs_point=camera_voxel,
            position=target_voxel,
            habitat_position=target_habitat,
            confidence=float(confidence),
            reason=reason,
        )
        visual_target.projection_raw_position = raw_target_voxel
        visual_target.projection_correction_voxel = float(np.linalg.norm(raw_target_voxel - target_voxel))
        visual_target.projection_depth = float(z)
        visual_target.projection_depth_source = depth_source
        visual_target.projection_source_image = image_id
        visual_target.projection_source_point = [
            float(np.clip(point[0], 0.0, 1.0)),
            float(np.clip(point[1], 0.0, 1.0)),
        ]
        return visual_target

    def _remember_failed_visual_point(self, subtask_info_dict, image_id, point, reason="", step=None):
        if image_id is None or point is None:
            return
        failed_points = subtask_info_dict.setdefault("failed_visual_points", [])
        max_failed_points = int(self.cfg.get("visual_point_failed_cache_size", 20))
        item = {
            "image_id": image_id,
            "point": [
                float(np.clip(point[0], 0.0, 1.0)),
                float(np.clip(point[1], 0.0, 1.0)),
            ],
            "reason": reason,
        }
        if step is not None:
            item["step"] = int(step)
        failed_points.append(item)
        if len(failed_points) > max_failed_points:
            del failed_points[:-max_failed_points]
        logging.info(
            "Remember failed GOAT visual point: "
            f"image={item['image_id']}, point={item['point']}, reason={reason}"
        )

    def _is_failed_visual_point(self, subtask_info_dict, image_id, point):
        if image_id is None or point is None:
            return False
        threshold = float(self.cfg.get("visual_point_failed_cache_threshold", 0.05))
        point = np.asarray(point, dtype=float)
        for item in subtask_info_dict.get("failed_visual_points", []):
            if item.get("image_id") != image_id:
                continue
            cached_point = item.get("point")
            if cached_point is None:
                continue
            if float(np.linalg.norm(point - np.asarray(cached_point, dtype=float))) <= threshold:
                return True
        return False

    def _remember_failed_visual_target(self, subtask_info_dict, visual_target, reason="", step=None):
        if visual_target is None:
            return
        image_id = getattr(visual_target, "image", None)
        image_shape = None
        if image_id in self.scene.all_observations:
            image_shape = self.scene.all_observations[image_id].shape[:2]
        elif image_id in self.scene.all_depths:
            image_shape = self.scene.all_depths[image_id].shape[:2]
        if image_shape is None:
            return

        cam_pose = self.scene.all_cam_poses.get(image_id)
        target_habitat = getattr(visual_target, "habitat_position", None)
        if cam_pose is None or target_habitat is None:
            return

        target_tsdf = pos_habitat_to_normal(target_habitat)
        cam_point = rigid_transform(
            np.asarray(target_tsdf, dtype=float)[None, :],
            np.linalg.inv(pose_habitat_to_tsdf(cam_pose)),
        )[0]
        if cam_point[2] <= 1e-6:
            return

        fx = float(self.cam_intr[0, 0])
        fy = float(self.cam_intr[1, 1])
        cx = float(self.cam_intr[0, 2])
        cy = float(self.cam_intr[1, 2])
        px = cam_point[0] / cam_point[2] * fx + cx
        py = cam_point[1] / cam_point[2] * fy + cy
        h, w = image_shape
        if px < 0 or px >= w or py < 0 or py >= h:
            return
        self._remember_failed_visual_point(
            subtask_info_dict,
            image_id,
            [px / max(w - 1, 1), py / max(h - 1, 1)],
            reason=reason,
            step=step,
        )

    def _visual_point_distance(self, visual_target):
        target_habitat = getattr(visual_target, "habitat_position", None)
        if target_habitat is None:
            return None
        pts_xz = np.asarray(self.pts, dtype=float)[[0, 2]]
        target_xz = np.asarray(target_habitat, dtype=float)[[0, 2]]
        return float(np.linalg.norm(pts_xz - target_xz))

    def _last_visual_point_no_progress(self):
        if not getattr(self, "decision_history", None):
            return False
        last_record = self.decision_history[-1]
        if last_record.get("chosen_type") != "visual_point":
            return False
        start_pos = last_record.get("start_pos")
        end_pos = last_record.get("end_pos")
        if start_pos is None or end_pos is None:
            return False
        move_dist = float(
            np.linalg.norm(
                np.asarray(end_pos, dtype=float)[:2] - np.asarray(start_pos, dtype=float)[:2]
            )
        )
        threshold = float(self.cfg.get("visual_point_no_progress_voxel_threshold", 0.5))
        return move_dist <= threshold

    def _can_finish_with_visual_point(self, visual_target, verify_result, visual_dist, current_visual_image_items):
        if visual_target is None or visual_dist is None:
            return False, "missing visual target or distance"
        if not verify_result.get("verified", False):
            return False, "visual point is not locally verified"
        if verify_result.get("image_id") is None or verify_result.get("point") is None:
            return False, "local verifier did not provide a current-view point"
        current_image_ids = {item["image_id"] for item in current_visual_image_items}
        if verify_result["image_id"] not in current_image_ids:
            return False, "local verifier image is not from current close-range views"

        terminal_dist = float(self.cfg.get("visual_point_terminal_success_distance", 1.05))
        if visual_dist > terminal_dist:
            return False, f"visual point distance {visual_dist:.3f} > {terminal_dist:.3f}"

        # Temporarily do not reject terminal visual points by projection
        # correction distance while visible-side correction is disabled.
        # correction_voxel = float(getattr(visual_target, "projection_correction_voxel", 0.0) or 0.0)
        # correction_m = correction_voxel * float(self.tsdf_planner._voxel_size)
        # max_correction_m = float(self.cfg.get("visual_point_terminal_max_correction", 0.75))
        # if correction_m > max_correction_m:
        #     return False, f"visual point projection correction {correction_m:.3f}m > {max_correction_m:.3f}m"

        return True, "current-view visual point is verified, close, and geometrically stable"

    def _log_visual_point_success_step(
            self,
            global_step,
            cnt_step,
            subtask_metadata,
            subtask_info_dict,
            visual_target,
            verify_result,
            visual_dist,
    ):
        pts_voxel = self.tsdf_planner.habitat2voxel(self.pts)[:2]
        reason = (
            "Visual point target verified from current close-range images: "
            f"{verify_result.get('reason', '')}"
        )
        subtask_info_dict["task_success"] = True
        subtask_info_dict["reason"] = reason
        subtask_info_dict["max_point_choice"] = visual_target
        subtask_info_dict["final_selected_obj_id"] = None
        subtask_info_dict["locked_visual_point_target"] = None
        subtask_info_dict["pending_visual_point_verify"] = False
        subtask_info_dict["visual_point_close_retry_count"] = 0
        subtask_info_dict["locked_visual_point_last_dist"] = None
        subtask_info_dict["visual_point_refine_count"] = 0

        step_metadata = dict(
            location=self.pts,
            location_voxel=pts_voxel,
            angle=self.angle,
            target_arrived=True,
            choose_type=str(type(visual_target)),
            visual_point_verified=True,
            visual_point_distance=visual_dist,
        )
        logging_data = dict(
            choose_type=str(type(visual_target)),
            reason=reason,
            visual_point_verify=verify_result,
            visual_point_distance=visual_dist,
        )
        self.logger.log_step(
            global_step=global_step,
            cnt_step=cnt_step,
            pts_voxel=pts_voxel,
            step_metadata=step_metadata,
            logging_data=logging_data,
            all_scores=None,
        )

        if self.cfg.save_visualization:
            fig = self._make_success_pose_cache_topdown_fig()
            self.logger.save_topdown_visualization(
                global_step=global_step,
                cnt_step=cnt_step,
                subtask_id=self.subtask_id,
                subtask_metadata=subtask_metadata,
                goal_obj_ids_mapping=subtask_info_dict["goal_obj_ids_mapping"],
                fig=fig,
            )
        logging.info(reason)

    @staticmethod
    def _normalize_success_pose_cache_text(text):
        return " ".join(str(text).lower().replace("_", " ").replace("-", " ").split())

    def _success_pose_cache_keys(self, subtask_metadata):
        task_type = subtask_metadata.get("task_type")
        target_category = self._normalize_success_pose_cache_text(subtask_metadata.get("class", ""))
        if task_type == "object":
            return [("object", target_category)]
        if task_type == "description":
            question = self._normalize_success_pose_cache_text(subtask_metadata.get("question", ""))
            return [("description", target_category, question)]
        return []

    def _find_success_pose_cache_match(self, subtask_metadata):
        if not self.enable_success_pose_cache:
            return None

        keys = self._success_pose_cache_keys(subtask_metadata)
        if not keys:
            return None

        candidates = []
        for key in keys:
            candidates.extend(self.success_pose_cache.get(key, []))
        if not candidates:
            return None

        best = None
        for entry in candidates:
            cached_pts = np.asarray(entry["pts"], dtype=float)
            path = habitat_sim.ShortestPath()
            path.requested_start = np.asarray(self.pts, dtype=float)
            path.requested_end = cached_pts
            found_path = self.scene.pathfinder.find_path(path)
            if not found_path or not np.isfinite(path.geodesic_distance):
                continue
            if best is None or path.geodesic_distance < best["geodesic_distance"]:
                best = {
                    "entry": entry,
                    "geodesic_distance": float(path.geodesic_distance),
                    "path_points": [np.asarray(p, dtype=float) for p in path.points],
                }

        return best

    def _record_success_pose_cache(self, subtask_metadata, subtask_info_dict):
        if not self.enable_success_pose_cache or not subtask_info_dict.get("task_success", False):
            return

        keys = self._success_pose_cache_keys(subtask_metadata)
        if not keys:
            return

        max_point_choice = subtask_info_dict.get("max_point_choice")
        snapshot_image = None
        if max_point_choice is not None:
            snapshot_image = getattr(max_point_choice, "image", None)

        entry = {
            "pts": np.asarray(self.pts, dtype=float).tolist(),
            "angle": float(self.angle),
            "task_type": subtask_metadata.get("task_type"),
            "target_category": subtask_metadata.get("class"),
            "question": subtask_metadata.get("question"),
            "subtask_id": self.subtask_id,
            "final_selected_obj_id": subtask_info_dict.get("final_selected_obj_id"),
            "snapshot_image": snapshot_image,
        }
        for key in keys:
            self.success_pose_cache.setdefault(key, []).append(entry)
        logging.info(f"Recorded GOAT success pose cache entry for keys={keys}: {entry}")

    def _save_success_pose_observations(self, object_id=None, snapshot_image=None):
        current_forward_obs, _ = self.scene.get_observation(self.pts, angle=self.angle)
        plt.imsave(
            os.path.join(self.logger.subtask_object_observe_dir, "current_forward.png"),
            current_forward_obs["color_sensor"],
        )

        target_angle = self.angle
        if object_id is not None and object_id in self.scene.objects:
            try:
                target_center = np.asarray(self.scene.objects[object_id]["bbox"].center)
                cur_voxel = self.tsdf_planner.habitat2voxel(self.pts)[:2]
                target_voxel = self.tsdf_planner.habitat2voxel(target_center)[:2]
                target_dir = target_voxel.astype(float) - cur_voxel.astype(float)
                if np.linalg.norm(target_dir) > 1e-6:
                    target_angle = np.arctan2(target_dir[1], target_dir[0]) - np.pi / 2
            except Exception as e:
                logging.warning(
                    f"Failed to compute target-facing cache observation angle for "
                    f"object {object_id}: {e}"
                )

        target_obs, _ = self.scene.get_observation(self.pts, angle=target_angle)
        plt.imsave(
            os.path.join(self.logger.subtask_object_observe_dir, "target.png"),
            target_obs["color_sensor"],
        )

        if snapshot_image:
            snapshot_src = os.path.join(self.eps_snapshot_dir, snapshot_image)
            if os.path.exists(snapshot_src):
                snapshot_stem = os.path.splitext(os.path.basename(snapshot_image))[0]
                shutil.copyfile(
                    snapshot_src,
                    os.path.join(
                        self.logger.subtask_object_observe_dir,
                        f"snapshot_{snapshot_stem}.png",
                    ),
                )
            else:
                logging.warning(f"GOAT cached snapshot image not found for logging: {snapshot_src}")

    def _try_verify_snapshot_success_now(
            self,
            global_step,
            cnt_step,
            subtask_metadata,
            subtask_info_dict,
            max_point_choice,
            selected_obj_id,
    ):
        selected_obj_dist = object_distance_to_agent(self.pts, self.scene, selected_obj_id)
        subtask_info_dict["locked_target_last_dist"] = selected_obj_dist
        logging.info(
            f"GOAT immediate locked object distance check: object={selected_obj_id}, "
            f"dist={selected_obj_dist}"
        )
        if selected_obj_dist is None or selected_obj_dist > self.sim_cfg.success_distance:
            return False

        local_verify = agent_local_object_verify(
            subtask_metadata=subtask_metadata,
            scene=self.scene,
            cfg=self.sim_cfg,
            vlm_cfg=self.vlm_cfg,
            locked_object_id=selected_obj_id,
            pts=self.pts,
        )
        logging.info(f"GOAT immediate local object verification: {local_verify}")
        if not local_verify["verified"] or local_verify["object_id"] is None:
            return False

        verified_obj_id = int(local_verify["object_id"])
        verified_dist = object_distance_to_agent(self.pts, self.scene, verified_obj_id)
        if verified_dist is None or verified_dist > self.sim_cfg.success_distance:
            logging.info(
                f"GOAT immediate verifier selected object {verified_obj_id}, "
                f"but distance is {verified_dist}; continue navigation."
            )
            return False

        snapshot_image = local_verify.get("snapshot_image") or getattr(max_point_choice, "image", None)
        verified_snapshot = make_object_snapshot(
            self.scene,
            verified_obj_id,
            image=snapshot_image,
        )
        if verified_snapshot is not None:
            max_point_choice = verified_snapshot

        reason = (
            "GOAT target verified immediately from current pose after snapshot selection: "
            f"{local_verify.get('reason', '')}"
        )
        subtask_info_dict["task_success"] = True
        subtask_info_dict["reason"] = reason
        subtask_info_dict["max_point_choice"] = max_point_choice
        subtask_info_dict["locked_target_obj_id"] = verified_obj_id
        subtask_info_dict["locked_target_snapshot_id"] = local_verify["snapshot_id"]
        subtask_info_dict["locked_target_snapshot_image"] = snapshot_image
        subtask_info_dict["locked_target_verify_fail_count"] = 0
        subtask_info_dict["locked_target_last_dist"] = verified_dist
        subtask_info_dict["locked_target_force_close"] = False
        subtask_info_dict["final_selected_obj_id"] = verified_obj_id

        self._save_success_pose_observations(
            object_id=verified_obj_id,
            snapshot_image=snapshot_image,
        )

        pts_voxel = self.tsdf_planner.habitat2voxel(self.pts)[:2]
        step_metadata = dict(
            location=self.pts,
            location_voxel=pts_voxel,
            angle=self.angle,
            target_arrived=True,
            choose_type=str(type(max_point_choice)),
            immediate_snapshot_verify=True,
            selected_obj_distance=selected_obj_dist,
            verified_obj_distance=verified_dist,
        )
        logging_data = dict(
            choose_type=str(type(max_point_choice)),
            reason=reason,
            immediate_snapshot_verify=local_verify,
            selected_obj_distance=selected_obj_dist,
            verified_obj_distance=verified_dist,
        )
        self.logger.log_step(
            global_step=global_step,
            cnt_step=cnt_step,
            pts_voxel=pts_voxel,
            step_metadata=step_metadata,
            logging_data=logging_data,
            all_scores=None,
        )

        if self.cfg.save_visualization:
            fig = self._make_success_pose_cache_topdown_fig()
            self.logger.save_topdown_visualization(
                global_step=global_step,
                cnt_step=cnt_step,
                subtask_id=self.subtask_id,
                subtask_metadata=subtask_metadata,
                goal_obj_ids_mapping=subtask_info_dict["goal_obj_ids_mapping"],
                fig=fig,
            )
        logging.info(
            f"GOAT target verified immediately within success distance: "
            f"object={verified_obj_id}, dist={verified_dist}"
        )
        return True

    def _make_success_pose_cache_topdown_fig(self):
        h, w = self.tsdf_planner._tsdf_vol_cpu.shape[:2]
        fig_h = 8 * h / max(1, w)
        fig, ax1 = plt.subplots(figsize=(8, fig_h))

        ft_map = np.zeros((h, w, 3), dtype=np.uint8) + np.asarray([[[255, 255, 255]]], dtype=np.uint8)
        try:
            ft_map[self.tsdf_planner.island > 0] = [200, 200, 200]
        except Exception:
            pass
        try:
            ft_map[(self.tsdf_planner.unexplored == 0) & (self.tsdf_planner.island > 0)] = [194, 246, 198]
        except Exception:
            pass
        try:
            obstacle_map = self.tsdf_planner.get_obstacle_map(height=1.8)
            ft_map[obstacle_map > 0] = [0, 0, 0]
        except Exception:
            pass

        cur_point = self.tsdf_planner.habitat2voxel(self.pts)[:2]
        agent_orientation = self.tsdf_planner.rad2vector(self.angle)
        ax1.imshow(ft_map)
        ax1.axis("off")
        ax1.scatter(cur_point[1], cur_point[0], c=(23 / 255, 188 / 255, 243 / 255), s=400)
        ax1.plot(
            [cur_point[1], cur_point[1] + agent_orientation[1] * 5],
            [cur_point[0], cur_point[0] + agent_orientation[0] * 5],
            color="black",
            linewidth=5,
        )
        return fig

    def _apply_success_pose_cache_match(self, match, global_step, subtask_metadata, subtask_info_dict):
        entry = match["entry"]
        path_points = match["path_points"]
        if not path_points:
            path_points = [np.asarray(self.pts, dtype=float), np.asarray(entry["pts"], dtype=float)]
        cached_pts = np.asarray(entry["pts"], dtype=float)
        if np.linalg.norm(np.asarray(path_points[-1], dtype=float) - cached_pts) > 1e-4:
            path_points.append(cached_pts)

        pts_voxels_path = [
            self.tsdf_planner.habitat2voxel(np.asarray(point, dtype=float))[:2]
            for point in path_points
        ]

        self.pts = cached_pts
        self.angle = float(entry["angle"])
        cached_obj_id = entry.get("final_selected_obj_id")
        if cached_obj_id is not None:
            cached_obj_id = int(cached_obj_id)
        snapshot_image = entry.get("snapshot_image")

        max_point_choice = SnapShot(
            image=snapshot_image or "success_pose_cache",
            color=(1.0, 1.0, 1.0),
            obs_point=self.tsdf_planner.habitat2voxel(self.pts),
            full_obj_list={cached_obj_id: 1.0} if cached_obj_id is not None else {},
            cluster=[cached_obj_id] if cached_obj_id is not None else [],
        )

        subtask_info_dict["task_success"] = True
        subtask_info_dict["reason"] = (
            f"Reused success pose cache from {entry.get('subtask_id')} "
            f"with geodesic distance {match['geodesic_distance']:.3f}."
        )
        subtask_info_dict["max_point_choice"] = max_point_choice
        subtask_info_dict["final_selected_obj_id"] = cached_obj_id
        subtask_info_dict["target_obj_ids_estimate"] = [cached_obj_id] if cached_obj_id is not None else []
        subtask_info_dict["success_pose_cache_hit"] = True

        self.logger.log_pose_cache_jump(
            global_step=global_step,
            cnt_step=0,
            pts_voxels_path=pts_voxels_path,
            geodesic_distance=match["geodesic_distance"],
            step_metadata={
                "location": self.pts,
                "location_voxel": self.tsdf_planner.habitat2voxel(self.pts),
                "angle": self.angle,
                "target_arrived": True,
                "choose_type": "success_pose_cache",
                "cache_source_subtask_id": entry.get("subtask_id"),
                "cache_key_task_type": entry.get("task_type"),
                "cache_target_category": entry.get("target_category"),
            },
            logging_data={
                "choose_type": "success_pose_cache",
                "reason": subtask_info_dict["reason"],
                "cache_entry": entry,
                "cache_geodesic_distance": match["geodesic_distance"],
            },
        )

        self._save_success_pose_observations(
            object_id=cached_obj_id,
            snapshot_image=snapshot_image,
        )

        if self.cfg.save_visualization:
            fig = self._make_success_pose_cache_topdown_fig()
            self.logger.save_topdown_visualization(
                global_step=global_step,
                cnt_step=0,
                subtask_id=self.subtask_id,
                subtask_metadata=subtask_metadata,
                goal_obj_ids_mapping=subtask_info_dict["goal_obj_ids_mapping"],
                fig=fig,
            )

        logging.info(
            f"GOAT success pose cache hit: source={entry.get('subtask_id')}, "
            f"dist={match['geodesic_distance']:.3f}, pts={self.pts}, angle={self.angle}"
        )

    def run_experiment(self):
        """
        Runs the experiment by iterating over scenes and then episodes.
        """
        # self.num_scene是实际有几个数据
        instance_size = math.ceil(self.num_scene / self.cfg.instances)  # 36
        start_ndx = self.cfg.instance * instance_size

        if self.cfg.instances > 1:  # 多进程，
            end_ndx = min(start_ndx + instance_size, self.num_scene)
        else:  # 单进程调试，用self.cfg.num_scenes控制实际想跑几个
            end_ndx = min(start_ndx + self.cfg.num_scenes, self.num_scene)

        for scene_ndx in range(start_ndx, end_ndx):
            try:
                self._run_episode(scene_ndx)
            except Exception as e:
                log_exception(e)

        self._post_experiments()

    def _run_episode(self, scene_ndx: int):  # pretend to be an episode, actually a scene
        """
        Runs a single scene.p

        Args:
            scene_ndx (int): The index of the scene to run.
        """
        scene_data_file = self.scene_data_list[scene_ndx]  ## "xxxx.json"
        self.scene_id = [scene_id for scene_id in self.all_scene_ids if scene_data_file.split('.')[0] in scene_id][
            0]  # "008xx-xxxx"
        scene_data = json.load(
            open(os.path.join(self.goat_test_dir, scene_data_file), "r")
        )
        scene_data["episodes"] = scene_data["episodes"][
                                 self.sim_cfg.start_eps: self.sim_cfg.start_eps + self.sim_cfg.num_episode_per_scene]

        all_navigation_goals = scene_data["goals"]  # obj_id to obj_data, apply for all episodes in this scene

        logging.info(f"Loaded scene {self.scene_id}")

        for episode_ndx, episode in enumerate(scene_data["episodes"]):

            # the following initializing an episode ############

            logging.info(f"Episode {episode_ndx + 1} （epsid: {episode['episode_id']}）/ {len(scene_data['episodes'])}")
            self.episode_id = episode["episode_id"]
            all_subtask_goal_types, all_subtask_goals = (
                prepare_goatbench_navigation_goals(
                    scene_name=scene_data_file.split('.')[0],
                    episode=episode,
                    all_navigation_goals=all_navigation_goals,
                )
            )

            # check whether this episode has been processed
            finished_subtask_ids = list(self.logger.success_by_snapshot.keys())
            finished_episode_subtask = [
                subtask_id
                for subtask_id in finished_subtask_ids
                if subtask_id.startswith(f"{self.scene_id}_{self.episode_id}_")
            ]
            if len(finished_episode_subtask) >= len(all_subtask_goals):
                logging.info(f"Scene {self.scene_id} Episode {self.episode_id} already done!")
                continue

            self.pts, self.angle = get_pts_angle_goatbench(
                episode["start_position"], episode["start_rotation"]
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
            scene_cls = PCMGOATScene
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

            logging.info(f"\n\nScene id: {self.scene_id} - Episode id {self.episode_id} initialization successful!")

            self.curr_run_name = f"{self.scene_id}_ep_{self.episode_id}"

            self.episode_dir = os.path.join(os.environ.get("LOG_DIR"),
                                            f'{self.outer_run_name}/{self.inner_run_name}/{self.curr_run_name}')
            self.eps_frontier_dir = os.path.join(self.episode_dir, 'frontier')
            self.eps_snapshot_dir = os.path.join(self.episode_dir, 'snapshot')
            self.eps_frontier_video_dir = os.path.join(self.episode_dir, 'frontier_video')
            self.eps_visulization_dir = os.path.join(self.episode_dir, 'visualization')
            self.eps_visual_point_dir = os.path.join(self.episode_dir, 'visual_points')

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

            # episode内，同一个环境，子任务共享
            self.visual_seen_mask = None
            self.frontier_place_cache = {}
            self.success_pose_cache = {}
            self.exploration_exhausted = False
            if self.enable_historical_vp:
                self.historical_visual_memory = HistoricalVisualMemory(self.cfg)
                self.historical_visual_memory.reset_episode()
            else:
                self.historical_visual_memory = None

            logging.info(f'\n===================STARTING RUN EPISODE: {self.curr_run_name} ===================\n')

            # run for each subtask
            global_step = 0
            self.global_frame_idx = 0
            for subtask_idx, (goal_type, subtask_goal) in enumerate(
                    zip(all_subtask_goal_types, all_subtask_goals)  # debug
            ):
                self.subtask_id = f"{self.scene_id}_{self.episode_id}_{subtask_idx}"
                logging.info(
                    f"\nScene {self.scene_id} Episode {self.episode_id} Subtask {subtask_idx + 1}/{len(all_subtask_goals)}"
                )
                logging.info(
                    f"\nSubtask type: {goal_type}, category: {subtask_goal[0]['object_category']}"
                )
                if goal_type == "description":
                    logging.info(
                        f"\nSubtask question: {subtask_goal[0]['lang_desc']}"
                    )
                subtask_metadata = self.logger.init_subtask(
                    subtask_id=self.subtask_id,
                    goal_type=goal_type,
                    subtask_goal=subtask_goal,
                    pts=self.pts,
                    scene=self.scene,
                    tsdf_planner=self.tsdf_planner,
                )
                # mapping from the obj id in habitat to the id assigned by concept graph
                # this mapping/alignment is done by heuristic matching between object masks
                goal_obj_ids_mapping = {
                    obj_id: [] for obj_id in subtask_metadata["goal_obj_ids"]
                }

                # reset tsdf planner
                self.tsdf_planner.max_point = None
                self.tsdf_planner.target_point = None
                max_point_choice = None

                # 以下和任务高度相关，每个子任务重置
                self.decision_history = []
                self.pending_visual_frontier_action = None
                if self.enable_visual_frontier_memory:
                    self.frontier_place_cache = reset_frontier_place_cache_feedback(
                        self.frontier_place_cache
                    )
                if self.enable_historical_vp and self.historical_visual_memory is not None:
                    self.historical_visual_memory.reset_subtask()

                # run steps
                subtask_info_dict = dict(task_success=False,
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
                                         historical_vp_last_result=None)


                # default: not clean memory, in the same episode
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
                        if subtask_info_dict['task_success'] or subtask_info_dict.get("no_navigation_target", False):
                            break

                self._record_success_pose_cache(subtask_metadata, subtask_info_dict)

                self._post_subtask(subtask_info_dict, subtask_metadata, goal_type)

    def _run_step(self, cnt_step, global_step, subtask_metadata, subtask_info_dict):
        logging.info(
            f"\n== step: {cnt_step}, global step: {global_step} =="
        )
        history_start_pos = self.tsdf_planner.habitat2voxel(self.pts)[:2].copy()  # KK history

        goal_obj_ids_mapping = subtask_info_dict["goal_obj_ids_mapping"]
        max_point_choice = subtask_info_dict["max_point_choice"]
        reason = subtask_info_dict["reason"]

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
            semantic_obs = obs["semantic_sensor"]
            frame_idx = int(getattr(self, "global_frame_idx", 0))

            obs_file_name = f"{global_step}-{cnt_step}-view_{view_idx}.png"
            step_visual_views.append(
                {
                    "obs_file_name": obs_file_name,
                    "global_step": int(global_step),
                    "step": int(global_step),
                    "subtask_step": int(cnt_step),
                    "frame_idx": frame_idx,
                    "view_idx": int(view_idx),
                    "pts_voxel": pts_voxel_for_views.astype(int).tolist(),
                    "angle": float(ang),
                }
            )
            with torch.no_grad():
                # Concept graph pipeline update
                annotated_rgb, added_obj_ids, target_obj_id_mapping = self.scene.update_scene_graph(
                    image_rgb=rgb[..., :3],
                    depth=depth,
                    intrinsics=self.cam_intr,
                    cam_pos=cam_pose,
                    pts=self.pts,
                    pts_voxel=self.tsdf_planner.habitat2voxel(self.pts),
                    img_path=obs_file_name,
                    frame_idx=frame_idx,
                    semantic_obs=semantic_obs,
                    gt_target_obj_ids=subtask_metadata["goal_obj_ids"]
                )
                resized_rgb = resize_image(rgb, self.sim_cfg.prompt_h, self.sim_cfg.prompt_w)
                self.scene.all_observations[obs_file_name] = rgb
                self.scene.all_depths[obs_file_name] = depth.copy()
                self.scene.all_cam_poses[obs_file_name] = cam_pose.copy()
                rgb_egocentric_views.append(resized_rgb)

                if self.cfg.save_visualization:
                    plt.imsave(
                        os.path.join(self.eps_snapshot_dir, obs_file_name), annotated_rgb
                    )
                else:
                    plt.imsave(
                        os.path.join(self.eps_snapshot_dir, obs_file_name), annotated_rgb
                    )
                    # plt.imsave(os.path.join(self.eps_snapshot_dir, obs_file_name), rgb)
                    # update the mapping of hm3d object id to our detected object id
                for (gt_goal_id, det_goal_id) in target_obj_id_mapping.items():
                    goal_obj_ids_mapping[gt_goal_id].append(det_goal_id)

                all_added_obj_ids += added_obj_ids

            # Clean up or merge redundant objects periodically
            self.scene.periodic_cleanup_objects(
                frame_idx=frame_idx, pts=self.pts,
                goal_obj_ids_mapping=goal_obj_ids_mapping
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
            self.global_frame_idx = frame_idx + 1
        logging.info(f"Goal object mapping: {goal_obj_ids_mapping}")

        # (2) Update Memory Snapshots with hierarchical clustering
        # Choose all the newly added objects as well as the objects nearby as the cluster targets
        all_added_obj_ids = [
            obj_id for obj_id in all_added_obj_ids if obj_id in self.scene.objects
        ]
        # KK history
        # object instance add
        added_ins_num = 0
        added_object_classes = []
        added_sem_num = 0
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
            global_step=global_step
        )
        if not update_success:
            logging.info("Warning! Update frontier map failed!")
            if cnt_step == 0:  # if the first step fails, we should stop
                logging.info(
                    f"Subtask id {self.subtask_id} invalid: update_frontier_map failed!"
                )
                subtask_info_dict["reason"] = "update_frontier_map failed on the first step."
                subtask_info_dict["no_navigation_target"] = True
                return
        frontier_map_failed = not update_success
        no_frontier_available = frontier_map_failed or len(self.tsdf_planner.frontiers) == 0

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

        frontier_place_types = {}
        if self.enable_visual_frontier_memory and self.pending_visual_frontier_action is not None:
            frontier_place_types, self.frontier_place_cache = agent_classify_frontier_place_types(
                self.tsdf_planner,
                self.cfg,
                self.vlm_cfg,
                frontier_place_cache=self.frontier_place_cache,
                current_step=global_step,
            )
            logging.info(
                f"Visual frontier memory frontier place types before target selection: {frontier_place_types}"
            )
            pending = self.pending_visual_frontier_action
            if (
                    self.visual_seen_mask is not None
                    and pending.get("visual_seen_mask_before") is not None
                    and pending["visual_seen_mask_before"].shape == self.visual_seen_mask.shape
            ):
                visual_seen_delta = self.visual_seen_mask & np.logical_not(
                    pending["visual_seen_mask_before"]
                )
                frontier_evidence_feedback = agent_frontier_evidence_feedback(
                    subtask_metadata=subtask_metadata,
                    rgb_egocentric_views=rgb_egocentric_views,
                    added_object_classes=added_object_classes,
                    cfg=self.visual_frontier_memory_cfg,
                    vlm_cfg=self.vlm_cfg,
                )
                self.frontier_place_cache, stale_feedback = update_frontier_stale_from_delta(
                    self.frontier_place_cache,
                    self.tsdf_planner.frontiers,
                    visual_seen_delta,
                    frontier_evidence_feedback,
                    pending_frontier_action=pending,
                    cfg=self.visual_frontier_memory_cfg,
                    current_step=global_step,
                    voxel_size=self.tsdf_planner._voxel_size,
                )
                logging.info(
                    f"GOAT frontier evidence feedback from "
                    f"{pending.get('chosen_id')}: {frontier_evidence_feedback}"
                )
                for fid, feedback_item in stale_feedback.items():
                    if fid in frontier_place_types:
                        frontier_place_types[fid].update(feedback_item)
                logging.info(
                    f"Visual frontier memory stale feedback from "
                    f"{pending.get('chosen_id')}: {stale_feedback}"
                )
            else:
                logging.info(
                    f"Drop pending visual frontier action because visual seen mask is unavailable "
                    f"or shape-mismatched: {pending.get('chosen_id')}"
                )
            self.pending_visual_frontier_action = None

        current_visual_image_items = self._build_visual_point_image_items(step_visual_views)
        if self.enable_historical_vp and self.historical_visual_memory is not None:
            self.historical_visual_memory.record_step(
                step_visual_views=step_visual_views,
                scene=self.scene,
                global_step=global_step,
                subtask_step=cnt_step,
                is_episode_start=(global_step == 0),
                is_subtask_start=(cnt_step == 0),
            )

        # (4) Choose the next navigation point by querying the VLM
        # 如果上一步选择的max_point不是None，是一个Frontier，证明上一步没有到达；清理掉重新找
        if self.tsdf_planner.max_point is not None and type(self.tsdf_planner.max_point) == Frontier:
            # reset target point to allow the model to choose again
            self.tsdf_planner.max_point = None
            self.tsdf_planner.target_point = None
        else:
            # max_point非空，是snapshot，即代表没到达；那么清空target_point，重新用max_point设定target_point
            self.tsdf_planner.target_point = None

        # use the most common id in the mapped ids as the detected target object id
        target_obj_ids_estimate = []
        for obj_id, det_ids in goal_obj_ids_mapping.items():
            if len(det_ids) == 0:
                continue
            target_obj_ids_estimate.append(
                max(set(det_ids), key=det_ids.count)
            )

        subtask_info_dict["target_obj_ids_estimate"] = target_obj_ids_estimate

        # 一开始；上次选了snapshot已到达经末尾判断未能终止；上次选了frontier到达或未到达
        if self.tsdf_planner.max_point is None and self.tsdf_planner.target_point is None:
            locked_obj_id = subtask_info_dict.get("locked_target_obj_id")
            snapshot_selection = {"decision": "null"}
            skip_visual_point_recall_this_step = False
            if locked_obj_id is not None and locked_obj_id not in self.scene.objects:  # locked_obj 无效
                logging.info(f"Unlock GOAT target because object {locked_obj_id} is no longer in scene memory.")
                subtask_info_dict["locked_target_obj_id"] = None
                subtask_info_dict["locked_target_snapshot_id"] = None
                subtask_info_dict["locked_target_snapshot_image"] = None
                subtask_info_dict["locked_target_force_close"] = False
                locked_obj_id = None
            if locked_obj_id is not None and locked_obj_id in self.scene.objects:  # locked_obj有效，构建snapshot
                max_point_choice = make_object_snapshot(
                    self.scene,
                    locked_obj_id,
                    image=subtask_info_dict.get("locked_target_snapshot_image"),
                )
                if max_point_choice is not None:  # 构建成功
                    if subtask_info_dict.get("locked_target_force_close", False):  # 他是true，意味着已经看到目标，但是为了满足成功距离而靠近
                        reason = f"Continue close-range navigation toward locked GOAT target object {locked_obj_id}."
                    else:  # false，即还没到达target点
                        reason = f"Continue navigating toward locked GOAT target object {locked_obj_id}."
                    subtask_info_dict["reason"] = reason
                    subtask_info_dict["max_point_choice"] = max_point_choice
                    history_decision_source = "locked_target"
                    history_chosen_id = f"locked_object_{locked_obj_id}"
                    history_reason = reason
                else:
                    subtask_info_dict["locked_target_obj_id"] = None
                    subtask_info_dict["locked_target_snapshot_id"] = None
                    subtask_info_dict["locked_target_snapshot_image"] = None
                    locked_obj_id = None

            if locked_obj_id is None and snapshot_selection.get("decision") == "null":
                snapshot_selection = agent_object_candidate_select(
                    subtask_metadata=subtask_metadata,
                    scene=self.scene,
                    cfg=self.sim_cfg,
                    vlm_cfg=self.vlm_cfg,
                    tsdf_planner=self.tsdf_planner,
                    pts=self.pts,
                )

            if (
                    locked_obj_id is None
                    and snapshot_selection.get("decision") == "null"
                    and subtask_info_dict.get("pending_visual_point_verify", False)
            ):
                visual_target = subtask_info_dict.get("locked_visual_point_target")
                verify_result = agent_visual_point_local_verify(
                    subtask_metadata=subtask_metadata,
                    image_items=current_visual_image_items,
                    cfg=self.sim_cfg,
                    vlm_cfg=self.vlm_cfg,
                )
                logging.info(f"GOAT visual point local verification: {verify_result}")
                if verify_result.get("point") is not None:
                    self._save_visual_point_overlay(
                        image_id=verify_result.get("image_id"),
                        point=verify_result.get("point"),
                        global_step=global_step,
                        cnt_step=cnt_step,
                        subtask_id=getattr(
                            self,
                            "subtask_id",
                            subtask_metadata.get("question_id", "unknown_subtask"),
                        ),
                        stage="verify",
                        confidence=verify_result.get("confidence"),
                        verified=verify_result.get("verified"),
                        evidence_region=verify_result.get("evidence_region"),
                    )
                subtask_info_dict["pending_visual_point_verify"] = False
                verify_threshold = float(self.cfg.get("visual_point_verify_conf_threshold", 0.65))
                visual_dist = self._visual_point_distance(visual_target) if visual_target is not None else None
                if (
                        verify_result.get("verified", False)
                        and float(verify_result.get("confidence", 0.0)) >= verify_threshold
                ):
                    refine_count = int(subtask_info_dict.get("visual_point_refine_count", 0))
                    max_refine_count = int(self.cfg.get("visual_point_max_refine_count", 4))
                    refined_target = None
                    if (
                            refine_count < max_refine_count
                            and verify_result.get("image_id") is not None
                            and verify_result.get("point") is not None
                    ):
                        refined_target = self._project_visual_point_to_target(
                            image_id=verify_result["image_id"],
                            point=verify_result["point"],
                            confidence=max(
                                float(verify_result.get("point_confidence", 0.0) or 0.0),
                                float(verify_result.get("confidence", 0.0) or 0.0),
                            ),
                            reason=(
                                "Refined visual point from close-range verification: "
                                f"{verify_result.get('reason', '')}"
                            ),
                        )

                    if refined_target is not None:
                        refined_dist = self._visual_point_distance(refined_target)
                        target_shift = None
                        if (
                                visual_target is not None
                                and getattr(visual_target, "habitat_position", None) is not None
                                and getattr(refined_target, "habitat_position", None) is not None
                        ):
                            target_shift = float(
                                np.linalg.norm(
                                    np.asarray(refined_target.habitat_position, dtype=float)[[0, 2]]
                                    - np.asarray(visual_target.habitat_position, dtype=float)[[0, 2]]
                                )
                            )

                        arbitration_candidates = self._build_visual_point_arbitration_candidates(
                            visual_target,
                            refined_target,
                            verify_result,
                        )
                        arbitration_result = None
                        if len(arbitration_candidates) >= 2:
                            arbitration_result = agent_visual_point_arbitrate(
                                subtask_metadata=subtask_metadata,
                                candidates=arbitration_candidates,
                                cfg=self.sim_cfg,
                                vlm_cfg=self.vlm_cfg,
                            )
                            logging.info(f"GOAT visual point arbitration: {arbitration_result}")

                        selected_candidate = (
                            arbitration_result.get("candidate_id")
                            if arbitration_result is not None
                            and arbitration_result.get("decision") == "choose"
                            else None
                        )

                        if selected_candidate == "VP1":
                            can_finish_visual_point, finish_reason = self._can_finish_with_visual_point(
                                visual_target,
                                verify_result,
                                visual_dist,
                                current_visual_image_items,
                            )
                            if can_finish_visual_point:
                                self._log_visual_point_success_step(
                                    global_step=global_step,
                                    cnt_step=cnt_step,
                                    subtask_metadata=subtask_metadata,
                                    subtask_info_dict=subtask_info_dict,
                                    visual_target=visual_target,
                                    verify_result=verify_result,
                                    visual_dist=visual_dist,
                                )
                                return
                            self._remember_failed_visual_target(
                                subtask_info_dict,
                                refined_target,
                                reason="visual point arbitration preferred VP1 but VP1 was not terminal",
                                step=global_step,
                            )
                            self._remember_failed_visual_target(
                                subtask_info_dict,
                                visual_target,
                                reason="visual point arbitration selected VP1 but it could not terminate",
                                step=global_step,
                            )
                            subtask_info_dict["locked_visual_point_target"] = None
                            subtask_info_dict["visual_point_close_retry_count"] = 0
                            subtask_info_dict["locked_visual_point_last_dist"] = None
                            subtask_info_dict["visual_point_refine_count"] = 0
                            logging.info(
                                "Drop visual point target after arbitration selected VP1 but it "
                                f"could not terminate: {finish_reason}"
                            )
                        elif (
                                selected_candidate is None
                        ):
                            self._remember_failed_visual_target(
                                subtask_info_dict,
                                refined_target,
                                reason="visual point arbitration rejected refinement",
                                step=global_step,
                            )
                            self._remember_failed_visual_target(
                                subtask_info_dict,
                                visual_target,
                                reason="visual point arbitration did not produce a reliable continuation",
                                step=global_step,
                            )
                            subtask_info_dict["locked_visual_point_target"] = None
                            subtask_info_dict["visual_point_close_retry_count"] = 0
                            subtask_info_dict["locked_visual_point_last_dist"] = None
                            subtask_info_dict["visual_point_refine_count"] = 0
                            logging.info(
                                "Drop visual point target after arbitration/refinement rejection: "
                                f"arbitration={arbitration_result}, old_dist={visual_dist}, "
                                f"refined_dist={refined_dist}, shift={target_shift}"
                            )
                        else:
                            subtask_info_dict["visual_point_refine_count"] = refine_count + 1
                            subtask_info_dict["locked_visual_point_last_dist"] = refined_dist
                            subtask_info_dict["visual_point_close_retry_count"] = 0

                            can_finish_visual_point, finish_reason = self._can_finish_with_visual_point(
                                refined_target,
                                verify_result,
                                refined_dist,
                                current_visual_image_items,
                            )
                            if can_finish_visual_point:
                                self._log_visual_point_success_step(
                                    global_step=global_step,
                                    cnt_step=cnt_step,
                                    subtask_metadata=subtask_metadata,
                                    subtask_info_dict=subtask_info_dict,
                                    visual_target=refined_target,
                                    verify_result=verify_result,
                                    visual_dist=refined_dist,
                                )
                                return
                            logging.info(
                                "Visual point verified and arbitration selected VP2, "
                                f"but not allowed to terminate yet: {finish_reason}"
                            )
                            subtask_info_dict["locked_visual_point_target"] = refined_target
                            snapshot_selection = {
                                "decision": "visual_point",
                                "max_point_choice": refined_target,
                                "image_id": getattr(refined_target, "image", None),
                                "reason": (
                                    "Visual point target is verified but outside success distance; "
                                    "navigate to the refined current-view target point."
                                ),
                            }
                    else:
                        if visual_dist is not None and visual_dist <= self.sim_cfg.success_distance:
                            can_finish_visual_point, finish_reason = self._can_finish_with_visual_point(
                                visual_target,
                                verify_result,
                                visual_dist,
                                current_visual_image_items,
                            )
                            if can_finish_visual_point:
                                logging.info(
                                    "Finish from verified visual point without additional refinement: "
                                    f"dist={visual_dist}, refine_count={refine_count}"
                                )
                                self._log_visual_point_success_step(
                                    global_step=global_step,
                                    cnt_step=cnt_step,
                                    subtask_metadata=subtask_metadata,
                                    subtask_info_dict=subtask_info_dict,
                                    visual_target=visual_target,
                                    verify_result=verify_result,
                                    visual_dist=visual_dist,
                                )
                                return
                            self._remember_failed_visual_target(
                                subtask_info_dict,
                                visual_target,
                                reason=(
                                    "verified close visual point could not safely terminate "
                                    f"without refinement: {finish_reason}"
                                ),
                                step=global_step,
                            )
                            subtask_info_dict["locked_visual_point_target"] = None
                            subtask_info_dict["visual_point_close_retry_count"] = 0
                            subtask_info_dict["locked_visual_point_last_dist"] = None
                            subtask_info_dict["visual_point_refine_count"] = 0
                            logging.info(
                                "Drop close verified visual point instead of revisiting the same "
                                f"target without refinement: dist={visual_dist}, "
                                f"refine_count={refine_count}, reason={finish_reason}"
                            )
                        else:
                            self._remember_failed_visual_target(
                                subtask_info_dict,
                                visual_target,
                                reason="verified visual point could not provide current-view refinement",
                                step=global_step,
                            )
                            subtask_info_dict["locked_visual_point_target"] = None
                            subtask_info_dict["visual_point_close_retry_count"] = 0
                            subtask_info_dict["locked_visual_point_last_dist"] = None
                            subtask_info_dict["visual_point_refine_count"] = 0
                            logging.info(
                                "Drop visual point target after verified-but-not-close-enough state "
                                "because no current-view refinement point was available: "
                                f"dist={visual_dist}, refine_count={refine_count}"
                            )
                else:
                    if self._last_visual_point_no_progress():
                        skip_visual_point_recall_this_step = True
                    subtask_info_dict["locked_visual_point_target"] = None
                    subtask_info_dict["visual_point_close_retry_count"] = 0
                    subtask_info_dict["locked_visual_point_last_dist"] = None
                    subtask_info_dict["visual_point_refine_count"] = 0
                    subtask_info_dict["visual_point_fail_count"] = int(
                        subtask_info_dict.get("visual_point_fail_count", 0)
                    ) + 1
                    logging.info(
                        "Drop visual point target after failed local verification without "
                        "adding it to failed visual point cache: "
                        f"{verify_result.get('reason', '')}"
                    )
                    if skip_visual_point_recall_this_step:
                        logging.info(
                            "Skip visual point recall this step because the previous visual "
                            "point action made no movement and local verification failed."
                        )

            if locked_obj_id is None and snapshot_selection.get("decision") != "snapshot":
                if (
                        snapshot_selection.get("decision") != "visual_point"
                        and subtask_info_dict.get("locked_visual_point_target") is None
                        and not skip_visual_point_recall_this_step
                ):
                    recall_result = agent_visual_point_recall(
                        subtask_metadata=subtask_metadata,
                        image_items=current_visual_image_items,
                        cfg=self.sim_cfg,
                        vlm_cfg=self.vlm_cfg,
                    )
                    logging.info(f"GOAT visual point recall: {recall_result}")
                    if recall_result.get("decision") == "visual_point" and recall_result.get("point") is not None:
                        self._save_visual_point_overlay(
                            image_id=recall_result.get("image_id"),
                            point=recall_result.get("point"),
                            global_step=global_step,
                            cnt_step=cnt_step,
                            subtask_id=getattr(
                                self,
                                "subtask_id",
                                subtask_metadata.get("question_id", "unknown_subtask"),
                            ),
                            stage="recall",
                            confidence=recall_result.get("confidence"),
                            verified=None,
                            evidence_region=recall_result.get("evidence_region"),
                        )
                    recall_threshold = float(self.cfg.get("visual_point_recall_conf_threshold", 0.70))
                    if (
                            recall_result.get("decision") == "visual_point"
                            and float(recall_result.get("confidence", 0.0)) >= recall_threshold
                    ):
                        if self._is_failed_visual_point(
                                subtask_info_dict,
                                recall_result["image_id"],
                                recall_result["point"],
                        ):
                            logging.info(
                                "Skip GOAT visual point recall because it matches a failed point cache: "
                                f"image={recall_result['image_id']}, point={recall_result['point']}"
                            )
                        else:
                            visual_target = self._project_visual_point_to_target(
                                image_id=recall_result["image_id"],
                                point=recall_result["point"],
                                confidence=recall_result.get("confidence", 0.0),
                                reason=recall_result.get("reason", ""),
                            )
                            if visual_target is not None:
                                snapshot_selection = {
                                    "decision": "visual_point",
                                    "max_point_choice": visual_target,
                                    "image_id": recall_result["image_id"],
                                    "reason": recall_result.get("reason", ""),
                                }
                                subtask_info_dict["visual_point_close_retry_count"] = 0
                                subtask_info_dict["locked_visual_point_last_dist"] = None
                                subtask_info_dict["visual_point_refine_count"] = 0
                            else:
                                self._remember_failed_visual_point(
                                    subtask_info_dict,
                                    recall_result["image_id"],
                                    recall_result["point"],
                                    reason="visual point projection failed",
                                    step=global_step,
                                )
                has_current_evidence = (
                        locked_obj_id is not None
                        or snapshot_selection.get("decision") in ("snapshot", "visual_point")
                )
                self._update_historical_vp_progress(subtask_info_dict, has_current_evidence)
                if (
                        snapshot_selection.get("decision") == "null"
                        and subtask_info_dict.get("locked_visual_point_target") is None
                        and not skip_visual_point_recall_this_step
                ):
                    historical_selection = self._maybe_recall_historical_visual_point(
                        subtask_metadata=subtask_metadata,
                        subtask_info_dict=subtask_info_dict,
                        current_visual_image_items=current_visual_image_items,
                        global_step=global_step,
                        cnt_step=cnt_step,
                    )
                    if historical_selection is not None:
                        snapshot_selection = historical_selection
            if (
                    snapshot_selection.get("decision") == "snapshot"
                    and self._is_failed_navigation_object(
                        subtask_info_dict,
                        snapshot_selection.get("object_id"),
                    )
            ):
                logging.info(
                    f"Skip GOAT snapshot object {snapshot_selection.get('object_id')} "
                    "because its navigation target setup failed repeatedly in this subtask."
                )
                snapshot_selection = {"decision": "null"}
            if snapshot_selection["decision"] == "snapshot":
                max_point_choice = snapshot_selection["max_point_choice"]
                logging.info(
                    f"GOAT snapshot object selected: "
                    f"{snapshot_selection['snapshot_id']}, "
                    f"object {snapshot_selection['object_id']}"
                )
                # update the episode dict to return to the controller
                subtask_info_dict["reason"] = snapshot_selection["reason"]
                subtask_info_dict["max_point_choice"] = max_point_choice
                subtask_info_dict["locked_target_obj_id"] = snapshot_selection["object_id"]
                subtask_info_dict["locked_target_snapshot_id"] = snapshot_selection["snapshot_id"]
                subtask_info_dict["locked_target_snapshot_image"] = snapshot_selection["snapshot_image"]
                subtask_info_dict["locked_target_fail_count"] = 0
                subtask_info_dict["locked_target_verify_fail_count"] = 0
                subtask_info_dict["locked_target_last_dist"] = None
                subtask_info_dict["locked_target_force_close"] = False
                subtask_info_dict["locked_visual_point_target"] = None
                subtask_info_dict["pending_visual_point_verify"] = False
                subtask_info_dict["visual_point_close_retry_count"] = 0
                subtask_info_dict["locked_visual_point_last_dist"] = None
                subtask_info_dict["visual_point_refine_count"] = 0

                # history recorded
                history_decision_source = "vlm_decision"
                history_chosen_id = snapshot_selection["snapshot_id"]  # KK history
                history_reason = snapshot_selection["reason"]
                # Do not terminate immediately after selecting a snapshot. For GOAT,
                # the agent must first navigate to the planned observation point;
                # distance to an object can be small even from the wrong side of a wall.
                # if self._try_verify_snapshot_success_now(
                #         global_step=global_step,
                #         cnt_step=cnt_step,
                #         subtask_metadata=subtask_metadata,
                #         subtask_info_dict=subtask_info_dict,
                #         max_point_choice=max_point_choice,
                #         selected_obj_id=snapshot_selection["object_id"],
                # ):
                #     return
            elif snapshot_selection["decision"] == "visual_point":
                max_point_choice = snapshot_selection["max_point_choice"]
                reason = (
                    "Navigate to VLM-selected visual point for missed-object recovery: "
                    f"{snapshot_selection.get('reason', '')}"
                )
                subtask_info_dict["reason"] = reason
                subtask_info_dict["max_point_choice"] = max_point_choice
                subtask_info_dict["locked_visual_point_target"] = max_point_choice
                subtask_info_dict["pending_visual_point_verify"] = False

                history_decision_source = "vlm_visual_point"
                history_chosen_id = f"VP-{snapshot_selection.get('image_id')}"
                history_reason = reason
            elif locked_obj_id is None:
                if getattr(self, "exploration_exhausted", False) or no_frontier_available:
                    if len(self.tsdf_planner.frontiers) == 0 and not frontier_map_failed:
                        self.exploration_exhausted = True
                    reason = (
                        "No snapshot target was selected and no frontier is available; "
                        "stop this subtask without frontier navigation."
                    )
                    subtask_info_dict["reason"] = reason
                    subtask_info_dict["max_point_choice"] = None
                    subtask_info_dict["no_navigation_target"] = True
                    logging.info(reason)
                    return
                # 选择frontier
                # 从当前位置，预想计算走每个frontier要到达的位置，因为frontier.position本身并不是真实的下一时刻位置
                frontiers_next_pos = []
                for frontier in self.tsdf_planner.frontiers:
                    _target_point = self.tsdf_planner.pretend_set_next_navigation_point(frontier)
                    if _target_point is None:
                        reason = "Frontier target preview failed; stop this subtask without navigation."
                        subtask_info_dict["reason"] = reason
                        subtask_info_dict["max_point_choice"] = None
                        subtask_info_dict["no_navigation_target"] = True
                        logging.info(reason)
                        return
                    _next_point = self.tsdf_planner.pretend_agent_step(
                        pts=self.pts,
                        target_point=_target_point,
                        pathfinder=self.scene.pathfinder,
                        cfg=self.sim_cfg.planner
                    )
                    frontiers_next_pos.append(_next_point)
                frontier_agent_task_cue_scores, task_cue_reasons = agent_reactive_task_cue(
                    subtask_metadata,
                    self.tsdf_planner,
                    self.cfg,
                    self.vlm_cfg,
                )
                if self.enable_visual_frontier_memory:
                    if not frontier_place_types:
                        frontier_place_types, self.frontier_place_cache = agent_classify_frontier_place_types(
                            self.tsdf_planner,
                            self.cfg,
                            self.vlm_cfg,
                            frontier_place_cache=self.frontier_place_cache,
                            current_step=global_step,
                        )
                    logging.info(
                        f"Visual frontier memory frontier place types: {frontier_place_types}"
                    )

                if self.enable_active:
                    frontier_agent_hidden_space_scores, hidden_space_reasons = agent_active_hidden_space(
                        self.tsdf_planner,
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
                if max_point_choice is None:
                    reason = (
                        "No valid frontier choice was produced; "
                        "stop this subtask without navigation."
                    )
                    subtask_info_dict["reason"] = reason
                    subtask_info_dict["max_point_choice"] = None
                    subtask_info_dict["no_navigation_target"] = True
                    logging.info(reason)
                    return
                if self.enable_visual_frontier_memory:
                    self.frontier_place_cache = update_frontier_place_cache_from_scores(
                        self.frontier_place_cache,
                        all_scores,
                        global_step,
                        chosen_id=chosen_id,
                    )
                reason = ""
                for fid, r in task_cue_reasons.items():
                    hidden_append_reason = hidden_space_reasons[fid] if hidden_space_reasons else " "
                    reason += f"{fid}: {r} // {hidden_append_reason} \n"
                subtask_info_dict["reason"] = reason
                subtask_info_dict["max_point_choice"] = max_point_choice
                history_decision_source = "vlm_decision"  # KK history
                history_chosen_id = chosen_id  # KK history
                history_reason = reason

            # 设置导航点：不管选择snapshot还是frontier，都设置下一导航点
            # set the vlm choice as the navigation target
            update_success = self.tsdf_planner.set_next_navigation_point(
                choice=max_point_choice,
                pts=self.pts,
                objects=self.scene.objects,
                cfg=self.sim_cfg.planner,
                pathfinder=self.scene.pathfinder,
                observe_snapshot=not (
                    type(max_point_choice) == SnapShot
                    and subtask_info_dict.get("locked_target_force_close", False)
                ),
            )
            if not update_success:
                self.tsdf_planner.max_point = None
                self.tsdf_planner.target_point = None
                subtask_info_dict["max_point_choice"] = None
                if type(max_point_choice) == SnapShot:
                    failed_obj_id, nav_fail_count, nav_blacklisted = self._record_failed_snapshot_navigation(
                        subtask_info_dict,
                        max_point_choice,
                    )
                    subtask_info_dict["locked_target_fail_count"] = int(
                        subtask_info_dict.get("locked_target_fail_count", 0)
                    ) + 1
                    if subtask_info_dict["locked_target_fail_count"] >= 3 or nav_blacklisted:
                        logging.info(
                            f"Unlock GOAT target after repeated navigation target setup failures: "
                            f"{subtask_info_dict.get('locked_target_obj_id')}, "
                            f"failed_obj={failed_obj_id}, failed_count={nav_fail_count}"
                        )
                        subtask_info_dict["locked_target_obj_id"] = None
                        subtask_info_dict["locked_target_snapshot_id"] = None
                        subtask_info_dict["locked_target_snapshot_image"] = None
                        subtask_info_dict["locked_target_force_close"] = False
                        subtask_info_dict["locked_target_last_dist"] = None
                elif type(max_point_choice) == VisualPointTarget:
                    self._remember_failed_visual_target(
                        subtask_info_dict,
                        max_point_choice,
                        reason="visual point navigation target setup failed",
                        step=global_step,
                    )
                    subtask_info_dict["locked_visual_point_target"] = None
                    subtask_info_dict["pending_visual_point_verify"] = False
                    subtask_info_dict["visual_point_close_retry_count"] = 0
                    subtask_info_dict["locked_visual_point_last_dist"] = None
                    subtask_info_dict["visual_point_refine_count"] = 0
                    subtask_info_dict["visual_point_fail_count"] = int(
                        subtask_info_dict.get("visual_point_fail_count", 0)
                    ) + 1
                logging.info(
                    f"Question id {self.subtask_id} invalid: set_next_navigation_point failed!"
                )
                return

            history_chosen_pos = None
            if getattr(max_point_choice, "position", None) is not None:
                history_chosen_pos = np.asarray(max_point_choice.position).astype(float).tolist()

        else:
            # 上次选了snapshot未到达，此时max_point没有被清空，target_point被清空，重新设置target_point
            # 由于函数内部要求max_point为空，因此先置为空
            history_decision_source = "from the last decision"
            raw_history_chosen_id = self.tsdf_planner.max_point.image
            try:
                history_chosen_id = "S-{}-{}-{}".format(
                    raw_history_chosen_id.split("-")[0],
                    raw_history_chosen_id.split("-")[1],
                    raw_history_chosen_id.split("_")[1][:-4],
                )
            except Exception:
                history_chosen_id = str(raw_history_chosen_id)
            # KK history
            history_reason = reason  # 来自上一step的reason

            max_point_temp = self.tsdf_planner.max_point  # 其实应该与max_point_choice相同
            max_point_choice = max_point_temp
            self.tsdf_planner.max_point = None
            update_success = self.tsdf_planner.set_next_navigation_point(
                choice=max_point_temp,
                pts=self.pts,
                objects=self.scene.objects,
                cfg=self.sim_cfg.planner,
                pathfinder=self.scene.pathfinder,
                observe_snapshot=not (
                    type(max_point_temp) == SnapShot
                    and subtask_info_dict.get("locked_target_force_close", False)
                ),
            )
            if not update_success:
                self.tsdf_planner.max_point = None
                self.tsdf_planner.target_point = None
                subtask_info_dict["max_point_choice"] = None
                if type(max_point_temp) == SnapShot:
                    failed_obj_id, nav_fail_count, nav_blacklisted = self._record_failed_snapshot_navigation(
                        subtask_info_dict,
                        max_point_temp,
                    )
                    subtask_info_dict["locked_target_fail_count"] = int(
                        subtask_info_dict.get("locked_target_fail_count", 0)
                    ) + 1
                    if subtask_info_dict["locked_target_fail_count"] >= 3 or nav_blacklisted:
                        logging.info(
                            f"Unlock GOAT target after repeated navigation target setup failures: "
                            f"{subtask_info_dict.get('locked_target_obj_id')}, "
                            f"failed_obj={failed_obj_id}, failed_count={nav_fail_count}"
                        )
                        subtask_info_dict["locked_target_obj_id"] = None
                        subtask_info_dict["locked_target_snapshot_id"] = None
                        subtask_info_dict["locked_target_snapshot_image"] = None
                        subtask_info_dict["locked_target_force_close"] = False
                        subtask_info_dict["locked_target_last_dist"] = None
                elif type(max_point_temp) == VisualPointTarget:
                    self._remember_failed_visual_target(
                        subtask_info_dict,
                        max_point_temp,
                        reason="visual point navigation target setup failed",
                        step=global_step,
                    )
                    subtask_info_dict["locked_visual_point_target"] = None
                    subtask_info_dict["pending_visual_point_verify"] = False
                    subtask_info_dict["visual_point_close_retry_count"] = 0
                    subtask_info_dict["locked_visual_point_last_dist"] = None
                    subtask_info_dict["visual_point_refine_count"] = 0
                    subtask_info_dict["visual_point_fail_count"] = int(
                        subtask_info_dict.get("visual_point_fail_count", 0)
                    ) + 1
                logging.info(
                    f"Question id {self.subtask_id} invalid: set_next_navigation_point failed!"
                )
                return
            history_chosen_pos = None
            if getattr(max_point_temp, "position", None) is not None:
                history_chosen_pos = np.asarray(max_point_temp.position).astype(float).tolist()

        if (
                self.enable_visual_frontier_memory
                and type(max_point_choice) == Frontier
                and self.visual_seen_mask is not None
        ):
            chosen_place_info = frontier_place_types.get(chosen_id, {})
            self.pending_visual_frontier_action = {
                "step": int(global_step),
                "subtask_step": int(cnt_step),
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
            logging.info(f"Question id {self.subtask_id} invalid: agent_step failed!")
            return

        # update agent's position and rotation, and log the step
        pts, angle, pts_voxel, fig, _, target_arrived = return_values
        self.pts, self.angle = pts, angle

        # KK history
        history_record = {
            "step": global_step,
            "subtask_step": cnt_step,
            # 以下是当前决策立刻出结果
            "decision_source": history_decision_source,
            "chosen_type": (
                "frontier" if type(max_point_choice) == Frontier
                else "visual_point" if type(max_point_choice) == VisualPointTarget
                else "snapshot"
            ),
            "chosen_id": history_chosen_id,
            "chosen_pos": history_chosen_pos,
            "start_pos": np.asarray(history_start_pos).astype(float).tolist(),
            "end_pos": np.asarray(pts_voxel).astype(float).tolist(),
            "target_arrived": bool(target_arrived),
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

        if type(max_point_choice) == VisualPointTarget:
            subtask_info_dict["locked_visual_point_target"] = max_point_choice
            if target_arrived:
                subtask_info_dict["pending_visual_point_verify"] = True
                logging.info(
                    "Arrived at VLM-selected visual point; defer success decision "
                    "until next-step close-range verification."
                )

        #（6）如果选择的是snapshot，并且已经到达了，此时max_point和target_point都已被清空，需要确认是否到达目标物体1m内
        # 环视确认，感觉可以用上证据确认手段，
        if type(max_point_choice) == SnapShot and len(max_point_choice.cluster) > 0:
            selected_obj_id = int(max_point_choice.cluster[0])
            selected_obj_dist = object_distance_to_agent(self.pts, self.scene, selected_obj_id)
            previous_dist = subtask_info_dict.get("locked_target_last_dist")
            subtask_info_dict["locked_target_last_dist"] = selected_obj_dist
            logging.info(
                f"GOAT locked object distance check: object={selected_obj_id}, "
                f"dist={selected_obj_dist}, target_arrived={target_arrived}"
            )

            if selected_obj_dist is None:
                subtask_info_dict["locked_target_obj_id"] = None
                subtask_info_dict["locked_target_snapshot_id"] = None
                subtask_info_dict["locked_target_snapshot_image"] = None
                subtask_info_dict["locked_target_force_close"] = False
                logging.info(f"Unlock GOAT target because object {selected_obj_id} is missing.")
            elif target_arrived and selected_obj_dist <= self.sim_cfg.success_distance:
                local_verify = agent_local_object_verify(
                    subtask_metadata=subtask_metadata,
                    scene=self.scene,
                    cfg=self.sim_cfg,
                    vlm_cfg=self.vlm_cfg,
                    locked_object_id=selected_obj_id,
                    pts=self.pts,
                )
                logging.info(f"GOAT local object verification: {local_verify}")

                if local_verify["verified"] and local_verify["object_id"] is not None:
                    verified_obj_id = int(local_verify["object_id"])
                    verified_dist = object_distance_to_agent(self.pts, self.scene, verified_obj_id)
                    subtask_info_dict["locked_target_obj_id"] = verified_obj_id
                    subtask_info_dict["locked_target_snapshot_id"] = local_verify["snapshot_id"]
                    subtask_info_dict["locked_target_snapshot_image"] = local_verify["snapshot_image"]
                    subtask_info_dict["locked_target_verify_fail_count"] = 0
                    subtask_info_dict["locked_target_last_dist"] = verified_dist

                    verified_snapshot = make_object_snapshot(
                        self.scene,
                        verified_obj_id,
                        image=local_verify["snapshot_image"],
                    )
                    if verified_snapshot is not None:
                        subtask_info_dict["max_point_choice"] = verified_snapshot
                        max_point_choice = verified_snapshot

                    if verified_dist is not None and verified_dist <= self.sim_cfg.success_distance:
                        subtask_info_dict["task_success"] = True
                        subtask_info_dict["final_selected_obj_id"] = verified_obj_id
                        subtask_info_dict["locked_target_force_close"] = False
                        current_forward_obs, _ = self.scene.get_observation(self.pts, angle=self.angle)
                        plt.imsave(
                            os.path.join(
                                self.logger.subtask_object_observe_dir,
                                "current_forward.png",
                            ),
                            current_forward_obs["color_sensor"],
                        )
                        target_angle = self.angle
                        try:
                            target_center = np.asarray(
                                self.scene.objects[verified_obj_id]["bbox"].center
                            )
                            cur_voxel = self.tsdf_planner.habitat2voxel(self.pts)[:2]
                            target_voxel = self.tsdf_planner.habitat2voxel(target_center)[:2]
                            target_dir = target_voxel.astype(float) - cur_voxel.astype(float)
                            if np.linalg.norm(target_dir) > 1e-6:
                                target_angle = np.arctan2(target_dir[1], target_dir[0]) - np.pi / 2
                        except Exception as e:
                            logging.warning(
                                f"Failed to compute target-facing observation angle for "
                                f"object {verified_obj_id}: {e}"
                            )
                        target_obs, _ = self.scene.get_observation(self.pts, angle=target_angle)
                        plt.imsave(
                            os.path.join(
                                self.logger.subtask_object_observe_dir,
                                "target.png",
                            ),
                            target_obs["color_sensor"],
                        )
                        snapshot_image = local_verify.get("snapshot_image") or max_point_choice.image
                        snapshot_src = os.path.join(self.eps_snapshot_dir, snapshot_image)
                        if os.path.exists(snapshot_src):
                            snapshot_stem = os.path.splitext(os.path.basename(snapshot_image))[0]
                            shutil.copyfile(
                                snapshot_src,
                                os.path.join(
                                    self.logger.subtask_object_observe_dir,
                                    f"snapshot_{snapshot_stem}.png",
                                ),
                            )
                        else:
                            logging.warning(
                                f"GOAT verified snapshot image not found for logging: {snapshot_src}"
                            )
                        logging.info(
                            f"GOAT target verified within success distance: "
                            f"object={verified_obj_id}, dist={verified_dist}"
                        )
                    else:
                        subtask_info_dict["locked_target_force_close"] = True
                        self.tsdf_planner.max_point = None
                        self.tsdf_planner.target_point = None
                        logging.info(
                            f"GOAT verifier switched/kept object {verified_obj_id}, "
                            f"but distance is still {verified_dist}; continue close navigation."
                        )
                else:
                    subtask_info_dict["locked_target_verify_fail_count"] = int(
                        subtask_info_dict.get("locked_target_verify_fail_count", 0)
                    ) + 1
                    if subtask_info_dict["locked_target_verify_fail_count"] >= 2:
                        logging.info(
                            f"Unlock GOAT target after repeated local verification failures: "
                            f"{selected_obj_id}"
                        )
                        subtask_info_dict["locked_target_obj_id"] = None
                        subtask_info_dict["locked_target_snapshot_id"] = None
                        subtask_info_dict["locked_target_snapshot_image"] = None
                        subtask_info_dict["locked_target_force_close"] = False
                    else:
                        subtask_info_dict["locked_target_force_close"] = True
                    self.tsdf_planner.max_point = None
                    self.tsdf_planner.target_point = None
            elif target_arrived:
                subtask_info_dict["locked_target_force_close"] = True
                if previous_dist is not None and selected_obj_dist > previous_dist + 0.2:
                    subtask_info_dict["locked_target_fail_count"] = int(
                        subtask_info_dict.get("locked_target_fail_count", 0)
                    ) + 1
                else:
                    subtask_info_dict["locked_target_fail_count"] = 0

                if subtask_info_dict["locked_target_fail_count"] >= 3:
                    logging.info(
                        f"Unlock GOAT target after distance stopped improving: "
                        f"object={selected_obj_id}, dist={selected_obj_dist}"
                    )
                    subtask_info_dict["locked_target_obj_id"] = None
                    subtask_info_dict["locked_target_snapshot_id"] = None
                    subtask_info_dict["locked_target_snapshot_image"] = None
                    subtask_info_dict["locked_target_force_close"] = False
                else:
                    logging.info(
                        f"GOAT reached snapshot observation point but object is still outside "
                        f"success distance; keep lock and force closer navigation next step."
                    )



        step_metadata = dict(
            location=pts,
            location_voxel=pts_voxel,
            angle=angle,
            target_arrived=target_arrived,
            choose_type=str(type(max_point_choice))
        )
        logging_data = dict(
            choose_type=str(type(max_point_choice)),
            )
        self.logger.log_step(global_step=global_step,
                             cnt_step=cnt_step,
                             pts_voxel=pts_voxel,
                             step_metadata=step_metadata,
                             logging_data=logging_data,
                             all_scores=all_scores if type(max_point_choice) == Frontier else None
                             )

        logging.info(f"Current position: {pts}, {self.logger.subtask_explore_dist:.3f}")

        # sanity check about objects, scene graph, snapshots, ...
        self.scene.sanity_check(cfg=self.sim_cfg)

        if self.cfg.save_visualization:
            # save the top-down visualization
            self.logger.save_topdown_visualization(
                global_step=global_step,
                cnt_step=cnt_step,
                subtask_id=self.subtask_id,
                subtask_metadata=subtask_metadata,
                goal_obj_ids_mapping=goal_obj_ids_mapping,
                fig=fig,
            )
            # save the visualization of vlm's choice at each step
            self.logger.save_frontier_visualization(
                global_step=global_step,
                cnt_step=cnt_step,
                subtask_id=self.subtask_id,
                tsdf_planner=self.tsdf_planner,
                max_point_choice=max_point_choice,
                global_caption=f"{subtask_metadata['question']}\n{subtask_metadata['task_type']}\n{subtask_metadata['class']}",
            )

    def _post_subtask(self, subtask_info_dict, subtask_metadata, goal_type):
        """
        Called after the episode is complete, saves the dataframe log, and resets the environment.
        Sends a request to the aggregator server if parallel is set to True.
        """
        task_success = subtask_info_dict["task_success"]
        target_obj_ids_estimate = subtask_info_dict["target_obj_ids_estimate"]
        max_point_choice = subtask_info_dict["max_point_choice"]
        chosen_cluster = getattr(max_point_choice, "cluster", []) if max_point_choice is not None else []

        if task_success and np.any(
                [
                    obj_id in chosen_cluster
                    for obj_id in target_obj_ids_estimate
                ]
        ):
            success_by_snapshot = True
            logging.info(
                f"Success: {target_obj_ids_estimate} in chosen snapshot {max_point_choice.image}!"
            )
        else:
            success_by_snapshot = False
            logging.info(
                f"Fail: {target_obj_ids_estimate} not in chosen snapshot!"
            )
        # calculate the distance to the nearest view point
        agent_subtask_distance = calc_agent_subtask_distance(
            self.pts, subtask_metadata["viewpoints"], self.scene.pathfinder
        )
        if agent_subtask_distance <= self.sim_cfg.success_distance:
            success_by_distance = True
            logging.info(
                f"Success: agent reached the target viewpoint at distance {agent_subtask_distance}!"
            )
        else:
            success_by_distance = False
            logging.info(
                f"Fail: agent failed to reach the target viewpoint at distance {agent_subtask_distance}!"
            )

        self.logger.log_subtask_result(
            success_by_snapshot=success_by_snapshot,
            success_by_distance=success_by_distance,
            subtask_id=self.subtask_id,
            gt_subtask_explore_dist=subtask_metadata["gt_subtask_explore_dist"],
            goal_type=goal_type,
            n_total_snapshots=len(self.scene.snapshots),
            n_total_frames=len(self.scene.frames),
        )

        logging.info(f"Scene graph of question {self.subtask_id}:")
        logging.info(f"Question: {subtask_metadata['question']}")
        logging.info(f"Task type: {subtask_metadata['task_type']}")
        logging.info(f"Answer: {subtask_metadata['class']}")
        self.scene.print_scene_graph()

        # update the saved results after each episode
        self.logger.save_results()

        ######################

        logging.info('\n===================RUN COMPLETE===================\n')

        # if self.cfg.parallel:
        #     try:
        #         response = requests.post(f'http://localhost:{self.cfg.port}/log', json=self.wandb_log_data)
        #         if response.status_code != 200:
        #             logging.error(f"Failed to send metrics: {response.text}")
        #     except Exception as e:
        #         log_exception(e)

        # logging.info(f"Success: {self.wandb_log_data['task_success']}")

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
        self.logger.aggregate_results()
