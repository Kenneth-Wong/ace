import logging
from collections import OrderedDict

from src.utils.utils import resize_image


def _cfg_get(cfg, key, default):
    if cfg is None:
        return default
    if hasattr(cfg, "get"):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _take_evenly(items, limit):
    if limit <= 0 or not items:
        return []
    if len(items) <= limit:
        return list(items)
    if limit == 1:
        return [items[-1]]
    step = (len(items) - 1) / float(limit - 1)
    return [items[int(round(i * step))] for i in range(limit)]


def _restore_main_view_order(items):
    if len(items) < 3:
        return list(items)
    ordered = list(items)
    main_view = ordered.pop(-1)
    ordered.insert(len(ordered) // 2, main_view)
    return ordered


def _take_start_ring_centered(items, limit):
    ordered = _restore_main_view_order(items)
    if limit <= 0 or not ordered:
        return []
    if len(ordered) <= limit:
        return ordered

    main_idx = len(ordered) // 2
    selected = {main_idx}
    radius = 1
    while len(selected) < limit:
        left = main_idx - radius
        right = main_idx + radius
        pair = []
        if left >= 0:
            pair.append(left)
        if right < len(ordered):
            pair.append(right)
        if not pair:
            break
        if len(selected) + len(pair) > limit:
            break
        selected.update(pair)
        radius += 1
    return [ordered[idx] for idx in sorted(selected)]


class HistoricalVisualMemory:
    """Lightweight index over ordinary egocentric observations for fallback VP recall."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.max_images = int(_cfg_get(cfg, "goat_history_vp_max_images", 10))
        self.episode_start_images = int(_cfg_get(cfg, "goat_history_vp_episode_start_images", 5))
        self.subtask_start_images = int(_cfg_get(cfg, "goat_history_vp_subtask_start_images", 3))
        self.recent_steps = int(_cfg_get(cfg, "goat_history_vp_recent_steps", 2))
        self.recent_images_per_step = int(_cfg_get(cfg, "goat_history_vp_recent_images_per_step", 1))
        self.reset_episode()

    def reset_episode(self):
        self.items = OrderedDict()
        self.episode_start_ids = []
        self.subtask_start_ids = []
        self.step_to_ids = OrderedDict()

    def reset_subtask(self):
        self.subtask_start_ids = []

    def record_step(
            self,
            step_visual_views,
            scene,
            global_step,
            subtask_step,
            is_episode_start=False,
            is_subtask_start=False,
    ):
        if not step_visual_views:
            return
        step_key = int(global_step)
        self.step_to_ids.setdefault(step_key, [])
        for meta in step_visual_views:
            image_id = meta.get("obs_file_name")
            if image_id is None or image_id not in scene.all_observations:
                continue
            if image_id not in self.items:
                self.items[image_id] = {
                    "image_id": image_id,
                    "global_step": int(global_step),
                    "subtask_step": int(subtask_step),
                    "view_idx": int(meta.get("view_idx", -1)),
                    "angle": meta.get("angle"),
                    "pts_voxel": meta.get("pts_voxel"),
                    "sources": set(),
                }
            if image_id not in self.step_to_ids[step_key]:
                self.step_to_ids[step_key].append(image_id)
            if is_episode_start and image_id not in self.episode_start_ids:
                self.episode_start_ids.append(image_id)
                self.items[image_id]["sources"].add("episode_start")
            if is_subtask_start and image_id not in self.subtask_start_ids:
                self.subtask_start_ids.append(image_id)
                self.items[image_id]["sources"].add("subtask_start")
            self.items[image_id]["sources"].add("recent")

    def _recent_ids(self):
        ids = []
        if self.recent_steps <= 0 or self.recent_images_per_step <= 0:
            return ids
        for _, step_ids in list(self.step_to_ids.items())[-self.recent_steps:]:
            ids.extend(_take_evenly(step_ids, self.recent_images_per_step))
        return ids

    def build_recall_image_items(self, scene, sim_cfg, current_image_ids=None):
        current_image_ids = set(current_image_ids or [])
        ordered_ids = []
        ordered_ids.extend(_take_start_ring_centered(self.episode_start_ids, self.episode_start_images))
        ordered_ids.extend(_take_start_ring_centered(self.subtask_start_ids, self.subtask_start_images))
        ordered_ids.extend(self._recent_ids())

        deduped = []
        seen = set()
        for image_id in ordered_ids:
            if image_id in seen or image_id in current_image_ids:
                continue
            if image_id not in scene.all_observations:
                continue
            seen.add(image_id)
            deduped.append(image_id)
            if len(deduped) >= self.max_images:
                break

        image_items = []
        for image_id in deduped:
            meta = self.items.get(image_id, {})
            image_items.append(
                {
                    "image_id": image_id,
                    "image": resize_image(
                        scene.all_observations[image_id],
                        sim_cfg.prompt_h,
                        sim_cfg.prompt_w,
                    ),
                    "source": sorted(meta.get("sources", [])),
                    "global_step": meta.get("global_step"),
                    "subtask_step": meta.get("subtask_step"),
                    "view_idx": meta.get("view_idx"),
                }
            )
        logging.info(
            "Historical VP recall image ids: "
            f"{[(item['image_id'], item.get('source')) for item in image_items]}"
        )
        return image_items
