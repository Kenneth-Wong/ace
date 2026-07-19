import json
import logging
import os
import re
from functools import partial

import numpy as np
from PIL import Image

from src.dev.utils import LLMJsonParser, format_image_content, send_generate_request_ori


json_parser = LLMJsonParser(max_retry=5)


DEFAULT_SUPPRESSIBLE_PLACE_TYPES = {
    "bedroom",
    "bathroom",
    "washroom",
    "toilet room",
    "closet",
    "laundry room",
    "storage room",
    "small office",
}

DEFAULT_PROTECTED_PLACE_TYPES = {
    "living room",
    "dining room",
    "kitchen",
    "hallway",
    "corridor",
    "open area",
    "foyer",
    "unknown",
}


def angle_to_voxel_dir(angle):
    return np.array([-np.sin(angle), np.cos(angle)], dtype=float)


def _inside(mask, point):
    if mask is None or point is None:
        return False
    x, y = int(point[0]), int(point[1])
    return 0 <= x < mask.shape[0] and 0 <= y < mask.shape[1]


def _cfg_get(cfg, key, default):
    if cfg is None:
        return default
    return cfg.get(key, default)


def _project_root():
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _prompt_path(cfg, attr_name, default_filename):
    path = _cfg_get(cfg, attr_name, None)
    if path:
        return path
    return os.path.join(_project_root(), "src", "agent_goat", default_filename)


def _read_prompt(cfg, attr_name, default_filename):
    with open(_prompt_path(cfg, attr_name, default_filename), "r") as f:
        return f.read().strip()


def _parse_json_relaxed(text):
    if text is None:
        raise ValueError("Empty VLM response")

    cleaned = json_parser._clean_text(text)
    json_str = json_parser._extract_json(cleaned)
    json_str = json_parser._light_fix(json_str)
    json_str = re.sub(r"\bTrue\b", "true", json_str)
    json_str = re.sub(r"\bFalse\b", "false", json_str)
    json_str = re.sub(r"\bNone\b", "null", json_str)
    return json.loads(json_str)


def _call_and_parse_json(send_generate_request, messages, task_name, validate_fn=None, fallback_fn=None, max_retry=5):
    last_error = None
    last_output = None
    for attempt in range(max_retry + 1):
        output = send_generate_request(messages, task_name)
        last_output = output
        try:
            data = _parse_json_relaxed(output)
            if validate_fn is not None:
                validate_fn(data)
            return data
        except Exception as e:
            last_error = e
            logging.info(f"{task_name} JSON parse attempt {attempt + 1} failed: {e}")
            if output is not None:
                logging.info(f"Raw output: {output[:500]}")

    if fallback_fn is not None:
        return fallback_fn()
    raise last_error or ValueError(f"{task_name} failed with output: {last_output}")


def _format_image_content(image_or_path):
    if isinstance(image_or_path, str):
        image_or_path = np.asarray(Image.open(image_or_path).convert("RGB"))
    return format_image_content(image_or_path)


def _normalize_evidence_feedback(feedback, min_strength=0.0):
    feedback = feedback or {}
    evidence_type = str(feedback.get("evidence_type", "none")).strip().lower() or "none"
    try:
        evidence_strength = float(np.clip(float(feedback.get("evidence_strength", 0.0)), 0.0, 1.0))
    except Exception:
        evidence_strength = 0.0

    has_evidence = bool(feedback.get("has_evidence", False))
    if evidence_type == "none" or evidence_strength <= min_strength:
        has_evidence = False
        evidence_type = "none"

    return {
        "has_evidence": bool(has_evidence),
        "evidence_type": evidence_type,
        "evidence_strength": float(evidence_strength),
        "reason": str(feedback.get("reason", "")),
    }


def agent_frontier_evidence_feedback(
    subtask_metadata,
    rgb_egocentric_views,
    added_object_classes,
    cfg,
    vlm_cfg,
):
    """
    Judge whether the observations produced after the previous frontier action
    contain useful GOAT target evidence. This is evidence feedback for frontier
    stale/productive memory, not a target selection step.
    """
    sys_prompt = _read_prompt(
        cfg,
        "agent_goat_frontier_evidence_feedback_prompt_path",
        "agent_frontier_evidence_feedback_prompt.txt",
    )
    views = list(rgb_egocentric_views or [])
    added_object_classes = sorted(list(set(str(cls) for cls in (added_object_classes or []))))

    content = [
        {"type": "text", "text": f"Goal instruction: {subtask_metadata['question']}\n"},
        {"type": "text", "text": f"Goal type: {subtask_metadata['task_type']}\n"},
        {"type": "text", "text": f"Target category: {subtask_metadata['class']}\n"},
        {"type": "text", "text": "Newly detected object classes after the previous frontier action:\n"},
        {"type": "text", "text": (", ".join(added_object_classes) if added_object_classes else "None") + "\n"},
    ]

    if subtask_metadata.get("task_type") == "image" and subtask_metadata.get("image") is not None:
        content.append({"type": "text", "text": "Reference image:\n"})
        content.append(_format_image_content(subtask_metadata["image"]))

    content.append({"type": "text", "text": "New observations after the previous frontier action:\n"})
    if not views:
        content.append({"type": "text", "text": "No new observation image is available.\n"})
    for i, view in enumerate(views):
        content.append({"type": "text", "text": f"Observation {i}:\n"})
        content.append(format_image_content(view))

    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": content},
    ]
    send_generate_request = partial(send_generate_request_ori, config=vlm_cfg)

    def validate_feedback(data):
        if not isinstance(data, dict):
            raise ValueError("GOAT frontier evidence feedback must be a JSON object")
        for key in ("has_evidence", "evidence_type", "evidence_strength"):
            if key not in data:
                raise ValueError(f"GOAT frontier evidence feedback missing {key}")

    response = _call_and_parse_json(
        send_generate_request,
        messages,
        "GOAT frontier evidence feedback",
        validate_fn=validate_feedback,
        fallback_fn=lambda: {
            "has_evidence": False,
            "evidence_type": "none",
            "evidence_strength": 0.0,
            "reason": "Fallback after invalid VLM response.",
        },
        max_retry=5,
    )
    return _normalize_evidence_feedback(
        response,
        min_strength=float(_cfg_get(cfg, "evidence_feedback_min_strength", 0.0)),
    )


def _normalize_place_type(place_type):
    if place_type is None:
        return "unknown"
    place_type = str(place_type).strip().lower()
    return place_type if place_type else "unknown"


def frontier_place_cache_key(frontier, pos_bin_vox=5, angle_bin_deg=30):
    """
    Spatial-direction key for a frontier. Frontier IDs can change after split/merge,
    but nearby frontiers pointing in similar directions should share place type memory.
    """
    position = np.asarray(frontier.position[:2], dtype=float)
    orientation = np.asarray(frontier.orientation[:2], dtype=float)
    angle = np.arctan2(orientation[1], orientation[0])

    pos_bin_vox = max(1, int(pos_bin_vox))
    angle_bin = np.deg2rad(max(1.0, float(angle_bin_deg)))

    return (
        int(np.round(position[0] / pos_bin_vox)),
        int(np.round(position[1] / pos_bin_vox)),
        int(np.round(angle / angle_bin)),
    )


def get_cached_frontier_place(frontier_place_cache, frontier, cfg=None, current_step=None):
    key = frontier_place_cache_key(
        frontier,
        pos_bin_vox=int(_cfg_get(cfg, "frontier_place_pos_bin_vox", 5)),
        angle_bin_deg=float(_cfg_get(cfg, "frontier_place_angle_bin_deg", 30)),
    )
    entry = (frontier_place_cache or {}).get(key)
    if entry is None:
        return key, None

    ttl = _cfg_get(cfg, "frontier_place_cache_ttl", None)
    if ttl is not None and current_step is not None:
        last_step = entry.get("last_step", entry.get("created_step", current_step))
        if int(current_step) - int(last_step) > int(ttl):
            return key, None

    return key, entry


def update_frontier_place_cache_from_scores(frontier_place_cache, all_scores, current_step, chosen_id=None):
    if frontier_place_cache is None:
        return frontier_place_cache

    for item in (all_scores or {}).values():
        cache_key = item.get("frontier_place_cache_key")
        if cache_key is None:
            continue
        key = tuple(cache_key)
        entry = frontier_place_cache.get(key)
        if entry is None:
            continue

        rejected = float(item.get("visual_reject_score", 0.0)) > 0.5
        selected = chosen_id is not None and item.get("frontier_id") == chosen_id
        entry["last_step"] = int(current_step)
        entry["last_rejected"] = bool(rejected)
        entry["reject_count"] = int(entry.get("reject_count", 0)) + int(rejected)
        entry["selected_count"] = int(entry.get("selected_count", 0)) + int(selected)
        if selected:
            entry["last_selected_step"] = int(current_step)
        entry["last_seen_ratio"] = float(item.get("visual_seen_ratio", 0.0))
        entry["last_task_cue"] = float(item.get("task_cue", 0.0))
        entry["last_reject_reason"] = item.get("visual_reject_reason", "not_evaluated")

    return frontier_place_cache


def reset_frontier_place_cache_feedback(frontier_place_cache):
    """
    Keep episode-level place classification memory while clearing subtask-level
    target feedback and behavior statistics.
    """
    if frontier_place_cache is None:
        return frontier_place_cache

    task_feedback_fields = [
        "last_rejected",
        "last_selected_step",
        "last_seen_ratio",
        "last_task_cue",
        "last_reject_reason",
        "last_evidence_step",
        "last_evidence_feedback",
        "last_delta_seen_ratio",
        "inherited_from_chosen_id",
        "inherited_from_cache_key",
        "inherited_prev_stale_count",
        "inherited_prev_productive_count",
        "last_successor_reason",
        "last_successor_dist_m",
        "last_successor_forward_m",
        "last_successor_lateral_m",
    ]
    for entry in frontier_place_cache.values():
        for field in task_feedback_fields:
            entry.pop(field, None)
        entry["reject_count"] = 0
        entry["stale_count"] = 0
        entry["productive_count"] = 0
        entry["selected_count"] = 0

    return frontier_place_cache


def _snapshot_step_from_id(snapshot_id):
    if snapshot_id is None:
        return None
    parts = str(snapshot_id).split("-")
    if len(parts) < 2:
        return None
    try:
        return int(parts[1])
    except Exception:
        return None


def _is_recent_snapshot_item(item, min_snapshot_step=None):
    if min_snapshot_step is None:
        return True
    snapshot_id = item.get("snapshot_id")
    if snapshot_id is None and item.get("crop_id") is not None:
        snapshot_id = str(item.get("crop_id")).split("_R")[0]
    step = _snapshot_step_from_id(snapshot_id)
    return step is not None and step >= int(min_snapshot_step)


def snapshot_response_evidence_stats(response_action, min_strength=0.0, min_snapshot_step=None):
    details = (response_action or {}).get("details", {})
    evidence_items = [
        item for item in (details.get("evidence", []) or [])
        if _is_recent_snapshot_item(item, min_snapshot_step=min_snapshot_step)
    ]
    crop_items = [
        item for item in (details.get("crop_verification", []) or [])
        if _is_recent_snapshot_item(item, min_snapshot_step=min_snapshot_step)
    ]

    evidence_region_count = sum(
        1 for item in evidence_items
        if item.get("evidence_region") is not None
    )
    can_answer_count = sum(1 for item in crop_items if bool(item.get("can_answer", False)))

    strengths = []
    for item in crop_items:
        try:
            strengths.append(float(item.get("answer_evidence_strength", 0.0)))
        except Exception:
            strengths.append(0.0)
    max_strength = max(strengths) if strengths else 0.0
    weak_strength_count = sum(1 for strength in strengths if strength > min_strength)

    has_evidence = (
        evidence_region_count > 0
        or weak_strength_count > 0
        or can_answer_count > 0
    )

    return {
        "has_evidence": bool(has_evidence),
        "evidence_region_count": int(evidence_region_count),
        "weak_strength_count": int(weak_strength_count),
        "can_answer_count": int(can_answer_count),
        "max_evidence_strength": float(max_strength),
    }


def _normalize_vector(vec):
    vec = np.asarray(vec, dtype=float)
    norm = np.linalg.norm(vec)
    if norm < 1e-6:
        return None
    return vec / norm


def _frontier_matches_pending_action(frontier, pending_frontier_action, cfg=None, voxel_size=1.0):
    if not pending_frontier_action:
        return False, {
            "successor_reason": "no_pending_frontier",
            "successor_dist_m": None,
            "successor_forward_m": None,
            "successor_lateral_m": None,
        }

    prev_pos = pending_frontier_action.get("frontier_position")
    agent_pos = pending_frontier_action.get("agent_position")
    prev_dir = pending_frontier_action.get("frontier_orientation")
    if prev_pos is None or agent_pos is None:
        return False, {
            "successor_reason": "missing_pending_geometry",
            "successor_dist_m": None,
            "successor_forward_m": None,
            "successor_lateral_m": None,
        }

    cur_pos = np.asarray(frontier.position[:2], dtype=float)
    prev_pos = np.asarray(prev_pos[:2], dtype=float)
    agent_pos = np.asarray(agent_pos[:2], dtype=float)
    prev_dir = _normalize_vector(prev_dir)
    if prev_dir is None:
        prev_dir = _normalize_vector(prev_pos - agent_pos)
    if prev_dir is None:
        return False, {
            "successor_reason": "invalid_pending_direction",
            "successor_dist_m": None,
            "successor_forward_m": None,
            "successor_lateral_m": None,
        }

    voxel_size = float(voxel_size)
    close_dist_m = float(_cfg_get(cfg, "successor_close_dist_m", 1.5))
    tube_width_m = float(_cfg_get(cfg, "successor_tube_width_m", 1.0))
    max_forward_m = float(_cfg_get(cfg, "successor_max_forward_m", 4.0))
    min_forward_m = float(_cfg_get(cfg, "successor_min_forward_m", 0.0))

    dist_m = float(np.linalg.norm(cur_pos - prev_pos) * voxel_size)
    rel = cur_pos - prev_pos
    forward_vox = float(np.dot(rel, prev_dir))
    lateral_vox = float(np.linalg.norm(rel - forward_vox * prev_dir))
    forward_m = forward_vox * voxel_size
    lateral_m = lateral_vox * voxel_size

    if dist_m <= close_dist_m:
        return True, {
            "successor_reason": "near_previous_frontier",
            "successor_dist_m": dist_m,
            "successor_forward_m": forward_m,
            "successor_lateral_m": lateral_m,
        }

    if min_forward_m < forward_m <= max_forward_m and lateral_m <= tube_width_m:
        return True, {
            "successor_reason": "same_forward_direction",
            "successor_dist_m": dist_m,
            "successor_forward_m": forward_m,
            "successor_lateral_m": lateral_m,
        }

    return False, {
        "successor_reason": "not_same_frontier_direction",
        "successor_dist_m": dist_m,
        "successor_forward_m": forward_m,
        "successor_lateral_m": lateral_m,
    }


def update_frontier_stale_from_delta(
    frontier_place_cache,
    frontiers,
    visual_seen_delta,
    evidence_feedback,
    pending_frontier_action=None,
    cfg=None,
    current_step=None,
    voxel_size=1.0,
):
    """
    If the previous frontier action produced no snapshot evidence, current
    frontiers that continue the same frontier direction become stale successors.
    """
    if frontier_place_cache is None:
        return frontier_place_cache, {}

    min_strength = float(_cfg_get(cfg, "evidence_feedback_min_strength", 0.0))
    evidence_stats = _normalize_evidence_feedback(
        evidence_feedback,
        min_strength=min_strength,
    )
    strong_evidence_types = set(
        _cfg_get(
            cfg,
            "strong_evidence_types",
            ["target_object_candidate", "target_category_candidate"],
        )
    )
    weak_evidence_types = set(
        _cfg_get(
            cfg,
            "weak_evidence_types",
            ["goal_context"],
        )
    )
    pending_cache_key = None
    if pending_frontier_action and pending_frontier_action.get("cache_key") is not None:
        pending_cache_key = tuple(pending_frontier_action.get("cache_key"))
    prev_entry = frontier_place_cache.get(pending_cache_key) if pending_cache_key is not None else None
    prev_stale_count = int(
        (prev_entry or {}).get(
            "stale_count",
            (pending_frontier_action or {}).get("stale_count", 0),
        )
    )
    prev_productive_count = int(
        (prev_entry or {}).get(
            "productive_count",
            (pending_frontier_action or {}).get("productive_count", 0),
        )
    )

    feedback = {}
    for frontier in frontiers or []:
        key, entry = get_cached_frontier_place(
            frontier_place_cache,
            frontier,
            cfg=cfg,
            current_step=current_step,
        )
        if entry is None:
            continue
        if not is_suppressible_place(entry.get("place_type", "unknown"), cfg):
            continue

        is_successor, successor_info = _frontier_matches_pending_action(
            frontier,
            pending_frontier_action,
            cfg=cfg,
            voxel_size=voxel_size,
        )
        delta_ratio = frontier_seen_ratio(frontier, visual_seen_delta) if visual_seen_delta is not None else 0.0
        if not is_successor:
            continue

        evidence_type = evidence_stats.get("evidence_type", "none")
        if evidence_stats["has_evidence"] and evidence_type in strong_evidence_types:
            entry["productive_count"] = max(
                int(entry.get("productive_count", 0)),
                prev_productive_count + 1,
            )
            entry["stale_count"] = 0
            entry["last_evidence_step"] = int(current_step) if current_step is not None else entry.get("last_evidence_step")
        elif evidence_stats["has_evidence"] and evidence_type in weak_evidence_types:
            entry["stale_count"] = max(
                int(entry.get("stale_count", 0)),
                prev_stale_count,
            )
            entry["last_evidence_step"] = int(current_step) if current_step is not None else entry.get("last_evidence_step")
        else:
            entry["stale_count"] = max(
                int(entry.get("stale_count", 0)),
                prev_stale_count + 1,
            )

        entry["last_step"] = int(current_step) if current_step is not None else entry.get("last_step", 0)
        entry["last_delta_seen_ratio"] = float(delta_ratio)
        entry["last_evidence_feedback"] = evidence_stats
        entry["inherited_from_chosen_id"] = (pending_frontier_action or {}).get("chosen_id")
        entry["inherited_from_cache_key"] = list(pending_cache_key) if pending_cache_key is not None else None
        entry["inherited_prev_stale_count"] = int(prev_stale_count)
        entry["inherited_prev_productive_count"] = int(prev_productive_count)
        entry["last_successor_reason"] = successor_info["successor_reason"]
        entry["last_successor_dist_m"] = successor_info["successor_dist_m"]
        entry["last_successor_forward_m"] = successor_info["successor_forward_m"]
        entry["last_successor_lateral_m"] = successor_info["successor_lateral_m"]

        feedback[f"F{frontier.frontier_id}"] = {
            "stale_count": int(entry.get("stale_count", 0)),
            "productive_count": int(entry.get("productive_count", 0)),
            "last_delta_seen_ratio": float(delta_ratio),
            "last_evidence_feedback": evidence_stats,
            "inherited_from_chosen_id": (pending_frontier_action or {}).get("chosen_id"),
            "inherited_from_cache_key": list(pending_cache_key) if pending_cache_key is not None else None,
            "inherited_prev_stale_count": int(prev_stale_count),
            "inherited_prev_productive_count": int(prev_productive_count),
            "last_successor_reason": successor_info["successor_reason"],
            "last_successor_dist_m": successor_info["successor_dist_m"],
            "last_successor_forward_m": successor_info["successor_forward_m"],
            "last_successor_lateral_m": successor_info["successor_lateral_m"],
        }

    return frontier_place_cache, feedback


def update_visual_seen_mask(
    visual_seen_mask,
    tsdf_planner,
    pts_voxel,
    angle,
    hfov_deg,
    max_visible_range_m,
    ray_step_vox=1,
    block_mask=None,
):
    """
    Project one egocentric view into a 2D visual coverage mask.
    This deliberately uses a longer visual range than TSDF explored_depth.
    """
    if visual_seen_mask is None:
        visual_seen_mask = np.zeros_like(tsdf_planner.frontier_map, dtype=bool)

    if block_mask is None:
        block_mask = getattr(tsdf_planner, "occupied_map_camera", None)
    if block_mask is None:
        block_mask = getattr(tsdf_planner, "occupied", None)

    origin = np.asarray(pts_voxel[:2], dtype=float)
    max_range_vox = max(1, int(max_visible_range_m / tsdf_planner._voxel_size))
    hfov = np.deg2rad(float(hfov_deg))
    n_rays = max(31, int(float(hfov_deg)) + 1)
    ray_angles = np.linspace(angle - hfov / 2.0, angle + hfov / 2.0, n_rays)
    ray_step_vox = max(1, int(ray_step_vox))

    for ray_angle in ray_angles:
        direction = angle_to_voxel_dir(ray_angle)
        for r in range(1, max_range_vox + 1, ray_step_vox):
            point = np.round(origin + direction * r).astype(int)
            if not _inside(visual_seen_mask, point):
                break
            if block_mask is not None and block_mask[point[0], point[1]]:
                break
            visual_seen_mask[point[0], point[1]] = True

    return visual_seen_mask


def update_visual_seen_mask_from_views(
    visual_seen_mask,
    tsdf_planner,
    view_metas,
    hfov_deg,
    max_visible_range_m,
    ray_step_vox=1,
):
    block_mask = getattr(tsdf_planner, "occupied_map_camera", None)
    if block_mask is None:
        block_mask = getattr(tsdf_planner, "occupied", None)

    for meta in view_metas:
        visual_seen_mask = update_visual_seen_mask(
            visual_seen_mask=visual_seen_mask,
            tsdf_planner=tsdf_planner,
            pts_voxel=np.asarray(meta["pts_voxel"]),
            angle=float(meta["angle"]),
            hfov_deg=hfov_deg,
            max_visible_range_m=max_visible_range_m,
            ray_step_vox=ray_step_vox,
            block_mask=block_mask,
        )
    return visual_seen_mask


def frontier_seen_ratio(frontier, visual_seen_mask):
    if visual_seen_mask is None:
        return 0.0

    position_ratio = 0.0
    position = getattr(frontier, "position", None)
    if position is not None:
        x, y = int(position[0]), int(position[1])
        radius = 3
        x0, x1 = max(0, x - radius), min(visual_seen_mask.shape[0], x + radius + 1)
        y0, y1 = max(0, y - radius), min(visual_seen_mask.shape[1], y + radius + 1)
        local = visual_seen_mask[x0:x1, y0:y1]
        if local.size > 0:
            position_ratio = float(np.mean(local))

    region = getattr(frontier, "region", None)
    if region is not None and np.sum(region) > 0:
        region_ratio = float(np.logical_and(region, visual_seen_mask).sum() / max(region.sum(), 1))
        return max(region_ratio, position_ratio)

    if position is not None:
        return position_ratio

    return 0.0


def frontier_exit_likeness(
    tsdf_planner,
    frontier,
    visual_seen_mask=None,
    lookahead_m=3.0,
    width_m=0.8,
):
    """
    Estimate whether a frontier points to an exit/corridor/open continuation.
    High means keep it even if visually seen; low means likely room-internal residue.
    """
    unexplored = getattr(tsdf_planner, "unexplored", None)
    if unexplored is None:
        return 0.0

    direction = np.asarray(frontier.orientation[:2], dtype=float)
    norm = np.linalg.norm(direction)
    if norm < 1e-6:
        return 0.0
    direction = direction / norm
    normal = np.array([-direction[1], direction[0]], dtype=float)

    start = np.asarray(frontier.position[:2], dtype=float)
    lookahead_vox = max(1, int(lookahead_m / tsdf_planner._voxel_size))
    width_vox = max(1, int(width_m / tsdf_planner._voxel_size))

    samples = 0
    unknown_or_unseen = 0
    consecutive_open_depth = 0
    max_consecutive_open_depth = 0

    for d in range(1, lookahead_vox + 1):
        row_samples = 0
        row_open = 0
        center = start + direction * d
        for w in range(-width_vox, width_vox + 1):
            point = np.round(center + normal * w).astype(int)
            if not _inside(unexplored, point):
                continue
            row_samples += 1
            samples += 1

            is_unexplored = bool(unexplored[point[0], point[1]])
            is_unseen = visual_seen_mask is not None and not bool(visual_seen_mask[point[0], point[1]])
            if is_unexplored or is_unseen:
                row_open += 1
                unknown_or_unseen += 1

        if row_samples > 0 and row_open / row_samples > 0.35:
            consecutive_open_depth += 1
        else:
            max_consecutive_open_depth = max(max_consecutive_open_depth, consecutive_open_depth)
            consecutive_open_depth = 0

    max_consecutive_open_depth = max(max_consecutive_open_depth, consecutive_open_depth)
    if samples == 0:
        return 0.0

    area_score = unknown_or_unseen / samples
    depth_score = max_consecutive_open_depth / lookahead_vox
    return float(np.clip(0.5 * area_score + 0.5 * depth_score, 0.0, 1.0))


def is_suppressible_place(place_type, cfg=None):
    place_type = _normalize_place_type(place_type)
    suppressible_types = set(_cfg_get(cfg, "suppressible_place_types", DEFAULT_SUPPRESSIBLE_PLACE_TYPES))
    protected_types = set(_cfg_get(cfg, "protected_place_types", DEFAULT_PROTECTED_PLACE_TYPES))
    suppressible_types = {_normalize_place_type(t) for t in suppressible_types}
    protected_types = {_normalize_place_type(t) for t in protected_types}

    if place_type in protected_types:
        return False
    return place_type in suppressible_types


def visual_frontier_reject_score(
    tsdf_planner,
    frontier,
    task_cue,
    visual_seen_mask,
    place_type,
    cfg=None,
    stale_count=0,
    productive_count=0,
):
    place_type = _normalize_place_type(place_type)
    if not is_suppressible_place(place_type, cfg):
        return 0.0, {
            "visual_seen_ratio": 0.0,
            "visual_exit_likeness": 0.0,
            "visual_place_type": place_type,
            "visual_reject_reason": "place_not_suppressible",
        }

    seen_ratio = frontier_seen_ratio(frontier, visual_seen_mask)


    task_cue_threshold = float(_cfg_get(cfg, "task_cue_threshold", 0.35))
    seen_ratio_threshold = float(_cfg_get(cfg, "seen_ratio_threshold", 0.50))
    exit_likeness_threshold = float(_cfg_get(cfg, "exit_likeness_threshold", 0.35))
    stale_decay = float(_cfg_get(cfg, "stale_task_cue_decay", 0.35))
    stale_floor = float(_cfg_get(cfg, "stale_task_cue_floor", 0.10))
    stale_count_threshold = int(_cfg_get(cfg, "stale_count_threshold", 1))

    stale_count = max(0, int(stale_count))
    productive_count = max(0, int(productive_count))
    stale_factor = max(stale_floor, 1.0 - stale_decay * stale_count)
    effective_task_cue = float(task_cue) * stale_factor

    reject = (
        stale_count >= stale_count_threshold
        and effective_task_cue < task_cue_threshold
        and seen_ratio >= seen_ratio_threshold
    )

    use_exit_likeness = bool(_cfg_get(cfg, "use_exit_likeness", False))
    if use_exit_likeness:
        exit_likeness = frontier_exit_likeness(
            tsdf_planner=tsdf_planner,
            frontier=frontier,
            visual_seen_mask=visual_seen_mask,
            lookahead_m=float(_cfg_get(cfg, "lookahead_m", 3.0)),
            width_m=float(_cfg_get(cfg, "lookahead_width_m", 0.8)),
        )
        reject = reject and (exit_likeness < exit_likeness_threshold)

    return float(reject), {
        "visual_seen_ratio": float(seen_ratio),
        "visual_exit_likeness": float(exit_likeness) if use_exit_likeness else -1.0,
        "visual_place_type": place_type,
        "visual_effective_task_cue": float(effective_task_cue),
        "visual_stale_count": int(stale_count),
        "visual_productive_count": int(productive_count),
        "visual_reject_reason": "reject_seen_internal_frontier" if reject else "keep",
    }
