import json
import logging
import os
import random
import re
from functools import partial
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image, ImageDraw

from src.PCM_tsdf import SnapShot
from src.utils.habitat import pos_habitat_to_normal
from src.dev.utils import LLMJsonParser, format_image_content, send_generate_request_ori
from src.dev_goat.penalty_utils import compute_frontier_behavior_penalties
from src.dev_goat.visual_frontier_memory import get_cached_frontier_place, visual_frontier_reject_score
from src.utils.utils import resize_image


json_parser = LLMJsonParser(max_retry=5)


def _project_root():
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _prompt_path(cfg, attr_name, default_filename):
    path = getattr(cfg, attr_name, None)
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


def _snapshot_stable_id(rgb_id):
    return "S-{}-{}-{}".format(rgb_id.split("-")[0], rgb_id.split("-")[1], rgb_id.split("_")[1][:-4])


def _cfg_get(cfg, key, default):
    try:
        return cfg.get(key, default)
    except Exception:
        return getattr(cfg, key, default)


def _normalize_text(value):
    return re.sub(r"\s+", " ", str(value).lower().replace("_", " ").replace("-", " ")).strip()


def _class_match_score(class_name, target_category):
    cls = _normalize_text(class_name)
    target = _normalize_text(target_category)
    if not cls or not target:
        return 0.0
    if cls == target:
        return 1.0
    if target in cls or cls in target:
        return 0.85

    cls_tokens = set(cls.split())
    target_tokens = set(target.split())
    overlap = cls_tokens & target_tokens
    if not overlap:
        return 0.0
    return 0.50 + 0.30 * len(overlap) / max(1, len(target_tokens))


def _selected_bbox_indices(snapshot, cfg):
    if snapshot.visual_prompt is None or len(snapshot.visual_prompt) == 0:
        return []

    if getattr(cfg, "use_full_obj_list", False):
        return [
            idx
            for idx in range(len(snapshot.visual_prompt))
            if snapshot.visual_prompt[idx].data["obj_id"][0] in snapshot.full_obj_list.keys()
        ]

    return [
        idx
        for idx in range(len(snapshot.visual_prompt))
        if snapshot.visual_prompt[idx].data["obj_id"][0] in snapshot.cluster
    ]


def _crop_object(image, bbox):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox.astype(int).tolist()
    x1 = max(0, min(w, x1))
    x2 = max(0, min(w, x2))
    y1 = max(0, min(h, y1))
    y2 = max(0, min(h, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return image[y1:y2, x1:x2]


def _format_image_content(image_or_path):
    if isinstance(image_or_path, str):
        image_or_path = np.asarray(Image.open(image_or_path).convert("RGB"))
    return format_image_content(image_or_path)


def _prepare_candidate_snapshots(scene, cfg, allowed_object_ids=None):
    allowed_object_ids = set(allowed_object_ids) if allowed_object_ids is not None else None
    object_id_to_name = {
        int(obj_id): obj["class_name"] for obj_id, obj in scene.objects.items()
    }

    candidates = []
    for snapshot_index, (rgb_id, snapshot) in enumerate(scene.snapshots.items()):
        if rgb_id not in scene.all_observations:
            continue

        full_image = resize_image(scene.all_observations[rgb_id], cfg.prompt_h, cfg.prompt_w)
        selected_bbox_idx = _selected_bbox_indices(snapshot, cfg)
        if not selected_bbox_idx:
            continue

        selected_bbox = snapshot.visual_prompt[selected_bbox_idx].xyxy.copy()
        selected_obj_ids = [
            int(snapshot.visual_prompt[idx].data["obj_id"][0]) for idx in selected_bbox_idx
        ]

        h, w = scene.all_observations[rgb_id].shape[:2]
        if h > 0 and w > 0:
            scale_h, scale_w = cfg.prompt_h / h, cfg.prompt_w / w
            selected_bbox[:, 0] *= scale_w
            selected_bbox[:, 2] *= scale_w
            selected_bbox[:, 1] *= scale_h
            selected_bbox[:, 3] *= scale_h

        objects = []
        for obj_id, bbox in zip(selected_obj_ids, selected_bbox):
            if allowed_object_ids is not None and obj_id not in allowed_object_ids:
                continue
            if obj_id not in object_id_to_name:
                continue
            crop = _crop_object(full_image, bbox)
            if crop is None or crop.size == 0:
                continue
            objects.append(
                {
                    "object_id": obj_id,
                    "detected_class": object_id_to_name[obj_id],
                    "crop": crop,
                }
            )

        if not objects:
            continue
        candidates.append(
            {
                "snapshot_index": snapshot_index,
                "label": (snapshot_index),
                "snapshot_id": _snapshot_stable_id(rgb_id),
                "rgb_id": rgb_id,
                "snapshot": snapshot,
                "full_image": full_image,
                "objects": objects,
            }
        )

    return candidates


def _cap_candidate_snapshots(
        candidate_snapshots,
        scene,
        max_total_objects,
        max_objects_per_snapshot,
        selected_classes=None,
):
    selected_class_set = set(selected_classes) if selected_classes is not None else None
    capped = []
    total_objects = 0

    for item in candidate_snapshots:
        if total_objects >= max_total_objects:
            break

        objects = []
        for obj in item["objects"]:
            if selected_class_set is not None and obj["detected_class"] not in selected_class_set:
                continue
            obj_id = int(obj["object_id"])
            objects.append(
                {
                    **obj,
                    "object_conf": float(scene.objects.get(obj_id, {}).get("conf", 0.0)),
                }
            )

        objects = sorted(
            objects,
            key=lambda obj: obj.get("object_conf", 0.0),
            reverse=True,
        )[:max_objects_per_snapshot]
        if not objects:
            continue

        remaining = max_total_objects - total_objects
        objects = objects[:remaining]
        capped.append({**item, "objects": objects})
        total_objects += len(objects)

    return capped



def _build_object_candidate_filter_messages(subtask_metadata, class_list, sys_prompt):
    content = [
        {"type": "text", "text": f"Goal instruction: {subtask_metadata['question']}\n"},
        {"type": "text", "text": f"Goal type: {subtask_metadata['task_type']}\n"},
        {"type": "text", "text": f"Target category: {subtask_metadata['class']}\n"},
    ]
    if subtask_metadata.get("task_type") == "image" and subtask_metadata.get("image") is not None:
        content.append({"type": "text", "text": "Reference image for the image-goal target:\n"})
        content.append(_format_image_content(subtask_metadata["image"]))
    content.append({"type": "text", "text": "Detected object classes. Choose only from this list:\n"})
    if not class_list:
        content.append({"type": "text", "text": "No detected class is available.\n"})
    else:
        content.append({"type": "text", "text": "\n".join(class_list) + "\n"})

    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": content},
    ]


def _normalize_candidate_filter_response(response, seen_classes):
    entries = response.get("classes", response) if isinstance(response, dict) else response
    if not isinstance(entries, list):
        entries = []

    seen_class_set = set(seen_classes)
    selected = []
    for entry in entries:
        cls = str(entry).strip()
        if cls in seen_class_set and cls not in selected:
            selected.append(cls)
    return selected


def _candidate_filter_details(candidate_snapshots, filtered, selected_classes, mode, extra=None):
    details = {
        "mode": mode,
        "raw_candidate_snapshot_count": len(candidate_snapshots),
        "raw_candidate_object_count": sum(len(item["objects"]) for item in candidate_snapshots),
        "candidate_snapshot_count": len(filtered),
        "candidate_object_count": sum(len(item["objects"]) for item in filtered),
        "selected_classes": list(selected_classes),
    }
    if extra:
        details.update(extra)
    return details


def _summarize_candidate_snapshot_classes(candidate_snapshots):
    summary = []
    for item in candidate_snapshots:
        classes = sorted(
            {
                str(obj.get("detected_class", "")).strip()
                for obj in item.get("objects", [])
                if str(obj.get("detected_class", "")).strip()
            }
        )
        summary.append(
            {
                "snapshot_id": item.get("snapshot_id"),
                "rgb_id": item.get("rgb_id"),
                "classes": classes,
                "object_count": len(item.get("objects", [])),
            }
        )
    return summary


def _snapshot_step_from_rgb_id(rgb_id):
    try:
        return int(str(rgb_id).split("-")[0])
    except Exception:
        return -1


def _add_candidate_snapshot_fallbacks(filtered, candidate_snapshots, cfg):
    keep_latest = bool(_cfg_get(cfg, "goat_candidate_filter_keep_latest_snapshots", True))
    if not keep_latest:
        return filtered, []

    selected_ids = {item["snapshot_id"] for item in filtered}
    fallback = []

    def add_item(item, reason):
        if item["snapshot_id"] in selected_ids:
            return
        selected_ids.add(item["snapshot_id"])
        fallback.append({**item, "filter_fallback_reason": reason})

    max_step = max((_snapshot_step_from_rgb_id(item.get("rgb_id", "")) for item in candidate_snapshots), default=-1)
    latest_items = [
        item for item in candidate_snapshots
        if _snapshot_step_from_rgb_id(item.get("rgb_id", "")) == max_step
    ]
    latest_items = sorted(latest_items, key=lambda item: item.get("rgb_id", ""))
    for item in latest_items:
        add_item(item, "latest_step")

    return fallback + filtered, fallback


def _filter_candidate_snapshots(candidate_snapshots, subtask_metadata, scene, cfg, vlm_cfg):
    max_total_objects = int(_cfg_get(cfg, "goat_candidate_max_objects", 32))
    max_objects_per_snapshot = int(_cfg_get(cfg, "goat_candidate_max_objects_per_snapshot", 8))
    top_k_classes = int(_cfg_get(cfg, "top_k_categories", _cfg_get(cfg, "goat_candidate_filter_top_k_classes", 10)))
    seen_classes = sorted(
        {
            str(obj["detected_class"]).strip()
            for item in candidate_snapshots
            for obj in item["objects"]
            if str(obj.get("detected_class", "")).strip()
        }
    )
    logging.info(
        "GOAT candidate filter input snapshots/classes: "
        f"{json.dumps(_summarize_candidate_snapshot_classes(candidate_snapshots), ensure_ascii=False)}"
    )

    if not candidate_snapshots:
        return [], _candidate_filter_details(
            candidate_snapshots,
            [],
            [],
            mode="vlm_text_filter",
            extra={
                "raw_response": None,
                "max_total_objects": max_total_objects,
                "max_objects_per_snapshot": max_objects_per_snapshot,
                "top_k_classes": top_k_classes,
            },
        )

    prompt = _read_prompt(
        cfg,
        "agent_goat_object_candidate_filter_prompt_path",
        "agent_object_candidate_filter_prompt.txt",
    )
    messages = _build_object_candidate_filter_messages(
        subtask_metadata,
        seen_classes,
        prompt,
    )
    send_generate_request = partial(send_generate_request_ori, config=vlm_cfg)

    def validate_filter(data):
        entries = data.get("classes") if isinstance(data, dict) else data
        if not isinstance(entries, list):
            raise ValueError("GOAT object candidate filter response must contain a classes list")

    response = _call_and_parse_json(
        send_generate_request,
        messages,
        "GOAT object candidate text filter",
        validate_fn=validate_filter,
        fallback_fn=lambda: {"classes": []},
        max_retry=3,
    )
    selected_classes = _normalize_candidate_filter_response(response, seen_classes)
    target_like_classes = [
        cls
        for cls in seen_classes
        if _class_match_score(cls, subtask_metadata.get("class", "")) > 0.0
    ]
    for cls in target_like_classes:
        if cls not in selected_classes:
            selected_classes.append(cls)
    selected_classes = selected_classes[:top_k_classes]

    if not selected_classes:
        candidate_with_fallbacks, fallback_items = _add_candidate_snapshot_fallbacks(
            [],
            candidate_snapshots,
            cfg,
        )
        capped = _cap_candidate_snapshots(
            candidate_with_fallbacks,
            scene,
            max_total_objects=max_total_objects,
            max_objects_per_snapshot=max_objects_per_snapshot,
        )
        logging.info(
            "GOAT candidate filter output snapshots/classes: "
            f"mode=budget_fallback, selected_classes=[], "
            f"fallback_snapshots={json.dumps(_summarize_candidate_snapshot_classes(fallback_items), ensure_ascii=False)}, "
            f"snapshots={json.dumps(_summarize_candidate_snapshot_classes(capped), ensure_ascii=False)}"
        )
        return capped, _candidate_filter_details(
            candidate_snapshots,
            capped,
            [],
            mode="budget_fallback",
            extra={
                "raw_response": response,
                "seen_classes": seen_classes,
                "max_total_objects": max_total_objects,
                "max_objects_per_snapshot": max_objects_per_snapshot,
                "top_k_classes": top_k_classes,
                "fallback_snapshots": _summarize_candidate_snapshot_classes(fallback_items),
            },
        )

    filtered_by_class = [
        item for item in candidate_snapshots
        if any(obj["detected_class"] in selected_classes for obj in item["objects"])
    ]
    candidate_with_fallbacks, fallback_items = _add_candidate_snapshot_fallbacks(
        filtered_by_class,
        candidate_snapshots,
        cfg,
    )
    capped = _cap_candidate_snapshots(
        candidate_with_fallbacks,
        scene,
        max_total_objects=max_total_objects,
        max_objects_per_snapshot=max_objects_per_snapshot,
    )
    logging.info(
        "GOAT candidate filter output snapshots/classes: "
        f"mode=vlm_text_filter, selected_classes={selected_classes}, "
        f"fallback_snapshots={json.dumps(_summarize_candidate_snapshot_classes(fallback_items), ensure_ascii=False)}, "
        f"snapshots={json.dumps(_summarize_candidate_snapshot_classes(capped), ensure_ascii=False)}"
    )

    return capped, _candidate_filter_details(
        candidate_snapshots,
        capped,
        selected_classes,
        mode="vlm_text_filter",
        extra={
            "raw_response": response,
            "seen_classes": seen_classes,
            "max_total_objects": max_total_objects,
            "max_objects_per_snapshot": max_objects_per_snapshot,
            "top_k_classes": top_k_classes,
            "fallback_snapshots": _summarize_candidate_snapshot_classes(fallback_items),
        },
    )


def _build_object_candidate_messages(subtask_metadata, candidate_snapshots, sys_prompt):
    content = [
        {"type": "text", "text": f"Goal instruction: {subtask_metadata['question']}\n"},
        {"type": "text", "text": f"Goal type: {subtask_metadata['task_type']}\n"},
        {"type": "text", "text": f"Target category: {subtask_metadata['class']}\n"},
    ]

    if subtask_metadata.get("task_type") == "image" and subtask_metadata.get("image") is not None:
        content.append({"type": "text", "text": "Reference image:\n"})
        content.append(_format_image_content(subtask_metadata["image"]))

    content.append({"type": "text", "text": "Candidate Snapshots and detected objects:\n"})
    if not candidate_snapshots:
        content.append({"type": "text", "text": "No candidate Snapshot is available.\n"})
    for item in candidate_snapshots:
        content.append(
            {
                "type": "text",
                "text": (
                    f"Snapshot id: {item['snapshot_id']}\n"
                ),
            }
        )
        content.append(format_image_content(item["full_image"]))
        for obj in item["objects"]:
            content.append(
                {
                    "type": "text",
                    "text": (
                        f"Candidate object_id: {obj['object_id']}\n"
                        f"Detected class: {obj['detected_class']}\n"
                        f"Object crop:\n"
                    ),
                }
            )
            content.append(format_image_content(obj["crop"]))

    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": content},
    ]


def _normalize_selection_candidates(response, candidate_snapshots, max_candidates=10):
    snapshot_by_id = {item["snapshot_id"]: item for item in candidate_snapshots}
    object_ids_by_snapshot_id = {
        item["snapshot_id"]: {obj["object_id"] for obj in item["objects"]}
        for item in candidate_snapshots
    }

    entries = response.get("candidates") if isinstance(response, dict) else None
    if entries is None and isinstance(response, dict):
        entries = [{"snapshot_id": response.get("snapshot_id"), "object_id": response.get("object_id")}]
    if not isinstance(entries, list):
        return []

    candidates = []
    seen = set()
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        snapshot_id = entry.get("snapshot_id")
        object_id = entry.get("object_id")
        if snapshot_id is None or object_id is None:
            continue

        snapshot_id = str(snapshot_id).strip()
        try:
            object_id = int(object_id)
        except Exception:
            continue

        if snapshot_id not in snapshot_by_id:
            continue
        if object_id not in object_ids_by_snapshot_id[snapshot_id]:
            logging.info(
                f"GOAT object candidate selection rejected invalid pair: "
                f"snapshot_id={snapshot_id}, object_id={object_id}"
            )
            continue
        key = (snapshot_id, object_id)
        if key in seen:
            continue
        seen.add(key)
        candidates.append(
            {
                "snapshot": snapshot_by_id[snapshot_id],
                "object_id": object_id,
                "confidence": float(np.clip(entry.get("confidence", 1.0) or 0.0, 0.0, 1.0)),
                "reason": entry.get("reason", ""),
            }
        )
        if len(candidates) >= max_candidates:
            break

    return candidates


def _normalize_selection_response(response, candidate_snapshots):
    candidates = _normalize_selection_candidates(response, candidate_snapshots, max_candidates=1)
    return candidates[0] if candidates else None


def _null_result(details):
    return {
        "decision": "null",
        "max_point_choice": None,
        "snapshot_id": None,
        "object_id": None,
        "reason": None,
        "details": details,
    }


def make_object_snapshot(scene, object_id, image=None):
    object_id = int(object_id)
    if object_id not in scene.objects:
        return None

    obj = scene.objects[object_id]
    return SnapShot(
        image=image if image is not None else obj.get("image", ""),
        color=(random.random(), random.random(), random.random()),
        obs_point=np.empty(3),
        full_obj_list={object_id: float(obj.get("conf", 0.0))},
        cluster=[object_id],
    )


def _object_center(scene, object_id):
    obj = scene.objects.get(int(object_id))
    if obj is None or obj.get("bbox") is None:
        return None
    return np.asarray(obj["bbox"].center).astype(float)


def object_distance_to_agent(pts, scene, object_id):
    obj = scene.objects.get(int(object_id))
    if obj is None:
        return None

    pts_xz = np.asarray(pts).astype(float)[[0, 2]]
    pcd = obj.get("pcd")
    try:
        pcd_points = np.asarray(pcd.points)
        if pcd_points.size > 0:
            return float(np.min(np.linalg.norm(pcd_points[:, [0, 2]] - pts_xz[None, :], axis=1)))
    except Exception:
        pass

    center = _object_center(scene, object_id)
    if center is None:
        return None
    return float(np.linalg.norm(center[[0, 2]] - pts_xz))


def _local_candidate_object_ids(scene, locked_object_id, pts=None, cfg=None):
    locked_object_id = int(locked_object_id)
    if locked_object_id not in scene.objects:
        return []

    local_radius_m = float(_cfg_get(cfg, "goat_local_verify_radius_m", 2.0)) if cfg is not None else 2.0
    max_objects = int(_cfg_get(cfg, "goat_local_verify_max_objects", 20)) if cfg is not None else 20
    locked_center = _object_center(scene, locked_object_id)
    agent_xz = np.asarray(pts).astype(float)[[0, 2]] if pts is not None else None

    scored = []
    for obj_id in scene.objects.keys():
        center = _object_center(scene, obj_id)
        if center is None:
            continue
        distances = []
        if locked_center is not None:
            distances.append(float(np.linalg.norm(center[[0, 2]] - locked_center[[0, 2]])))
        if agent_xz is not None:
            distances.append(float(np.linalg.norm(center[[0, 2]] - agent_xz)))
        local_dist = min(distances) if distances else 0.0
        if int(obj_id) == locked_object_id or local_dist <= local_radius_m:
            scored.append((local_dist, int(obj_id)))

    scored = sorted(scored, key=lambda item: (item[0], item[1]))[:max_objects]
    ids = [obj_id for _, obj_id in scored]
    if locked_object_id not in ids:
        ids.insert(0, locked_object_id)
    return ids


def _candidate_has_object(candidate_snapshots, object_id):
    object_id = int(object_id)
    for item in candidate_snapshots:
        for obj in item["objects"]:
            if int(obj["object_id"]) == object_id:
                return True
    return False


def _score_candidate_navigation_distance(candidate, scene, tsdf_planner=None, pts=None):
    object_id = int(candidate["object_id"])
    center = _object_center(scene, object_id)
    if center is None:
        return float("inf"), False

    if tsdf_planner is None or pts is None or getattr(scene, "pathfinder", None) is None:
        pts_xz = np.asarray(pts).astype(float)[[0, 2]] if pts is not None else np.zeros(2)
        return float(np.linalg.norm(center[[0, 2]] - pts_xz)), False

    try:
        cur_normal = pos_habitat_to_normal(np.asarray(pts, dtype=float))
        cur_voxel = tsdf_planner.normal2voxel(cur_normal)[:2]
        obj_voxel = tsdf_planner.habitat2voxel(center)[:2]
        dist, path = tsdf_planner.get_distance(
            cur_voxel,
            obj_voxel,
            height=cur_normal[2],
            pathfinder=scene.pathfinder,
            input_voxel=True,
        )
        return float(dist), path is not None
    except Exception as e:
        logging.info(f"GOAT candidate path distance failed for object {object_id}: {e}")
        pts_xz = np.asarray(pts).astype(float)[[0, 2]] if pts is not None else np.zeros(2)
        return float(np.linalg.norm(center[[0, 2]] - pts_xz)), False


def _choose_object_candidate(candidates, subtask_metadata, scene, tsdf_planner=None, pts=None):
    if not candidates:
        return None, []
    if subtask_metadata.get("task_type") != "object":
        return candidates[0], []

    scored = []
    for candidate in candidates:
        distance, path_found = _score_candidate_navigation_distance(
            candidate,
            scene,
            tsdf_planner=tsdf_planner,
            pts=pts,
        )
        item = {
            "snapshot_id": candidate["snapshot"]["snapshot_id"],
            "object_id": int(candidate["object_id"]),
            "path_distance": float(distance),
            "path_found": bool(path_found),
            "confidence": float(candidate.get("confidence", 1.0)),
            "reason": candidate.get("reason", ""),
        }
        scored.append(item)

    best_idx = min(
        range(len(scored)),
        key=lambda i: (
            not scored[i]["path_found"],
            scored[i]["path_distance"],
            -scored[i]["confidence"],
            scored[i]["object_id"],
        ),
    )
    return candidates[best_idx], scored


def agent_object_candidate_select(
        subtask_metadata: Dict[str, Any],
        scene,
        cfg,
        vlm_cfg,
        tsdf_planner=None,
        pts=None,
) -> Dict[str, Any]:
    """
    Object-level snapshot evidence verification for GOAT.

    Returns:
    - decision == "snapshot": selected Snapshot navigation target with one object id.
    - decision == "null": no reliable snapshot/object candidate from current memory.
    """
    send_generate_request = partial(send_generate_request_ori, config=vlm_cfg)
    all_candidate_snapshots = _prepare_candidate_snapshots(scene, cfg)
    candidate_snapshots, filter_details = _filter_candidate_snapshots(
        all_candidate_snapshots,
        subtask_metadata,
        scene,
        cfg,
        vlm_cfg,
    )
    details = {
        "raw_candidate_snapshot_count": len(all_candidate_snapshots),
        "raw_candidate_object_count": sum(len(item["objects"]) for item in all_candidate_snapshots),
        "candidate_snapshot_count": len(candidate_snapshots),
        "candidate_object_count": sum(len(item["objects"]) for item in candidate_snapshots),
        "filter": filter_details,
        "raw_response": None,
    }
    if not all_candidate_snapshots:
        return _null_result(details)
    if not candidate_snapshots:
        return _null_result(details)

    prompt = _read_prompt(
        cfg,
        "agent_goat_object_candidate_select_prompt_path",
        "agent_object_candidate_select_prompt.txt",
    )
    messages = _build_object_candidate_messages(subtask_metadata, candidate_snapshots, prompt)

    def validate_selection(data):
        if not isinstance(data, dict):
            raise ValueError("Object candidate response must be a JSON object")
        if "candidates" not in data and ("snapshot_id" not in data or "object_id" not in data):
            raise ValueError("Object candidate response must contain candidates or snapshot_id/object_id")

    response = _call_and_parse_json(
        send_generate_request,
        messages,
        "GOAT object candidate selection",
        validate_fn=validate_selection,
        fallback_fn=lambda: {"candidates": []},
        max_retry=5,
    )
    details["raw_response"] = response
    max_candidates = 10 if subtask_metadata.get("task_type") == "object" else 1
    candidates = _normalize_selection_candidates(
        response,
        candidate_snapshots,
        max_candidates=max_candidates,
    )
    if subtask_metadata.get("task_type") != "object":
        candidates = candidates[:1]
    selection, scored_candidates = _choose_object_candidate(
        candidates,
        subtask_metadata,
        scene,
        tsdf_planner=tsdf_planner,
        pts=pts,
    )
    details["normalized_candidates"] = [
        {
            "snapshot_id": item["snapshot"]["snapshot_id"],
            "object_id": int(item["object_id"]),
            "confidence": float(item.get("confidence", 1.0)),
            "reason": item.get("reason", ""),
        }
        for item in candidates
    ]
    details["scored_candidates"] = scored_candidates
    if selection is None:
        return _null_result(details)

    selected_snapshot = selection["snapshot"]["snapshot"]
    selected_object_id = selection["object_id"]
    max_point_choice = SnapShot(
        image=selected_snapshot.image,
        color=(random.random(), random.random(), random.random()),
        obs_point=np.empty(3),
        full_obj_list={selected_object_id: scene.objects[selected_object_id]["conf"]},
        cluster=[selected_object_id],
    )

    return {
        "decision": "snapshot",
        "max_point_choice": max_point_choice,
        "snapshot_id": selection["snapshot"]["snapshot_id"],
        "snapshot_image": selected_snapshot.image,
        "object_id": selected_object_id,
        "reason": (
            "GOAT object candidate selected from snapshot memory"
            + (" by nearest path among object-task candidates" if subtask_metadata.get("task_type") == "object" else "")
        ),
        "details": details,
    }


def _build_image_items_content(subtask_metadata, image_items, title):
    content = [
        {"type": "text", "text": f"Goal instruction: {subtask_metadata['question']}\n"},
        {"type": "text", "text": f"Goal type: {subtask_metadata['task_type']}\n"},
        {"type": "text", "text": f"Target category: {subtask_metadata['class']}\n"},
    ]
    if subtask_metadata.get("task_type") == "image" and subtask_metadata.get("image") is not None:
        content.append({"type": "text", "text": "Reference image:\n"})
        content.append(_format_image_content(subtask_metadata["image"]))
    content.append({"type": "text", "text": f"{title}:\n"})
    for item in image_items:
        content.append({"type": "text", "text": f"Image id: {item['image_id']}\n"})
        content.append(format_image_content(item["image"]))
    return content


def _draw_point_crop(image, point, crop_ratio=0.45):
    image = np.asarray(image)
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    pil = Image.fromarray(image[:, :, :3]).convert("RGB")
    w, h = pil.size
    x = int(round(float(np.clip(point[0], 0.0, 1.0)) * (w - 1)))
    y = int(round(float(np.clip(point[1], 0.0, 1.0)) * (h - 1)))

    crop_size = int(round(min(w, h) * float(crop_ratio)))
    crop_size = max(96, min(crop_size, min(w, h)))
    half = crop_size // 2
    left = max(0, min(w - crop_size, x - half))
    top = max(0, min(h - crop_size, y - half))
    crop = pil.crop((left, top, left + crop_size, top + crop_size))

    draw = ImageDraw.Draw(crop)
    cx = x - left
    cy = y - top
    radius = max(6, crop_size // 28)
    draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), outline=(255, 64, 0), width=max(3, radius // 3))
    draw.line((cx - 2 * radius, cy, cx + 2 * radius, cy), fill=(255, 64, 0), width=max(2, radius // 4))
    draw.line((cx, cy - 2 * radius, cx, cy + 2 * radius), fill=(255, 64, 0), width=max(2, radius // 4))
    return np.asarray(crop)


def _build_visual_point_arbitration_messages(subtask_metadata, candidates, sys_prompt):
    content = [
        {"type": "text", "text": f"Goal instruction: {subtask_metadata['question']}\n"},
        {"type": "text", "text": f"Goal type: {subtask_metadata['task_type']}\n"},
        {"type": "text", "text": f"Target category: {subtask_metadata['class']}\n"},
    ]
    if subtask_metadata.get("task_type") == "image" and subtask_metadata.get("image") is not None:
        content.append({"type": "text", "text": "Reference image:\n"})
        content.append(_format_image_content(subtask_metadata["image"]))

    content.append({"type": "text", "text": "Visual point candidates. The orange cross marks the candidate point.\n"})
    for candidate in candidates:
        content.append(
            {
                "type": "text",
                "text": (
                    f"Candidate id: {candidate['candidate_id']}\n"
                    f"Source: {candidate.get('source', '')}\n"
                    f"Image id: {candidate.get('image_id', '')}\n"
                    f"Point: {candidate.get('point')}\n"
                    f"Candidate confidence: {candidate.get('confidence', 0.0)}\n"
                    f"Candidate reason: {candidate.get('reason', '')}\n"
                    "Point crop:\n"
                ),
            }
        )
        content.append(format_image_content(_draw_point_crop(candidate["image"], candidate["point"])))

    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": content},
    ]


def agent_visual_point_arbitrate(
        subtask_metadata: Dict[str, Any],
        candidates: List[Dict[str, Any]],
        cfg,
        vlm_cfg,
) -> Dict[str, Any]:
    valid_ids = {str(candidate.get("candidate_id")) for candidate in candidates}
    if len(valid_ids) < 2:
        return {
            "decision": "drop",
            "candidate_id": None,
            "reason": "Need at least two visual point candidates for arbitration.",
            "raw_response": None,
        }

    prompt = _read_prompt(
        cfg,
        "agent_goat_visual_point_arbitration_prompt_path",
        "agent_visual_point_arbitration_prompt.txt",
    )
    messages = _build_visual_point_arbitration_messages(subtask_metadata, candidates, prompt)

    def validate_response(data):
        if not isinstance(data, dict):
            raise ValueError("Visual point arbitration response must be a JSON object")
        if data.get("decision") not in {"choose", "drop"}:
            raise ValueError("Visual point arbitration decision must be choose or drop")
        if data.get("decision") == "choose" and data.get("candidate_id") not in valid_ids:
            raise ValueError("Visual point arbitration returned an unknown candidate_id")

    send_generate_request = partial(send_generate_request_ori, config=vlm_cfg)
    response = _call_and_parse_json(
        send_generate_request,
        messages,
        "GOAT visual point arbitration",
        validate_fn=validate_response,
        fallback_fn=lambda: {
            "decision": "drop",
            "candidate_id": None,
            "reason": "Fallback drop after invalid VLM output.",
        },
        max_retry=5,
    )
    return {
        "decision": response.get("decision", "drop"),
        "candidate_id": response.get("candidate_id") if response.get("decision") == "choose" else None,
        "reason": response.get("reason", ""),
        "raw_response": response,
    }


def _normalize_evidence_region(value):
    if value is None:
        return None
    try:
        region = int(value)
    except (TypeError, ValueError):
        return None
    if 0 <= region <= 8:
        return region
    return None


def _clip_point_to_evidence_region(point, evidence_region, eps=1e-3):
    point = [
        float(np.clip(point[0], 0.0, 1.0)),
        float(np.clip(point[1], 0.0, 1.0)),
    ]
    region = _normalize_evidence_region(evidence_region)
    if region is None:
        return point

    row, col = divmod(region, 3)
    x_min, x_max = col / 3.0, (col + 1) / 3.0
    y_min, y_max = row / 3.0, (row + 1) / 3.0
    point[0] = float(np.clip(point[0], x_min + eps, x_max - eps))
    point[1] = float(np.clip(point[1], y_min + eps, y_max - eps))
    return point


def agent_visual_point_recall(
        subtask_metadata: Dict[str, Any],
        image_items: List[Dict[str, Any]],
        cfg,
        vlm_cfg,
        image_context_label: str = "Recent images without relying on detector boxes",
) -> Dict[str, Any]:
    if not image_items:
        return {
            "decision": "null",
            "image_id": None,
            "point": None,
            "confidence": 0.0,
            "reason": "No image is available for visual point recall.",
            "raw_response": None,
        }

    prompt = _read_prompt(
        cfg,
        "agent_goat_visual_point_recall_prompt_path",
        "agent_visual_point_recall_prompt.txt",
    )
    messages = [
        {"role": "system", "content": prompt},
        {
            "role": "user",
            "content": _build_image_items_content(
                subtask_metadata,
                image_items,
                image_context_label,
            ),
        },
    ]
    valid_image_ids = {item["image_id"] for item in image_items}

    def validate_response(data):
        if not isinstance(data, dict):
            raise ValueError("Visual point recall response must be a JSON object")
        if "found" not in data:
            raise ValueError("Visual point recall response must contain found")
        if bool(data.get("found", False)):
            if data.get("image_id") not in valid_image_ids:
                raise ValueError("Visual point recall returned an unknown image_id")
            if _normalize_evidence_region(data.get("evidence_region")) is None:
                raise ValueError("Visual point recall must return evidence_region in [0, 8]")
            point = data.get("point")
            if (
                    not isinstance(point, list)
                    or len(point) != 2
                    or not all(isinstance(v, (int, float)) for v in point)
            ):
                raise ValueError("Visual point recall point must be [x, y]")

    send_generate_request = partial(send_generate_request_ori, config=vlm_cfg)
    response = _call_and_parse_json(
        send_generate_request,
        messages,
        "GOAT visual point recall",
        validate_fn=validate_response,
        fallback_fn=lambda: {
            "found": False,
            "image_id": None,
            "evidence_region": None,
            "point": None,
            "confidence": 0.0,
            "reason": "Fallback null after invalid VLM output.",
        },
        max_retry=5,
    )
    if not bool(response.get("found", False)):
        return {
            "decision": "null",
            "image_id": None,
            "evidence_region": None,
            "point": None,
            "confidence": float(response.get("confidence", 0.0) or 0.0),
            "reason": response.get("reason", "Target is not visible in recent images."),
            "raw_response": response,
        }
    evidence_region = _normalize_evidence_region(response.get("evidence_region"))
    point = _clip_point_to_evidence_region(response["point"], evidence_region)
    return {
        "decision": "visual_point",
        "image_id": response["image_id"],
        "evidence_region": evidence_region,
        "point": point,
        "confidence": float(np.clip(response.get("confidence", 0.0) or 0.0, 0.0, 1.0)),
        "reason": response.get("reason", "Target appears in the image but was not detector-selected."),
        "raw_response": response,
    }


def agent_visual_point_local_verify(
        subtask_metadata: Dict[str, Any],
        image_items: List[Dict[str, Any]],
        cfg,
        vlm_cfg,
) -> Dict[str, Any]:
    if not image_items:
        return {
            "verified": False,
            "image_id": None,
            "confidence": 0.0,
            "reason": "No current image is available for visual point verification.",
            "raw_response": None,
        }

    prompt = _read_prompt(
        cfg,
        "agent_goat_visual_point_local_verify_prompt_path",
        "agent_visual_point_local_verify_prompt.txt",
    )
    messages = [
        {"role": "system", "content": prompt},
        {
            "role": "user",
            "content": _build_image_items_content(
                subtask_metadata,
                image_items,
                "Current close-range images",
            ),
        },
    ]
    valid_image_ids = {item["image_id"] for item in image_items}

    def validate_response(data):
        if not isinstance(data, dict):
            raise ValueError("Visual point local verify response must be a JSON object")
        if "verified" not in data:
            raise ValueError("Visual point local verify response must contain verified")
        if bool(data.get("verified", False)) and data.get("image_id") not in valid_image_ids:
            raise ValueError("Visual point local verify returned an unknown image_id")
        if bool(data.get("verified", False)) and data.get("point") is None:
            raise ValueError("Visual point local verify must return point when verified=true")
        if bool(data.get("verified", False)) and _normalize_evidence_region(data.get("evidence_region")) is None:
            raise ValueError("Visual point local verify must return evidence_region in [0, 8]")
        if bool(data.get("verified", False)) and data.get("point") is not None:
            point = data.get("point")
            if not isinstance(point, list) or len(point) != 2:
                raise ValueError("Visual point local verify point must be [x, y]")

    send_generate_request = partial(send_generate_request_ori, config=vlm_cfg)
    response = _call_and_parse_json(
        send_generate_request,
        messages,
        "GOAT visual point local verification",
        validate_fn=validate_response,
        fallback_fn=lambda: {
            "verified": False,
            "image_id": None,
            "evidence_region": None,
            "point": None,
            "point_confidence": 0.0,
            "confidence": 0.0,
            "reason": "Fallback null after invalid VLM output.",
        },
        max_retry=5,
    )
    point = response.get("point")
    evidence_region = _normalize_evidence_region(response.get("evidence_region"))
    if bool(response.get("verified", False)) and isinstance(point, list) and len(point) == 2:
        point = _clip_point_to_evidence_region(point, evidence_region)
    else:
        point = None
        evidence_region = None
    return {
        "verified": bool(response.get("verified", False)),
        "image_id": response.get("image_id"),
        "evidence_region": evidence_region,
        "point": point,
        "point_confidence": float(np.clip(response.get("point_confidence", 0.0) or 0.0, 0.0, 1.0)),
        "confidence": float(np.clip(response.get("confidence", 0.0) or 0.0, 0.0, 1.0)),
        "reason": response.get("reason", ""),
        "raw_response": response,
    }


def agent_local_object_verify(
        subtask_metadata: Dict[str, Any],
        scene,
        cfg,
        vlm_cfg,
        locked_object_id,
        pts=None,
) -> Dict[str, Any]:
    """
    Close-range verification after navigating near a locked GOAT target.

    The verifier may keep the locked object, switch to a nearby better candidate,
    or reject the local evidence. It does not decide navigation by itself.
    """
    details = {
        "locked_object_id": int(locked_object_id) if locked_object_id is not None else None,
        "candidate_object_ids": [],
        "candidate_snapshot_count": 0,
        "candidate_object_count": 0,
        "raw_response": None,
    }
    if locked_object_id is None or int(locked_object_id) not in scene.objects:
        return {
            "verified": False,
            "snapshot_id": None,
            "object_id": None,
            "reason": "Locked object no longer exists in scene memory.",
            "details": details,
        }

    candidate_object_ids = _local_candidate_object_ids(scene, locked_object_id, pts=pts, cfg=cfg)
    details["candidate_object_ids"] = candidate_object_ids
    candidate_snapshots = _prepare_candidate_snapshots(
        scene,
        cfg,
        allowed_object_ids=candidate_object_ids,
    )
    if not _candidate_has_object(candidate_snapshots, locked_object_id):
        locked_only = _prepare_candidate_snapshots(scene, cfg, allowed_object_ids=[locked_object_id])
        candidate_snapshots.extend(locked_only)

    details["candidate_snapshot_count"] = len(candidate_snapshots)
    details["candidate_object_count"] = sum(len(item["objects"]) for item in candidate_snapshots)
    if not candidate_snapshots:
        return {
            "verified": False,
            "snapshot_id": None,
            "object_id": None,
            "reason": "No local snapshot/object candidate is available for verification.",
            "details": details,
        }

    prompt = _read_prompt(
        cfg,
        "agent_goat_local_object_verify_prompt_path",
        "agent_local_object_verify_prompt.txt",
    )
    content = [
        {"type": "text", "text": f"Goal instruction: {subtask_metadata['question']}\n"},
        {"type": "text", "text": f"Goal type: {subtask_metadata['task_type']}\n"},
        {"type": "text", "text": f"Target category: {subtask_metadata['class']}\n"},
        {"type": "text", "text": f"Currently locked object_id: {int(locked_object_id)}\n"},
    ]
    if subtask_metadata.get("task_type") == "image" and subtask_metadata.get("image") is not None:
        content.append({"type": "text", "text": "Reference image:\n"})
        content.append(_format_image_content(subtask_metadata["image"]))

    content.append({"type": "text", "text": "Local candidate Snapshots and detected objects:\n"})
    for item in candidate_snapshots:
        content.append(
            {
                "type": "text",
                "text": (
                    f"Snapshot id: {item['snapshot_id']}\n"
                ),
            }
        )
        content.append(format_image_content(item["full_image"]))
        for obj in item["objects"]:
            locked_tag = "yes" if int(obj["object_id"]) == int(locked_object_id) else "no"
            content.append(
                {
                    "type": "text",
                    "text": (
                        f"Candidate object_id: {obj['object_id']}\n"
                        f"Detected class: {obj['detected_class']}\n"
                        f"Is currently locked object: {locked_tag}\n"
                        f"Object crop:\n"
                    ),
                }
            )
            content.append(format_image_content(obj["crop"]))

    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": content},
    ]
    send_generate_request = partial(send_generate_request_ori, config=vlm_cfg)

    def validate_verification(data):
        if not isinstance(data, dict):
            raise ValueError("Local verifier response must be a JSON object")
        if "verified" not in data:
            raise ValueError("Local verifier response must contain verified")
        if bool(data.get("verified")) and ("snapshot_id" not in data or "object_id" not in data):
            raise ValueError("Verified response must contain snapshot_id and object_id")

    response = _call_and_parse_json(
        send_generate_request,
        messages,
        "GOAT local object verification",
        validate_fn=validate_verification,
        fallback_fn=lambda: {
            "verified": False,
            "snapshot_id": None,
            "object_id": None,
            "reason": "Fallback null after invalid VLM output.",
        },
        max_retry=5,
    )
    details["raw_response"] = response
    if not bool(response.get("verified", False)):
        return {
            "verified": False,
            "snapshot_id": None,
            "object_id": None,
            "reason": str(response.get("reason", "Local verifier rejected the candidates.")),
            "details": details,
        }

    selection = _normalize_selection_response(response, candidate_snapshots)
    if selection is None:
        return {
            "verified": False,
            "snapshot_id": None,
            "object_id": None,
            "reason": "Local verifier selected an invalid snapshot/object pair.",
            "details": details,
        }

    return {
        "verified": True,
        "snapshot_id": selection["snapshot"]["snapshot_id"],
        "snapshot_image": selection["snapshot"]["snapshot"].image,
        "object_id": int(selection["object_id"]),
        "reason": str(response.get("reason", "Local verifier confirmed a target object.")),
        "details": details,
    }


def _frontier_id(frontier):
    return "F{}".format(frontier.frontier_id)


def agent_classify_frontier_place_types(
        tsdf_planner,
        cfg,
        vlm_cfg,
        frontier_place_cache=None,
        current_step=None,
):
    """
    Classify the place type each frontier direction appears to lead to.
    Uses a spatial-direction cache because frontier IDs can change across steps.
    """
    frontier_place_cache = frontier_place_cache if frontier_place_cache is not None else {}
    vf_cfg = _cfg_get(cfg, "visual_frontier_memory", {})
    min_conf = float(_cfg_get(vf_cfg, "place_confidence_threshold", 0.55))
    frontier_place_types = {}
    pending = []

    for frontier in tsdf_planner.frontiers:
        fid = _frontier_id(frontier)
        cache_key, cached = get_cached_frontier_place(
            frontier_place_cache,
            frontier,
            cfg=vf_cfg,
            current_step=current_step,
        )
        if cached is not None:
            frontier_place_types[fid] = {
                "place_type": cached.get("place_type", "unknown"),
                "confidence": float(cached.get("confidence", 0.0)),
                "cache_key": list(cache_key),
                "cache_hit": True,
                "reject_count": int(cached.get("reject_count", 0)),
                "stale_count": int(cached.get("stale_count", 0)),
                "productive_count": int(cached.get("productive_count", 0)),
                "selected_count": int(cached.get("selected_count", 0)),
                "last_delta_seen_ratio": float(cached.get("last_delta_seen_ratio", 0.0)),
                "last_successor_reason": cached.get("last_successor_reason"),
                "last_successor_dist_m": cached.get("last_successor_dist_m"),
                "last_successor_forward_m": cached.get("last_successor_forward_m"),
                "last_successor_lateral_m": cached.get("last_successor_lateral_m"),
                "inherited_from_chosen_id": cached.get("inherited_from_chosen_id"),
                "inherited_from_cache_key": cached.get("inherited_from_cache_key"),
                "inherited_prev_stale_count": int(cached.get("inherited_prev_stale_count", 0)),
                "inherited_prev_productive_count": int(cached.get("inherited_prev_productive_count", 0)),
            }
            continue

        pending.append((fid, frontier, cache_key))

    if not pending:
        return frontier_place_types, frontier_place_cache

    sys_prompt = _read_prompt(
        cfg,
        "agent_goat_place_type_prompt_path",
        "agent_place_type_prompt.txt",
    )
    content = [
        {
            "type": "text",
            "text": (
                "Classify the place type that each candidate frontier direction appears to lead to. "
                "Use the frontier image, not the agent's current standing place.\n"
            ),
        }
    ]
    valid_pending = []
    for fid, frontier, cache_key in pending:
        if getattr(frontier, "feature", None) is None:
            frontier_place_types[fid] = {
                "place_type": "unknown",
                "confidence": 0.0,
                "cache_key": list(cache_key),
                "cache_hit": False,
                "reject_count": 0,
            }
            continue
        content.append({"type": "text", "text": f"Frontier {fid}:\n"})
        content.append(format_image_content(frontier.feature))
        content.append({"type": "text", "text": "\n"})
        valid_pending.append((fid, frontier, cache_key))

    if not valid_pending:
        return frontier_place_types, frontier_place_cache

    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": content},
    ]
    send_generate_request = partial(send_generate_request_ori, config=vlm_cfg)

    def validate_response(data):
        entries = data.get("frontiers") if isinstance(data, dict) else data
        if not isinstance(entries, list):
            raise ValueError("GOAT frontier place type response must contain a frontiers list")

    response = _call_and_parse_json(
        send_generate_request,
        messages,
        "GOAT frontier place type classification",
        validate_fn=validate_response,
        fallback_fn=lambda: {"frontiers": []},
        max_retry=5,
    )
    items = response.get("frontiers", response) if isinstance(response, dict) else response
    parsed = {}
    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict):
                continue
            fid = str(item.get("frontier_id", "")).strip()
            if fid:
                parsed[fid] = item

    for fid, frontier, cache_key in valid_pending:
        item = parsed.get(fid)
        if item is None:
            frontier_place_types[fid] = {
                "place_type": "unknown",
                "confidence": 0.0,
                "cache_key": list(cache_key),
                "cache_hit": False,
                "reject_count": 0,
            }
            continue

        raw_place_type = str(item.get("place_type", "unknown")).strip().lower() or "unknown"
        try:
            confidence = float(np.clip(float(item.get("confidence", 0.0)), 0.0, 1.0))
        except Exception:
            confidence = 0.0
        if confidence < min_conf:
            frontier_place_types[fid] = {
                "place_type": "unknown",
                "confidence": confidence,
                "cache_key": list(cache_key),
                "cache_hit": False,
                "reject_count": 0,
            }
            continue

        entry = {
            "place_type": raw_place_type,
            "raw_place_type": raw_place_type,
            "confidence": confidence,
            "created_step": int(current_step) if current_step is not None else 0,
            "last_step": int(current_step) if current_step is not None else 0,
            "reject_count": 0,
            "stale_count": 0,
            "productive_count": 0,
            "selected_count": 0,
        }
        frontier_place_cache[tuple(cache_key)] = entry
        frontier_place_types[fid] = {
            "place_type": raw_place_type,
            "confidence": confidence,
            "cache_key": list(cache_key),
            "cache_hit": False,
            "reject_count": 0,
            "stale_count": 0,
            "productive_count": 0,
            "selected_count": 0,
            "last_delta_seen_ratio": 0.0,
        }

    return frontier_place_types, frontier_place_cache


def _build_reactive_task_cue_messages(subtask_metadata, tsdf_planner, sys_prompt):
    content = [
        {"type": "text", "text": f"Goal instruction: {subtask_metadata['question']}\n"},
        {"type": "text", "text": f"Goal type: {subtask_metadata['task_type']}\n"},
        {"type": "text", "text": f"Target category: {subtask_metadata['class']}\n"},
    ]

    if subtask_metadata.get("task_type") == "image" and subtask_metadata.get("image") is not None:
        content.append({"type": "text", "text": "Reference image:\n"})
        content.append(_format_image_content(subtask_metadata["image"]))

    content.append({"type": "text", "text": "Candidate Frontiers:\n"})
    if len(tsdf_planner.frontiers) == 0:
        content.append({"type": "text", "text": "No Frontier is available.\n"})
    for frontier in tsdf_planner.frontiers:
        fid = _frontier_id(frontier)
        content.append({"type": "text", "text": f"Frontier {fid}:\n"})
        content.append(format_image_content(frontier.feature))
        content.append({"type": "text", "text": "\n"})

    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": content},
    ]


def _normalize_frontier_task_cue_response(response, frontier_id_list):
    entries = response.get("frontiers", response) if isinstance(response, dict) else response
    if not isinstance(entries, list):
        entries = []

    scores = {}
    reasons = {}
    expected = set(frontier_id_list)
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        fid = entry.get("frontier_id", entry.get("id"))
        if fid is None:
            continue
        fid = str(fid)
        if fid not in expected:
            continue
        scores[fid] = float(np.clip(float(entry.get("task_cue", 0.0)), 0.0, 1.0))
        reasons[fid] = str(entry.get("reason", ""))

    for fid in frontier_id_list:
        if fid not in scores:
            scores[fid] = 0.0
            reasons[fid] = "Missing from VLM response; defaulted to 0.0."

    return scores, reasons


def agent_reactive_task_cue(subtask_metadata, tsdf_planner, cfg, vlm_cfg):
    """
    Score each frontier by goal-conditioned reactive evidence for GOAT.

    Returns:
    - frontier_agent_scores: {"F{id}": task_cue in [0, 1]}
    - frontier_agent_reasons: {"F{id}": short reason}
    """
    frontier_id_list = [_frontier_id(frontier) for frontier in tsdf_planner.frontiers]
    if not frontier_id_list:
        return {}, {}

    if isinstance(subtask_metadata, str):
        subtask_metadata = {
            "question": subtask_metadata,
            "task_type": "object",
            "class": "",
            "image": None,
        }

    sys_prompt = _read_prompt(
        cfg,
        "agent_goat_reactive_task_cue_prompt_path",
        "agent_reactive_task_cue_prompt.txt",
    )
    messages = _build_reactive_task_cue_messages(subtask_metadata, tsdf_planner, sys_prompt)
    send_generate_request = partial(send_generate_request_ori, config=vlm_cfg)

    def validate_response(data):
        entries = data.get("frontiers") if isinstance(data, dict) else data
        if not isinstance(entries, list):
            raise ValueError("GOAT reactive task cue response must contain a frontiers list")

    response = _call_and_parse_json(
        send_generate_request,
        messages,
        "GOAT reactive task cue scoring",
        validate_fn=validate_response,
        fallback_fn=lambda: {"frontiers": []},
        max_retry=5,
    )
    return _normalize_frontier_task_cue_response(response, frontier_id_list)


def _build_active_hidden_space_messages(tsdf_planner, sys_prompt):
    content = [
        {"type": "text", "text": "Candidate Frontiers:\n"},
    ]
    if len(tsdf_planner.frontiers) == 0:
        content.append({"type": "text", "text": "No Frontier is available.\n"})
    for frontier in tsdf_planner.frontiers:
        fid = _frontier_id(frontier)
        content.append({"type": "text", "text": f"Frontier {fid}:\n"})
        content.append(format_image_content(frontier.feature))
        content.append({"type": "text", "text": "\n"})

    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": content},
    ]


def _normalize_hidden_space_response(response, frontier_id_list):
    entries = response.get("frontiers", response) if isinstance(response, dict) else response
    if not isinstance(entries, list):
        entries = []

    scores = {}
    reasons = {}
    expected = set(frontier_id_list)
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        fid = entry.get("frontier_id", entry.get("id"))
        if fid is None:
            continue
        fid = str(fid)
        if fid not in expected:
            continue
        scores[fid] = float(np.clip(float(entry.get("hidden_space", 0.0)), 0.0, 1.0))
        reasons[fid] = str(entry.get("reason", ""))

    for fid in frontier_id_list:
        if fid not in scores:
            scores[fid] = 0.0
            reasons[fid] = "Missing from VLM response; defaulted to 0.0."

    return scores, reasons


def agent_active_hidden_space(tsdf_planner, cfg, vlm_cfg):
    """
    Score each frontier by target-agnostic active exploration value for GOAT.
    """
    frontier_id_list = [_frontier_id(frontier) for frontier in tsdf_planner.frontiers]
    if not frontier_id_list:
        return {}, {}

    sys_prompt = _read_prompt(
        cfg,
        "agent_goat_active_hidden_space_prompt_path",
        "agent_active_hidden_space_prompt.txt",
    )
    messages = _build_active_hidden_space_messages(tsdf_planner, sys_prompt)
    send_generate_request = partial(send_generate_request_ori, config=vlm_cfg)

    def validate_response(data):
        entries = data.get("frontiers") if isinstance(data, dict) else data
        if not isinstance(entries, list):
            raise ValueError("GOAT active hidden-space response must contain a frontiers list")

    response = _call_and_parse_json(
        send_generate_request,
        messages,
        "GOAT active hidden-space scoring",
        validate_fn=validate_response,
        fallback_fn=lambda: {"frontiers": []},
        max_retry=5,
    )
    return _normalize_hidden_space_response(response, frontier_id_list)


def select_frontiers(
        tsdf_planner,
        task_cue_scores,
        frontiers_next_pos,
        active_scores=None,
        active_weights=None,
        geo_cost_weight=0.10,
        decision_history=None,
        current_pos=None,
        visual_seen_mask=None,
        visual_place_type=None,
        frontier_place_types=None,
        visual_frontier_memory_cfg=None,
        enable_penalty=True,
        enable_visual_frontier_mask=False,
):
    if len(tsdf_planner.frontiers) == 0:
        return None, None, {}

    active_weights = active_weights or [1.0]
    cur_ids = [_frontier_id(f) for f in tsdf_planner.frontiers]
    geo_cost = {fid: 0.0 for fid in cur_ids}

    if enable_penalty:
        behavior_penalties = compute_frontier_behavior_penalties(
            tsdf_planner.frontiers,
            frontiers_next_pos,
            decision_history or [],
            current_pos=current_pos,
        )
    else:
        behavior_penalties = {}

    best = None
    best_relaxed = None
    all_scores = {}
    alpha = 1.6 if active_scores is not None else 1.0
    gamma_active = 2
    w_osc = 0.45
    w_loop = 0.35
    w_low_progress = 0.30

    for frontier in tsdf_planner.frontiers:
        fid = _frontier_id(frontier)
        task_cue = float(np.clip(task_cue_scores.get(fid, 0.0), 0.0, 1.0))

        active_value = 0.0
        if active_scores is not None:
            for active_score, active_weight in zip(active_scores, active_weights):
                active_value += float(active_score.get(fid, 0.0) * active_weight)

        p = behavior_penalties.get(fid, {})
        osc_penalty = p.get("oscillation", 0.0)
        loop_penalty = p.get("loop", 0.0)
        low_progress_penalty = p.get("low_progress", 0.0)

        visual_reject_score = 0.0
        visual_reject_info = {}
        frontier_place_info = (frontier_place_types or {}).get(fid, {})
        frontier_place_type = frontier_place_info.get("place_type", visual_place_type)
        if enable_visual_frontier_mask and visual_seen_mask is not None:
            visual_reject_score, visual_reject_info = visual_frontier_reject_score(
                tsdf_planner=tsdf_planner,
                frontier=frontier,
                task_cue=task_cue,
                visual_seen_mask=visual_seen_mask,
                place_type=frontier_place_type,
                cfg=visual_frontier_memory_cfg or {},
                stale_count=frontier_place_info.get("stale_count", 0),
                productive_count=frontier_place_info.get("productive_count", 0),
            )

        base_score = (
            alpha * task_cue
            + (1.0 - task_cue) ** gamma_active * active_value
            - geo_cost_weight * geo_cost[fid]
            - w_osc * osc_penalty
            - w_loop * loop_penalty
            - w_low_progress * low_progress_penalty
        )
        hard_rejected = visual_reject_score > 0.5
        if hard_rejected:
            final_score = -1e9
        else:
            final_score = base_score

        item = {
            "frontier": frontier,
            "frontier_id": fid,
            "task_cue": float(task_cue),
            "active_value": float(active_value),
            "task_cue_active_combined": float(alpha * task_cue + (1.0 - task_cue) ** gamma_active * active_value),
            "osc_penalty": float(osc_penalty),
            "loop_penalty": float(loop_penalty),
            "low_progress_penalty": float(low_progress_penalty),
            "pre_visual_reject_score": float(base_score),
            "hard_visual_rejected": bool(hard_rejected),
            "visual_reject_fallback": False,
            "final_score": float(final_score),
        }
        if enable_visual_frontier_mask:
            item.update(
                {
                    "visual_reject_score": float(visual_reject_score),
                    "visual_seen_ratio": float(visual_reject_info.get("visual_seen_ratio", 0.0)),
                    "visual_exit_likeness": float(visual_reject_info.get("visual_exit_likeness", 0.0)),
                    "visual_place_type": visual_reject_info.get("visual_place_type", frontier_place_type),
                    "frontier_place_confidence": float(frontier_place_info.get("confidence", 0.0)),
                    "frontier_place_cache_hit": bool(frontier_place_info.get("cache_hit", False)),
                    "frontier_place_cache_key": frontier_place_info.get("cache_key"),
                    "frontier_place_reject_count": int(frontier_place_info.get("reject_count", 0)),
                    "frontier_stale_count": int(frontier_place_info.get("stale_count", 0)),
                    "frontier_productive_count": int(frontier_place_info.get("productive_count", 0)),
                    "frontier_selected_count": int(frontier_place_info.get("selected_count", 0)),
                    "frontier_delta_seen_ratio": float(frontier_place_info.get("last_delta_seen_ratio", 0.0)),
                    "frontier_successor_reason": frontier_place_info.get("last_successor_reason"),
                    "frontier_successor_dist_m": frontier_place_info.get("last_successor_dist_m"),
                    "frontier_successor_forward_m": frontier_place_info.get("last_successor_forward_m"),
                    "frontier_successor_lateral_m": frontier_place_info.get("last_successor_lateral_m"),
                    "frontier_inherited_from_chosen_id": frontier_place_info.get("inherited_from_chosen_id"),
                    "frontier_inherited_from_cache_key": frontier_place_info.get("inherited_from_cache_key"),
                    "frontier_inherited_prev_stale_count": int(frontier_place_info.get("inherited_prev_stale_count", 0)),
                    "frontier_inherited_prev_productive_count": int(frontier_place_info.get("inherited_prev_productive_count", 0)),
                    "visual_effective_task_cue": float(visual_reject_info.get("visual_effective_task_cue", task_cue)),
                    "visual_reject_reason": visual_reject_info.get("visual_reject_reason", "not_evaluated"),
                }
            )

        all_scores[fid] = item
        if not hard_rejected and (best is None or item["final_score"] > best["final_score"]):
            best = item
        if best_relaxed is None or item["pre_visual_reject_score"] > best_relaxed["pre_visual_reject_score"]:
            best_relaxed = item

    if best is None and best_relaxed is not None:
        best = best_relaxed
        best["final_score"] = best["pre_visual_reject_score"]
        best["visual_reject_fallback"] = True
        best["visual_reject_reason"] = "fallback_all_frontiers_rejected"
        all_scores[best["frontier_id"]] = best

    return best["frontier"], best["frontier_id"], all_scores
