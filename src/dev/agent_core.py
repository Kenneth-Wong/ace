import json
import logging
import os
import re
from functools import partial
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from .utils import LLMJsonParser, format_image_content, send_generate_request_ori


json_parser = LLMJsonParser(max_retry=5)

HIGH_RISK_QUESTION_TYPES = {
    "object state recognition",
    "spatial understanding",
    "world knowledge",
    "object localization"
}


def _project_root():
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _prompt_path(cfg, attr_name, default_filename):
    path = getattr(cfg, attr_name, None)
    if path:
        return path
    return os.path.join(_project_root(), "src", "agent", default_filename)


def _read_prompt(cfg, attr_name, default_filename):
    with open(_prompt_path(cfg, attr_name, default_filename), "r") as f:
        return f.read().strip()


def _parse_json_relaxed(text):
    if text is None:
        raise ValueError("Empty VLM response")

    cleaned = json_parser._clean_text(text)
    json_str = json_parser._extract_json(cleaned)
    json_str = json_parser._light_fix(json_str)

    # Some VLMs return Python literals even when asked for JSON.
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
    return "S-{}-{}".format(rgb_id.split("-")[0], rgb_id.split("_")[1][:-4])


def _snapshot_label(index):
    return f"Snapshot {index}"


def _parse_snapshot_index(value):
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        match = re.search(r"(\d+)", value)
        if match:
            return int(match.group(1))
    return None


def _clip01(value, default=0.0):
    try:
        return float(np.clip(float(value), 0.0, 1.0))
    except Exception:
        return default


def _normalize_region(value):
    if value is None:
        return None
    try:
        region = int(value)
    except Exception:
        return None
    if 0 <= region <= 8:
        return region
    return None


def _prepare_snapshots(scene):
    obj_map = {
        obj_id: obj["class_name"] for obj_id, obj in scene.objects.items()
    }

    seq_snapshots = []
    for seq_i, (rgb_id, snapshot) in enumerate(scene.snapshots.items()):
        snapshot_class = [
            obj_map[int(sid)] for sid in snapshot.cluster if int(sid) in obj_map
        ]
        snapshot_class = sorted(list(set(snapshot_class)))
        snapshot_id = _snapshot_stable_id(rgb_id)
        snapshot_image = scene.all_observations[rgb_id]
        seq_snapshots.append(
            {
                "index": seq_i,
                "label": _snapshot_label(seq_i),
                "rgb_id": rgb_id,
                "snapshot_id": snapshot_id,
                "snapshot": snapshot,
                "image": snapshot_image,
                "classes": snapshot_class,
            }
        )
    return seq_snapshots


def _append_snapshot_inputs(content, seq_snapshots):
    if len(seq_snapshots) == 0:
        content.append({"type": "text", "text": "No Snapshot is available\n"})
        return

    for item in seq_snapshots:
        content.append({"type": "text", "text": f"{item['label']}: "})
        content.append(format_image_content(item["image"]))
        text = ", ".join(item["classes"])
        content.append({"type": "text", "text": f"Object classes: {text}\n"})


DEFAULT_CROP_POLICIES = {
    "object recognition": {"expand_ratio": 0.25, "target_short_side": 512, "max_side": 768},
    "attribute recognition": {"expand_ratio": 0.25, "target_short_side": 512, "max_side": 768},
    "object state recognition": {"expand_ratio": 0.30, "target_short_side": 512, "max_side": 768},
    "spatial understanding": {"expand_ratio": 0.55, "target_short_side": 384, "max_side": 768},
    "functional reasoning": {"expand_ratio": 0.30, "target_short_side": 384, "max_side": 768},
    "world knowledge": {"expand_ratio": 0.25, "target_short_side": 512, "max_side": 768},
    "object localization": {"expand_ratio": 0.45, "target_short_side": 384, "max_side": 768},
}

DEFAULT_CROP_POLICY = {"expand_ratio": 0.25, "target_short_side": 512, "max_side": 768}


def _get_crop_policy(question_type, crop_expand_ratio=None, target_short_side=None, max_side=None):
    policy = dict(DEFAULT_CROP_POLICY)
    policy.update(DEFAULT_CROP_POLICIES.get(question_type, {}))

    if crop_expand_ratio is not None:
        policy["expand_ratio"] = crop_expand_ratio
    if target_short_side is not None:
        policy["target_short_side"] = target_short_side
    if max_side is not None:
        policy["max_side"] = max_side

    return policy


def _resize_crop_for_vlm(crop, target_short_side=512, max_side=768):
    if crop is None or crop.size == 0:
        return crop

    h, w = crop.shape[:2]
    short_side = min(h, w)
    long_side = max(h, w)
    if short_side <= 0 or long_side <= 0:
        return crop

    scale = max(1.0, float(target_short_side) / float(short_side))
    if long_side * scale > max_side:
        scale = float(max_side) / float(long_side)

    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    if new_w == w and new_h == h:
        return crop

    return cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_CUBIC)


def _crop_region_3x3(image, region, expand_ratio=0.20, target_short_side=None, max_side=None):
    h, w = image.shape[:2]
    row, col = divmod(region, 3)

    cell_x1 = col * w / 3.0
    cell_x2 = (col + 1) * w / 3.0
    cell_y1 = row * h / 3.0
    cell_y2 = (row + 1) * h / 3.0

    pad_x = (cell_x2 - cell_x1) * expand_ratio
    pad_y = (cell_y2 - cell_y1) * expand_ratio

    x1 = int(max(0, np.floor(cell_x1 - pad_x)))
    x2 = int(min(w, np.ceil(cell_x2 + pad_x)))
    y1 = int(max(0, np.floor(cell_y1 - pad_y)))
    y2 = int(min(h, np.ceil(cell_y2 + pad_y)))

    crop = image if x2 <= x1 or y2 <= y1 else image[y1:y2, x1:x2]
    if target_short_side is not None and max_side is not None:
        crop = _resize_crop_for_vlm(
            crop,
            target_short_side=target_short_side,
            max_side=max_side,
        )
    return crop


def _normalize_evidence_response(response, seq_snapshots):
    by_index = {item["index"]: None for item in seq_snapshots}
    entries = response.get("snapshots", []) if isinstance(response, dict) else []

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        idx = _parse_snapshot_index(
            entry.get("snapshot", entry.get("snapshot_id", entry.get("id")))
        )
        if idx not in by_index:
            continue
        by_index[idx] = _normalize_region(entry.get("evidence_region"))

    return [
        {
            **item,
            "evidence_region": by_index[item["index"]],
        }
        for item in seq_snapshots
    ]


def _normalize_crop_response(response, crop_items):
    expected = {item["crop_id"]: item for item in crop_items}
    normalized = {
        crop_id: {
            **item,
            "can_answer": False,
            "answer": None,
            "answer_evidence_strength": 0.0,
        }
        for crop_id, item in expected.items()
    }

    entries = response.get("crops", []) if isinstance(response, dict) else []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        crop_id = entry.get("crop_id")
        if crop_id not in normalized:
            continue

        answer = entry.get("answer")
        can_answer = bool(entry.get("can_answer")) and isinstance(answer, str) and answer.strip()
        answer_evidence_strength = entry.get("answer_evidence_strength", entry.get("evidence_strength"))
        normalized[crop_id].update(
            {
                "can_answer": bool(can_answer),
                "answer": answer.strip() if can_answer else None,
                "answer_evidence_strength": _clip01(answer_evidence_strength, default=0.0),
            }
        )

    return list(normalized.values())


def _build_evidence_messages(question, question_type, seq_snapshots, sys_prompt):
    content = [
        {"type": "text", "text": f"Question: {question}\n"},
        {"type": "text", "text": f"Question type: {question_type}\n"},
        {"type": "text", "text": "Candidate Snapshots:\n"},
    ]
    _append_snapshot_inputs(content, seq_snapshots)
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": content},
    ]


def _build_crop_messages(question, question_type, crop_items, sys_prompt):
    content = [
        {"type": "text", "text": f"Question: {question}\n"},
        {"type": "text", "text": f"Question type: {question_type}\n"},
        {"type": "text", "text": "Candidate crops:\n"},
    ]
    for item in crop_items:
        content.append(
            {
                "type": "text",
                "text": (
                    f"Crop id: {item['crop_id']}\n"
                    f"Source snapshot: {item['label']}\n"
                    f"Evidence region: {item['evidence_region']}\n"
                ),
            }
        )
        content.append(format_image_content(item["crop_image"]))
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": content},
    ]


def _build_arbitration_messages(question, question_type, answerable_items, sys_prompt):
    content = [
        {"type": "text", "text": f"Question: {question}\n"},
        {"type": "text", "text": f"Question type: {question_type}\n"},
        {"type": "text", "text": "Candidate answers and visual evidence:\n"},
    ]
    for item in answerable_items:
        content.append(
            {
                "type": "text",
                "text": (
                    f"Candidate id: {item['crop_id']}\n"
                    f"Answer: {item['answer']}\n"
                    f"Answer evidence strength: {item['answer_evidence_strength']}\n"
                ),
            }
        )
        content.append(format_image_content(item["crop_image"]))
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": content},
    ]


def _build_forced_answer_messages(question, question_type, forced_items, evidence_cache, sys_prompt):
    content = [
        {"type": "text", "text": f"Question: {question}\n"},
        {"type": "text", "text": f"Question type: {question_type}\n"},
        {"type": "text", "text": "Candidate crops with prior weak-evidence history:\n"},
    ]
    for item in forced_items:
        cache_item = evidence_cache.get(item["crop_id"], {})
        content.append(
            {
                "type": "text",
                "text": (
                    f"Crop id: {item['crop_id']}\n"
                    f"Source snapshot: {item['label']}\n"
                    f"Evidence region: {item['evidence_region']}\n"
                    f"Current answer evidence strength: {item['answer_evidence_strength']}\n"
                    f"Weak evidence count: {cache_item.get('weak_count', 0)}\n"
                    f"Max previous strength: {cache_item.get('max_strength', 0.0)}\n"
                ),
            }
        )
        content.append(format_image_content(item["crop_image"]))
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": content},
    ]


def _make_crop_items(
        evidence_items,
        question_type,
        max_verify_crops=None,
        crop_expand_ratio=None,
        target_short_side=None,
        max_side=None,
):
    crop_policy = _get_crop_policy(
        question_type,
        crop_expand_ratio=crop_expand_ratio,
        target_short_side=target_short_side,
        max_side=max_side,
    )
    crop_items = []
    for item in evidence_items:
        region = item["evidence_region"]
        if region is None:
            continue
        crop_id = f"{item['snapshot_id']}_R{region}"
        crop_items.append(
            {
                **item,
                "crop_id": crop_id,
                "crop_policy": crop_policy,
                "crop_image": _crop_region_3x3(
                    item["image"],
                    region,
                    expand_ratio=crop_policy["expand_ratio"],
                    target_short_side=crop_policy["target_short_side"],
                    max_side=crop_policy["max_side"],
                ),
            }
        )

    if max_verify_crops is not None:
        crop_items = crop_items[:max_verify_crops]
    return crop_items


def _update_evidence_cache(
        evidence_cache,
        verified_items,
        current_step=None,
        weak_evidence_threshold=0.60,
):
    if evidence_cache is None:
        return

    for item in verified_items:
        crop_id = item["crop_id"]
        cache_item = evidence_cache.setdefault(
            crop_id,
            {
                "weak_count": 0,
                "max_strength": 0.0,
                "last_step": None,
                "forced_tried": False,
            },
        )

        strength = item["answer_evidence_strength"]
        cache_item["last_step"] = current_step
        cache_item["max_strength"] = max(float(cache_item.get("max_strength", 0.0)), float(strength))

        if item["can_answer"]:
            cache_item["answered"] = True
            continue

        if strength >= weak_evidence_threshold:
            cache_item["weak_count"] = int(cache_item.get("weak_count", 0)) + 1
        else:
            cache_item["weak_count"] = max(0, int(cache_item.get("weak_count", 0)) - 1)


def _select_forced_answer_items(
        verified_items,
        evidence_cache,
        current_step,
        max_step,
        weak_evidence_threshold=0.60,
        weak_evidence_min_count=2,
        max_forced_answer_crops=2,
):
    if evidence_cache is None:
        return []

    candidates = []
    if current_step == max_step - 1:
        candidates = verified_items
        candidates = sorted(
            candidates,
            key=lambda item: (
                evidence_cache.get(item["crop_id"], {}).get("weak_count", 0),
                item["answer_evidence_strength"],
            ),
            reverse=True,
        )
        return candidates[:max_forced_answer_crops]
    for item in verified_items:
        if item["can_answer"]:
            continue
        if item["answer_evidence_strength"] < weak_evidence_threshold:
            continue

        cache_item = evidence_cache.get(item["crop_id"], {})
        if cache_item.get("forced_tried"):
            continue
        if int(cache_item.get("weak_count", 0)) < weak_evidence_min_count:
            continue

        candidates.append(item)

    candidates = sorted(
        candidates,
        key=lambda item: (
            evidence_cache.get(item["crop_id"], {}).get("weak_count", 0),
            item["answer_evidence_strength"],
        ),
        reverse=True,
    )
    return candidates[:max_forced_answer_crops]


def _normalize_forced_answer_response(response, forced_items):
    expected = {item["crop_id"]: item for item in forced_items}
    entries = response.get("crops", []) if isinstance(response, dict) else []
    results = []

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        crop_id = entry.get("crop_id")
        if crop_id not in expected:
            continue
        answer = entry.get("answer")
        supported = bool(entry.get("supported")) and isinstance(answer, str) and answer.strip()
        if supported:
            results.append(
                {
                    **expected[crop_id],
                    "can_answer": True,
                    "answer": answer.strip(),
                }
            )
    return results


def _select_best_approach(verified_items, failed_approach_ids=None, approach_threshold=0.80):
    failed_approach_ids = set(failed_approach_ids or [])
    candidates = [
        item for item in verified_items
        if (not item["can_answer"]) and item["answer_evidence_strength"] >= approach_threshold
    ]
    if not candidates:
        return None

    def score(item):
        penalty = 0.3 if item["crop_id"] in failed_approach_ids or item["snapshot_id"] in failed_approach_ids else 0.0
        return item["answer_evidence_strength"] - penalty

    return max(candidates, key=score)


def _answer_result(item, details):
    return {
        "decision": "answer",
        "snapshot": item["snapshot"],
        "snapshot_id": item["snapshot_id"],
        "snapshot_index": item["index"],
        "answer": item["answer"],
        "evidence_region": item["evidence_region"],
        "crop_id": item["crop_id"],
        "answer_evidence_strength": item["answer_evidence_strength"],
        "details": details,
    }


def _approach_result(item, details):
    return {
        "decision": "approach",
        "snapshot": item["snapshot"],
        "snapshot_id": item["snapshot_id"],
        "snapshot_index": item["index"],
        "answer": None,
        "evidence_region": item["evidence_region"],
        "crop_id": item["crop_id"],
        "answer_evidence_strength": item["answer_evidence_strength"],
        "details": details,
    }


def _frontier_result(details):
    return {
        "decision": "frontier",
        "snapshot": None,
        "snapshot_id": None,
        "snapshot_index": None,
        "answer": None,
        "evidence_region": None,
        "crop_id": None,
        "details": details,
    }


def agent_snapshot_answer_or_approach(
        question,
        question_type,
        scene,
        cfg,
        vlm_cfg,
        max_verify_crops: Optional[int] = None,
        crop_expand_ratio: Optional[float] = None,
        target_short_side: Optional[int] = None,
        max_crop_side: Optional[int] = None,
        approach_threshold: float = 0.80,
        failed_approach_ids: Optional[List[str]] = None,
        evidence_cache: Optional[Dict[str, Dict[str, Any]]] = None,
        current_step: Optional[int] = None,
        max_step: Optional[int] = None,
        weak_evidence_threshold: float = 0.60,
        weak_evidence_min_count: int = 2,
        max_forced_answer_crops: int = 2,
        enable_forced_answer: bool = True,
        force_arbitration: bool = True,
) -> Dict[str, Any]:
    """
    Three-stage snapshot-side decision:
    1. High-recall evidence-region screening over all snapshots.
    2. Strict crop verification for snapshots with evidence regions.
    3. Optional answer arbitration when multiple answers exist or question type is high-risk.

    Returns one of:
    - {"decision": "answer", ...}
    - {"decision": "approach", ...}
    - {"decision": "frontier", ...}

    This function does not implement actual approach navigation or frontier selection.
    """
    send_generate_request = partial(send_generate_request_ori, config=vlm_cfg)
    seq_snapshots = _prepare_snapshots(scene)
    details = {
        "evidence": [],
        "crop_verification": [],
        "arbitration": None,
        "forced_answer": None,
        "approach_threshold": approach_threshold,
        "weak_evidence_threshold": weak_evidence_threshold,
        "weak_evidence_min_count": weak_evidence_min_count,
        "crop_policy": _get_crop_policy(
            question_type,
            crop_expand_ratio=crop_expand_ratio,
            target_short_side=target_short_side,
            max_side=max_crop_side,
        ),
    }

    if not seq_snapshots:
        return _frontier_result(details)

    evidence_prompt = _read_prompt(
        cfg,
        "agent_snapshot_evidence_region_prompt_path",
        "agent_snapshot_evidence_region_prompt.txt",
    )
    evidence_messages = _build_evidence_messages(question, question_type, seq_snapshots, evidence_prompt)

    def validate_evidence(data):
        if not isinstance(data, dict) or not isinstance(data.get("snapshots"), list):
            raise ValueError("Evidence response must contain snapshots list")

    evidence_response = _call_and_parse_json(
        send_generate_request,
        evidence_messages,
        "snapshot evidence region screening",
        validate_fn=validate_evidence,
        fallback_fn=lambda: {"snapshots": []},
        max_retry=5,
    )
    evidence_items = _normalize_evidence_response(evidence_response, seq_snapshots)
    details["evidence"] = [
        {
            "snapshot_id": item["snapshot_id"],
            "snapshot_index": item["index"],
            "evidence_region": item["evidence_region"],
        }
        for item in evidence_items
    ]

    crop_items = _make_crop_items(
        evidence_items,
        question_type=question_type,
        max_verify_crops=max_verify_crops,
        crop_expand_ratio=crop_expand_ratio,
        target_short_side=target_short_side,
        max_side=max_crop_side,
    )
    if not crop_items:
        return _frontier_result(details)

    crop_prompt = _read_prompt(
        cfg,
        "agent_snapshot_crop_verify_prompt_path",
        "agent_snapshot_crop_verify_prompt.txt",
    )
    crop_messages = _build_crop_messages(question, question_type, crop_items, crop_prompt)

    def validate_crop(data):
        if not isinstance(data, dict) or not isinstance(data.get("crops"), list):
            raise ValueError("Crop response must contain crops list")

    crop_response = _call_and_parse_json(
        send_generate_request,
        crop_messages,
        "snapshot crop answer verification",
        validate_fn=validate_crop,
        fallback_fn=lambda: {"crops": []},
        max_retry=5,
    )
    verified_items = _normalize_crop_response(crop_response, crop_items)
    _update_evidence_cache(
        evidence_cache,
        verified_items,
        current_step=current_step,
        weak_evidence_threshold=weak_evidence_threshold,
    )
    details["crop_verification"] = [
        {
            "crop_id": item["crop_id"],
            "snapshot_id": item["snapshot_id"],
            "snapshot_index": item["index"],
            "evidence_region": item["evidence_region"],
            "can_answer": item["can_answer"],
            "answer": item["answer"],
            "answer_evidence_strength": item["answer_evidence_strength"],
        }
        for item in verified_items
    ]

    if enable_forced_answer:
        forced_items = _select_forced_answer_items(
            verified_items,
            evidence_cache,
            current_step,
            max_step,
            weak_evidence_threshold=weak_evidence_threshold,
            weak_evidence_min_count=weak_evidence_min_count,
            max_forced_answer_crops=max_forced_answer_crops,
        )
        if forced_items:
            if evidence_cache is not None:
                for item in forced_items:
                    evidence_cache.setdefault(item["crop_id"], {})["forced_tried"] = True

            forced_prompt = _read_prompt(
                cfg,
                "agent_snapshot_forced_answer_prompt_path",
                "agent_snapshot_forced_answer_prompt.txt",
            )
            forced_messages = _build_forced_answer_messages(
                question,
                question_type,
                forced_items,
                evidence_cache or {},
                forced_prompt,
            )

            def validate_forced(data):
                if not isinstance(data, dict) or not isinstance(data.get("crops"), list):
                    raise ValueError("Forced answer response must contain crops list")

            forced_response = _call_and_parse_json(
                send_generate_request,
                forced_messages,
                "snapshot forced answer verification",
                validate_fn=validate_forced,
                fallback_fn=lambda: {"crops": []},
                max_retry=5,
            )
            forced_answer_items = _normalize_forced_answer_response(forced_response, forced_items)
            details["forced_answer"] = {
                "requested_crop_ids": [item["crop_id"] for item in forced_items],
                "response": forced_response,
            }
            if forced_answer_items:
                verified_items.extend(forced_answer_items)
                details["crop_verification"].extend(
                    [
                        {
                            "crop_id": item["crop_id"],
                            "snapshot_id": item["snapshot_id"],
                            "snapshot_index": item["index"],
                            "evidence_region": item["evidence_region"],
                            "can_answer": item["can_answer"],
                            "answer": item["answer"],
                            "answer_evidence_strength": item["answer_evidence_strength"],
                            "source": "forced_answer",
                        }
                        for item in forced_answer_items
                    ]
                )

    answerable_items = [item for item in verified_items if item["can_answer"]]
    if answerable_items:
        answerable_items = sorted(
            answerable_items,
            key=lambda item: item["answer_evidence_strength"],
            reverse=True,
        )

        need_arbitration = (
            force_arbitration
            or len(answerable_items) > 1
            or question_type in HIGH_RISK_QUESTION_TYPES
        )
        if need_arbitration:
            arbitration_prompt = _read_prompt(
                cfg,
                "agent_snapshot_answer_arbitration_prompt_path",
                "agent_snapshot_answer_arbitration_prompt.txt",
            )
            arbitration_messages = _build_arbitration_messages(
                question,
                question_type,
                answerable_items,
                arbitration_prompt,
            )

            def validate_arbitration(data):
                if not isinstance(data, dict) or "supported" not in data:
                    raise ValueError("Arbitration response must contain supported")

            arbitration_response = _call_and_parse_json(
                send_generate_request,
                arbitration_messages,
                "snapshot answer arbitration",
                validate_fn=validate_arbitration,
                fallback_fn=lambda: {"supported": False, "selected_candidate_id": None, "final_answer": None},
                max_retry=5,
            )
            details["arbitration"] = arbitration_response

            selected_id = arbitration_response.get("selected_candidate_id")
            selected_item = next((item for item in answerable_items if item["crop_id"] == selected_id), None)
            final_answer = arbitration_response.get("final_answer")
            if arbitration_response.get("supported") and selected_item is not None and final_answer:
                selected_item = {**selected_item, "answer": final_answer}
                return _answer_result(selected_item, details)

            best_approach = _select_best_approach(verified_items, failed_approach_ids=failed_approach_ids)
            if best_approach is not None:
                return _approach_result(best_approach, details)
            return _frontier_result(details)

        return _answer_result(answerable_items[0], details)

    best_approach = _select_best_approach(verified_items, failed_approach_ids=failed_approach_ids)
    if best_approach is not None:
        return _approach_result(best_approach, details)

    return _frontier_result(details)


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
    send_generate_request = partial(send_generate_request_ori, config=vlm_cfg)
    prompt_path = cfg.get("agent_place_type_prompt_path", "src/agent/agent_place_type_prompt.txt")
    vf_cfg = cfg.get("visual_frontier_memory", {})
    frontier_place_cache = frontier_place_cache if frontier_place_cache is not None else {}

    min_conf = float(vf_cfg.get("place_confidence_threshold", 0.55))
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

    with open(prompt_path, "r") as f:
        sys_prompt = f.read().strip()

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
        content.append({"type": "text", "text": f"Frontier {fid}: "})
        content.append(format_image_content(frontier.feature))
        content.append({"type": "text", "text": "\n"})
        valid_pending.append((fid, frontier, cache_key))

    if not valid_pending:
        return frontier_place_types, frontier_place_cache

    message_text = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": content},
    ]

    try:
        response = json_parser.call_and_parse(send_generate_request, message_text, "frontier place type classification")
    except Exception as exc:
        logging.info(f"Frontier place type classification failed: {exc}")
        response = {}

    if isinstance(response, dict):
        items = response.get("frontiers", [])
    elif isinstance(response, list):
        items = response
    else:
        items = []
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

        raw_place_type = str(item.get("place_type", "unknown")).strip().lower()
        try:
            confidence = float(item.get("confidence", 0.0))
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

        place_type = raw_place_type

        entry = {
            "place_type": place_type,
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
            "place_type": place_type,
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


def select_frontiers(tsdf_planner,
                     task_cue_scores,
                     frontiers_next_pos,
                     active_scores=None,
                     active_weights=[1.0],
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
    """
        First usable selector:
        FinalScore = task_cue + (1 - task_cue) * active_value - geo_cost
        """
    if len(tsdf_planner.frontiers) == 0:
        return None, None

    cur_ids = [_frontier_id(f) for f in tsdf_planner.frontiers]

    # geo cost: distance from current selected frontier list is unavailable here,
    # so use neutral 0.0 unless you pass current pose in a later version.
    # If you want, add current voxel position and normalize distance to frontier.position.
    geo_cost = {fid: 0.0 for fid in cur_ids}

    if enable_penalty:
        # penalties
        behavior_penalties = compute_frontier_behavior_penalties(
            tsdf_planner.frontiers,
            frontiers_next_pos,
            decision_history or [],
            current_pos=current_pos,
        )
    else:
        behavior_penalties = {}

    best = None
    all_scores = {}
    alpha = 1.6 if active_scores is not None else 1.0
    gamma_active = 2
    w_osc = 0.45
    w_loop = 0.35
    w_low_progress = 0.30

    for frontier_idx, frontier in enumerate(tsdf_planner.frontiers):
        fid = _frontier_id(frontier)
        task_cue = float(np.clip(task_cue_scores.get(fid, 0.0), 0.0, 1.0))

        active_value = 0.
        if active_scores is not None:
            for active_score, active_weight in zip(active_scores, active_weights):
                active_value += float(active_score[fid] * active_weight)

        # penalties for the current frontier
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

        if visual_reject_score > 0.5:
            final_score = -1e9
        else:
            final_score = (
                    alpha * task_cue
                    + (1.0 - task_cue)**gamma_active * active_value
                    - geo_cost_weight * geo_cost[fid]
                    - w_osc * osc_penalty
                    - w_loop * loop_penalty
                    - w_low_progress * low_progress_penalty
            )

        item = {
            "frontier": frontier,
            "frontier_id": fid,
            "task_cue": float(task_cue),
            "active_value": float(active_value),
            "task_cue_active_combined": float(alpha * task_cue + (1.0 - task_cue)**gamma_active * active_value),
            "osc_penalty": float(osc_penalty),
            "loop_penalty": float(loop_penalty),
            "low_progress_penalty": float(low_progress_penalty),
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

        if best is None or item["final_score"] > best["final_score"]:
            best = item

    return best["frontier"], best["frontier_id"], all_scores


def agent_reactive_task_cue(question, tsdf_planner, cfg, vlm_cfg):
    send_generate_request = partial(send_generate_request_ori, config=vlm_cfg)

    sys_prompt_file = cfg.agent_reactive_task_cue_qwenvl_prompt_path if "Qwen" in vlm_cfg.model_name else cfg.agent_reactive_task_cue_prompt_path
    with open(sys_prompt_file, 'r') as f:
        sys_prompt = f.read().strip()

    # embed the user inputs to the prompts:
    content = []

    content += [
        {"type": "text", "text": f"Question: {question}\n"},
        {
            "type": "text",
            "text": "The followings are all the Frontiers:\n"
        }
    ]

    frontier_id_list = []
    for frontier in tsdf_planner.frontiers:
        frontier_id = 'F{}'.format(frontier.frontier_id)
        frontier_id_list.append(frontier_id)
        content.append({"type": "text", "text": f"Frontier {frontier_id} "})
        content.append(format_image_content(frontier.feature))
        content.append({"type": "text", "text": "\n"})

    message_text = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": content},
    ]

    for _ in range(5):
        try:
            response = json_parser.call_and_parse(send_generate_request, message_text, "reactive task cue scoring")
            response_keys = []
            for frontier in response["frontiers"]:
                response_keys.append(frontier["frontier_id"])
            if sorted(response_keys) == sorted(frontier_id_list):
                break
            else:
                raise ValueError
        except Exception as e:
            continue

    frontier_agent_scores = {}
    frontier_agent_reasons = {}
    for frontier in response["frontiers"]:
        frontier_agent_scores[frontier["frontier_id"]] = frontier["task_cue"]
        frontier_agent_reasons[frontier["frontier_id"]] = frontier["reason"]
    # fall BACK
    for frontier_id in frontier_id_list:
        if frontier_id not in frontier_agent_scores:
            frontier_agent_scores[frontier_id] = 0.0
            frontier_agent_reasons[frontier_id] = "remedy adding"
    assert sorted(list(frontier_agent_scores.keys())) == sorted(frontier_id_list)

    return frontier_agent_scores, frontier_agent_reasons


def agent_active_hidden_space(tsdf_planner, cfg, vlm_cfg):
    send_generate_request = partial(send_generate_request_ori, config=vlm_cfg)

    with open(cfg.agent_active_hidden_space_prompt_path, 'r') as f:
        sys_prompt = f.read().strip()

    # embed the user inputs to the prompts:
    content = []

    content += [
        {
            "type": "text",
            "text": "The followings are all the Frontiers:\n"
        }
    ]

    frontier_id_list = []
    for frontier in tsdf_planner.frontiers:
        frontier_id = 'F{}'.format(frontier.frontier_id)
        frontier_id_list.append(frontier_id)
        content.append({"type": "text", "text": f"Frontier {frontier_id} "})
        content.append(format_image_content(frontier.feature))
        content.append({"type": "text", "text": "\n"})

    message_text = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": content},
    ]

    response = json_parser.call_and_parse(send_generate_request, message_text, "active hidden_space scoring")

    frontier_agent_scores = {}
    frontier_agent_reasons = {}
    for frontier in response["frontiers"]:
        frontier_agent_scores[frontier["frontier_id"]] = frontier["hidden_space"]
        frontier_agent_reasons[frontier["frontier_id"]] = frontier["reason"]
    assert sorted(list(frontier_agent_scores.keys())) == sorted(frontier_id_list)

    return frontier_agent_scores, frontier_agent_reasons