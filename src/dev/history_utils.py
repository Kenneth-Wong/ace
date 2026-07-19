import json
import re
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import scipy.ndimage as ndimage
from matplotlib.patches import FancyArrowPatch
import cv2
from io import BytesIO
import base64
import random
import openai
from openai import OpenAI
import logging
import time


def _as_vec(x):
    if x is None:
        return None
    return np.asarray(x, dtype=float)


def _dist(a, b):
    a, b = _as_vec(a), _as_vec(b)
    if a is None or b is None:
        return None
    return float(np.linalg.norm(a - b))


def _dot(a, b):
    a, b = _as_vec(a), _as_vec(b)
    if a is None or b is None:
        return None
    return float(np.dot(a, b))


def _frontier_records(history, k=None, require_observed=False):
    records = [h for h in history if h.get("chosen_type") == "frontier"]
    if require_observed:
        records = [h for h in records if h.get("observation_recorded")]
    return records[-k:] if k is not None else records


def same_region(pos_a, pos_b, threshold=8.0):
    d = _dist(pos_a, pos_b)
    return d is not None and d <= threshold


def is_oscillating(history, region_threshold=8.0):
    recent = _frontier_records(history, k=4)
    if len(recent) < 4:
        return False

    a, b, c, d = recent
    return (
        same_region(a.get("chosen_pos"), c.get("chosen_pos"), region_threshold)
        and same_region(b.get("chosen_pos"), d.get("chosen_pos"), region_threshold)
        and not same_region(a.get("chosen_pos"), b.get("chosen_pos"), region_threshold)
    )


def low_progress(history, k=4, min_path_len=10.0, max_progress_ratio=0.35):
    recent = _frontier_records(history, k=k)
    if len(recent) < 2:
        return False

    move_dists = []
    for h in recent:
        d = _dist(h.get("start_pos"), h.get("end_pos"))
        if d is not None:
            move_dists.append(d)

    path_len = float(sum(move_dists))
    net_disp = _dist(recent[0].get("start_pos"), recent[-1].get("end_pos"))
    if net_disp is None:
        return False

    progress_ratio = net_disp / (path_len + 1e-6)
    return path_len >= min_path_len and progress_ratio <= max_progress_ratio


def low_information_gain(history, k=4, gain_threshold=30):
    recent = _frontier_records(history, k=k, require_observed=True)
    if len(recent) < k:
        return False

    total_gain = sum(max(0, h.get("observed_explored_area_gain") or 0) for h in recent)
    return total_gain <= gain_threshold


def repeated_low_gain_region(history, k=6, region_threshold=8.0, min_count=2, avg_gain_threshold=15):
    recent = _frontier_records(history, k=k, require_observed=True)
    if len(recent) < min_count:
        return False

    for i, center in enumerate(recent):
        cluster = [
            h for h in recent
            if same_region(center.get("chosen_pos"), h.get("chosen_pos"), region_threshold)
        ]
        if len(cluster) >= min_count:
            avg_gain = np.mean([max(0, h.get("observed_explored_area_gain") or 0) for h in cluster])
            if avg_gain <= avg_gain_threshold:
                return True

    return False


def backtracking(history, k=4, dot_threshold=-0.5):
    recent = _frontier_records(history, k=k)
    if len(recent) < 2:
        return False

    dots = []
    for prev, cur in zip(recent[:-1], recent[1:]):
        v = _dot(prev.get("move_dir"), cur.get("move_dir"))
        if v is not None:
            dots.append(v)

    return any(v <= dot_threshold for v in dots)


def frontier_opposes_recent_motion(history, dot_threshold=-0.5):
    recent = _frontier_records(history, k=2)
    if len(recent) < 2:
        return False

    last_move_dir = recent[-2].get("move_dir")
    cur_frontier_dir = recent[-1].get("chosen_frontier_dir")
    v = _dot(last_move_dir, cur_frontier_dir)
    return v is not None and v <= dot_threshold


def compute_reflection_triggers(history):
    triggers = {
        "oscillation": is_oscillating(history),
        "low_progress": low_progress(history),
        "low_information_gain": low_information_gain(history),
        "repeated_low_gain_region": repeated_low_gain_region(history),
        "backtracking": backtracking(history),
        "frontier_opposes_recent_motion": frontier_opposes_recent_motion(history),
    }
    return triggers

def decide_trigger_from_metric(cfg, decision_history):
    pass