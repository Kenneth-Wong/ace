import numpy as np


def _as_vec(x, dim=2):
    if x is None:
        return None
    v = np.asarray(x, dtype=float)
    return v[:dim]


def _unit(x, dim=2):
    v = _as_vec(x, dim=dim)
    if v is None:
        return None
    n = np.linalg.norm(v)
    if n < 1e-6:
        return None
    return v / n


def _dist(a, b, dim=2):
    a = _as_vec(a, dim=dim)
    b = _as_vec(b, dim=dim)
    if a is None or b is None:
        return None
    return float(np.linalg.norm(a - b))


def _dot(a, b, dim=2):
    a = _unit(a, dim=dim)
    b = _unit(b, dim=dim)
    if a is None or b is None:
        return None
    return float(np.clip(np.dot(a, b), -1.0, 1.0))


def _frontier_records(history, k=None, require_observed=False):
    records = [h for h in history if h.get("chosen_type") == "frontier"]
    if require_observed:
        records = [h for h in records if h.get("observation_recorded")]
    return records[-k:] if k is not None else records


def _near_score(d, radius):
    """
    0 when far, close to 1 when distance is 0.
    """
    if d is None:
        return 0.0
    return float(np.exp(-((d / max(radius, 1e-6)) ** 2)))


def _path_len(records):
    total = 0.0
    for h in records:
        d = _dist(h.get("start_pos"), h.get("end_pos"))
        if d is not None:
            total += d
    return float(total)


def _recent_low_progress_score(history, k=4, min_path_len=10.0, bad_ratio=0.35):
    recent = _frontier_records(history, k=k)
    if len(recent) < 2:
        return 0.0

    path_len = _path_len(recent)
    net_disp = _dist(recent[0].get("start_pos"), recent[-1].get("end_pos"))

    if net_disp is None or path_len < min_path_len:
        return 0.0

    progress_ratio = net_disp / (path_len + 1e-6)

    # ratio <= bad_ratio => high penalty
    score = (bad_ratio - progress_ratio) / max(bad_ratio, 1e-6)
    return float(np.clip(score, 0.0, 1.0))


def frontier_low_progress_penalty(
    candidate_pos,
    candidate_dir,
    current_pos,
    history,
    region_radius=8.0,
):
    global_low_progress = _recent_low_progress_score(history)
    if global_low_progress <= 0.0:
        return 0.0

    recent = _frontier_records(history, k=4)
    if not recent:
        return 0.0

    # 1. Candidate remains close to recent chosen frontier regions.
    stay_near_recent = max(
        _near_score(_dist(candidate_pos, h.get("end_pos")), region_radius)
        for h in recent
    )

    # 2. Candidate is close to current position, likely not breaking out.
    current_near = _near_score(_dist(candidate_pos, current_pos), region_radius)

    # 3. Candidate points against recent net motion.
    net_motion = None
    if len(recent) >= 2:
        start = _as_vec(recent[0].get("start_pos"))
        end = _as_vec(recent[-1].get("end_pos"))
        if start is not None and end is not None:
            net_motion = end - start

    reverse_score = 0.0
    reverse_dot = _dot(candidate_dir, net_motion)
    if reverse_dot is not None:
        reverse_score = np.clip((-reverse_dot - 0.2) / 0.8, 0.0, 1.0)

    local_badness = max(stay_near_recent, current_near, 0.7 * reverse_score)

    return float(np.clip(global_low_progress * local_badness, 0.0, 1.0))


def compute_frontier_behavior_penalties(
    frontiers,
    frontiers_next_pos,
    history,
    current_pos=None,
):
    """
    Returns:
        {
            "F1": {
                "oscillation": 0.0-1.0,
                "loop": 0.0-1.0,
                "low_progress": 0.0-1.0,
                "reflection": 0.0-1.0,
            },
            ...
        }

    reflection_scores is optional:
        {"F1": 0.2, "F2": 0.8}
    where higher means stronger VLM-suggested suppression.
    """
    if current_pos is None and history:
        current_pos = history[-1].get("end_pos")

    penalties = {}

    for frontier, frontier_next_pos in zip(frontiers, frontiers_next_pos):
        # frontier_next_pos可能为空，赋予-inf惩罚
        fid = f"F{frontier.frontier_id}"

        if frontier_next_pos is None:
            penalties[fid] = {
                "oscillation": np.inf,
                "loop": np.inf,
                "low_progress": np.inf,
                "reflection": np.inf,
            }
            continue

        candidate_pos = _as_vec(frontier_next_pos) #_as_vec(frontier.position)

        # candidate_dir = _unit(getattr(frontier, "orientation", None))
        # if candidate_dir is None and current_pos is not None:
        candidate_dir = _unit(candidate_pos - _as_vec(current_pos))

        low_prog = frontier_low_progress_penalty(
            candidate_pos,
            candidate_dir,
            current_pos,
            history,
        )

        penalties[fid] = {
            "low_progress": low_prog,
        }

    return penalties
