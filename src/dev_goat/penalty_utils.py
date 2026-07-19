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
    score = (bad_ratio - progress_ratio) / max(bad_ratio, 1e-6)
    return float(np.clip(score, 0.0, 1.0))


def frontier_oscillation_penalty(candidate_pos, candidate_dir, history, region_radius=8.0):
    recent = _frontier_records(history, k=4)
    if len(recent) < 2:
        return 0.0

    penalty = 0.0
    prev = recent[-2]
    last = recent[-1]

    d_to_prev = _dist(candidate_pos, prev.get("end_pos"))
    d_to_last = _dist(candidate_pos, last.get("end_pos"))
    back_to_prev = _near_score(d_to_prev, region_radius)
    not_staying_last = 1.0 - _near_score(d_to_last, region_radius)
    penalty = max(penalty, back_to_prev * not_staying_last)

    if len(recent) >= 3:
        a, b, c = recent[-3], recent[-2], recent[-1]
        a_c_same = _near_score(_dist(a.get("end_pos"), c.get("end_pos")), region_radius)
        a_b_diff = 1.0 - _near_score(_dist(a.get("end_pos"), b.get("end_pos")), region_radius)
        cand_to_b = _near_score(_dist(candidate_pos, b.get("end_pos")), region_radius)
        penalty = max(penalty, a_c_same * a_b_diff * cand_to_b)

    last_move_dir = recent[-1].get("move_dir")
    reverse_dot = _dot(candidate_dir, last_move_dir)
    if reverse_dot is not None:
        reverse_score = np.clip((-reverse_dot - 0.2) / 0.8, 0.0, 1.0)
        penalty = max(penalty, 0.5 * reverse_score)

    return float(np.clip(penalty, 0.0, 1.0))


def frontier_loop_penalty(
    candidate_pos,
    history,
    k=10,
    region_radius=8.0,
    min_gap=2,
    min_path_len=8.0,
):
    recent = _frontier_records(history, k=k)
    if len(recent) < min_gap + 1:
        return 0.0

    penalty = 0.0
    for i, h in enumerate(recent[:-min_gap]):
        d = _dist(candidate_pos, h.get("end_pos"))
        near = _near_score(d, region_radius)
        path_since = _path_len(recent[i + 1:])
        path_score = np.clip(path_since / max(min_path_len, 1e-6), 0.0, 1.0)
        age_score = np.clip((len(recent) - i - min_gap) / max(len(recent), 1), 0.0, 1.0)
        penalty = max(penalty, near * path_score * age_score)

    return float(np.clip(penalty, 0.0, 1.0))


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

    stay_near_recent = max(
        _near_score(_dist(candidate_pos, h.get("end_pos")), region_radius)
        for h in recent
    )
    current_near = _near_score(_dist(candidate_pos, current_pos), region_radius)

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
    if current_pos is None and history:
        current_pos = history[-1].get("end_pos")

    penalties = {}
    for frontier, frontier_next_pos in zip(frontiers, frontiers_next_pos):
        fid = f"F{frontier.frontier_id}"
        if frontier_next_pos is None:
            penalties[fid] = {
                "oscillation": np.inf,
                "loop": np.inf,
                "low_progress": np.inf,
            }
            continue

        candidate_pos = _as_vec(frontier_next_pos)
        candidate_dir = _unit(candidate_pos - _as_vec(current_pos))

        penalties[fid] = {
            "oscillation": frontier_oscillation_penalty(candidate_pos, candidate_dir, history),
            "loop": frontier_loop_penalty(candidate_pos, history),
            "low_progress": frontier_low_progress_penalty(
                candidate_pos,
                candidate_dir,
                current_pos,
                history,
            ),
        }

    return penalties
