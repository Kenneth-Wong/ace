import numpy as np
from PIL import Image
import habitat_sim
from habitat_sim.utils.common import quat_to_angle_axis, quat_from_coeffs
import quaternion
import traceback
import logging


def log_exception(e):
    """Logs an exception with traceback information."""
    tb = traceback.extract_tb(e.__traceback__)
    for frame in tb:
        logging.error(f"Exception in {frame.filename} at line {frame.lineno}")
    logging.error(f"Error: {e}")


def resize_image(image, target_h, target_w):
    # image: np.array, h, w, c
    image = Image.fromarray(image)
    image = image.resize((target_w, target_h))
    return np.array(image)


def rgba2rgb(rgba, background=(255, 255, 255)):
    row, col, ch = rgba.shape

    if ch == 3:
        return rgba

    assert ch == 4, "RGBA image has 4 channels."

    rgb = np.zeros((row, col, 3), dtype="float32")
    r, g, b, a = rgba[:, :, 0], rgba[:, :, 1], rgba[:, :, 2], rgba[:, :, 3]

    a = np.asarray(a, dtype="float32") / 255.0

    R, G, B = background

    rgb[:, :, 0] = r * a + (1.0 - a) * R
    rgb[:, :, 1] = g * a + (1.0 - a) * G
    rgb[:, :, 2] = b * a + (1.0 - a) * B

    return np.asarray(rgb, dtype="uint8")


def get_pts_angle_aeqa(init_pts, init_quat):
    pts = np.asarray(init_pts)

    init_quat = quaternion.quaternion(*init_quat)
    angle, axis = quat_to_angle_axis(init_quat)
    angle = angle * axis[1] / np.abs(axis[1])

    return pts, angle


def get_pts_angle_goatbench(init_pos, init_rot):
    pts = np.asarray(init_pos)

    init_quat = quat_from_coeffs(init_rot)
    angle, axis = quat_to_angle_axis(init_quat)
    angle = angle * axis[1] / np.abs(axis[1])

    return pts, angle


def calc_agent_subtask_distance(curr_pts, viewpoints, pathfinder):
    # calculate the distance to the nearest view point
    all_distances = []
    for viewpoint in viewpoints:
        path = habitat_sim.ShortestPath()
        path.requested_start = curr_pts
        path.requested_end = viewpoint
        found_path = pathfinder.find_path(path)
        if not found_path:
            all_distances.append(np.inf)
        else:
            all_distances.append(path.geodesic_distance)
    return min(all_distances)


def prepare_goatbench_navigation_goals(
    scene_name,
    episode,
    all_navigation_goals,
):
    # filter the task
    # code borrowed from goatbench
    filtered_tasks = []
    for goal in episode["tasks"]:
        goal_type = goal[1]
        goal_category = goal[0]
        goal_inst_id = goal[2]

        dset_same_cat_goals = [
            x
            for x in all_navigation_goals.values()
            if x[0]["object_category"] == goal_category
        ]

        if goal_type == "description":
            goal_inst = [
                x for x in dset_same_cat_goals[0] if x["object_id"] == goal_inst_id
            ]
            if len(goal_inst[0]["lang_desc"].split(" ")) <= 55:
                filtered_tasks.append(goal)
        else:
            filtered_tasks.append(goal)

    all_subtask_goals = []
    all_subtask_goal_types = []
    for goal in filtered_tasks:
        goal_type = goal[1]
        goal_category = goal[0]
        goal_inst_id = goal[2]

        all_subtask_goal_types.append(goal_type)

        dset_same_cat_goals = [
            x
            for x in all_navigation_goals.values()
            if x[0]["object_category"] == goal_category
        ]
        children_categories = dset_same_cat_goals[0][0]["children_object_categories"]
        for child_category in children_categories:
            goal_key = f"{scene_name}.basis.glb_{child_category}"
            if goal_key not in all_navigation_goals:
                print(f"!!! {goal_key} not in navigation_goals")
                continue
            print(f"!!! {goal_key} added")
            dset_same_cat_goals[0].extend(all_navigation_goals[goal_key])

        assert (
            len(dset_same_cat_goals) == 1
        ), f"more than 1 goal categories for {goal_category}"

        if goal_type == "object":
            all_subtask_goals.append(dset_same_cat_goals[0])
        else:
            goal_inst = [
                x for x in dset_same_cat_goals[0] if x["object_id"] == goal_inst_id
            ]
            all_subtask_goals.append(goal_inst)

    return all_subtask_goal_types, all_subtask_goals
