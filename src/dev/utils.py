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


class LLMJsonParser:
    def __init__(self, max_retry=2, verbose=True):
        self.max_retry = max_retry
        self.verbose = verbose

    def parse(self, text):
        """主入口：清洗 + 提取 + 解析"""
        cleaned = self._clean_text(text)
        json_str = self._extract_json(cleaned)
        json_str = self._light_fix(json_str)
        data = json.loads(json_str)
        # Qwen sometimes returns the frontier list directly:
        # [{"frontier_id": "F1", ...}, ...]
        # Normalize it to the expected schema.
        if isinstance(data, list):
            data = {"frontiers": data}
        return data

    def call_and_parse(self, llm_call_fn, prompt, task_name, validate_fn=None, fallback_fn=None):
        """
        llm_call_fn: function(prompt) -> str
        validate_fn: function(data) -> None (raise error if invalid)
        fallback_fn: function() -> dict
        """
        for i in range(self.max_retry + 1):
            output = llm_call_fn(prompt, task_name)

            try:
                data = self.parse(output)

                if validate_fn:
                    validate_fn(data)

                return data

            except Exception as e:
                if self.verbose:
                    print(f"[LLMJsonParser] Attempt {i+1} failed:", e)
                    print("Raw output:", output[:500])

                if i == self.max_retry:
                    if fallback_fn:
                        return fallback_fn()
                    raise e

        # 理论不会到这里
        raise RuntimeError("Unexpected parsing failure")

    # ---------- 内部函数 ----------

    def _clean_text(self, text):
        """去掉markdown等杂质"""
        text = text.strip()
        text = re.sub(r"```(?:json)?\s*", "", text)
        text = re.sub(r"```", "", text)
        return text.strip()

    def _extract_json(self, text):
        """提取第一个 JSON object 或 JSON array"""
        text = text.strip()

        # Fast path: the whole response is valid JSON.
        if (text.startswith("{") and text.endswith("}")) or (
            text.startswith("[") and text.endswith("]")
        ):
            return text

        # Prefer object if present.
        obj_start = text.find("{")
        arr_start = text.find("[")

        starts = [(idx, kind) for idx, kind in [(obj_start, "{"), (arr_start, "[")] if idx != -1]
        if not starts:
            raise ValueError("No JSON object or array found")

        start, kind = min(starts, key=lambda x: x[0])
        end_char = "}" if kind == "{" else "]"

        # Balanced extraction, safer than greedy regex.
        depth = 0
        in_string = False
        escape = False

        for i in range(start, len(text)):
            ch = text[i]

            if escape:
                escape = False
                continue

            if ch == "\\":
                escape = True
                continue

            if ch == '"':
                in_string = not in_string
                continue

            if in_string:
                continue

            if ch == kind:
                depth += 1
            elif ch == end_char:
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]

        raise ValueError("No complete JSON object or array found")

    def _light_fix(self, json_str):
        """轻量修复常见错误"""
        # 去掉多余逗号
        json_str = re.sub(r",\s*}", "}", json_str)
        json_str = re.sub(r",\s*]", "]", json_str)

        # 单引号转双引号（谨慎但实用）
        if json_str.count('"') < 2:
            json_str = json_str.replace("'", '"')

        return json_str


class LLMPlainTextParser:
    def __init__(self, max_retry=2, verbose=True):
        self.max_retry = max_retry
        self.verbose = verbose

    def call_and_parse(self, llm_call_fn, prompt, task_name, parse_fn=None):
        """
        llm_call_fn: function(prompt) -> str
        validate_fn: function(data) -> None (raise error if invalid)
        fallback_fn: function() -> dict
        """
        for i in range(self.max_retry + 1):
            full_response = llm_call_fn(prompt, task_name)
            if full_response is None:
                logging.info("Calling VLM fail. Retrying...")
                continue

            if parse_fn is not None:
                try:
                    response = parse_fn(full_response)
                    return response
                except Exception as e:
                    logging.info("Error")
                    continue

            return full_response

        # 理论不会到这里
        raise RuntimeError("Unexpected parsing failure")


def _json_default(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


# encode tensor images to base64 format
def encode_tensor2base64(img):
    img = Image.fromarray(img)
    buffer = BytesIO()
    img.save(buffer, format="PNG")
    buffer.seek(0)
    img_base64 = base64.b64encode(buffer.read()).decode("utf-8")
    return img_base64


def format_image_content(img):
    image_content = {
        "type": "image_url",
        "image_url": {
            "url": f"data:image/png;base64,{encode_tensor2base64(img)}",
            "detail": "high",
        },
    }
    return image_content


def overlay_masks(image, masks, labels, alpha=0.5):
    """
        image: (H, W, 3) uint8
        masks: list of (H, W) binary mask
        labels: list of str
        alpha: 透明度
        """

    vis = image.copy()
    H, W = image.shape[:2]

    labels = [str(i) for i in labels]

    random.seed(42)
    colors = [
        tuple([int(x) for x in np.random.randint(0, 255, 3)])
        for _ in range(len(masks))
    ]

    for i, mask in enumerate(masks):
        color = colors[i]

        # 确保 mask 是 bool
        mask = mask.astype(bool)

        # ===== 1. 叠加颜色 =====
        colored_mask = np.zeros_like(image, dtype=np.uint8)
        colored_mask[mask] = color

        vis = cv2.addWeighted(vis, 1.0, colored_mask, alpha, 0)

        # ===== 2. 画边界 =====
        contours, _ = cv2.findContours(
            mask.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        cv2.drawContours(vis, contours, -1, color, 2)

        # ===== 3. 计算中心点 =====
        ys, xs = np.where(mask)
        if len(xs) == 0:
            continue
        cx = int(xs.mean())
        cy = int(ys.mean())

        # ===== 4. 画 label =====
        label = labels[i]

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 1

        (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)

        # padding
        pad = 4

        # 框大小
        box_w = text_w + 2 * pad
        box_h = text_h + 2 * pad

        # 左上角坐标（以中心为基准）
        x1 = cx - box_w // 2
        y1 = cy - box_h // 2
        x2 = x1 + box_w
        y2 = y1 + box_h

        # ===== 画白底 =====
        cv2.rectangle(
            vis,
            (x1, y1),
            (x2, y2),
            (255, 255, 255),  # 白色填充
            -1,
        )

        # ===== 画彩色边框 =====
        cv2.rectangle(
            vis,
            (x1, y1),
            (x2, y2),
            color,
            2,
        )

        # ===== 画数字（同mask颜色）=====
        cv2.putText(
            vis,
            label,
            (x1 + pad, y2 - pad),
            font,
            font_scale,
            color,
            thickness,
            cv2.LINE_AA,
        )

    return vis


def draw_top_down_map(
        tsdf_planner,
        pts,
        cur_point,
        angle,
        pts_voxels_seq,
        draw_frontiers=True
        ):
    # Plot
    fig = None
    h, w = tsdf_planner._tsdf_vol_cpu.shape[:2]
    h = 8 * h / w
    arr_scale = (
            0.1 / tsdf_planner._voxel_size
    )  # when for default voxel size=0.1m, the unit length is 1

    fig, ax1 = plt.subplots(figsize=(8, h))

    ft_map = np.zeros(
        (tsdf_planner._tsdf_vol_cpu.shape[0], tsdf_planner._tsdf_vol_cpu.shape[1], 3),
        dtype=np.uint8,
    ) + np.asarray([[[255, 255, 255]]], dtype=np.uint8)

    _, unoccupied_high = tsdf_planner.get_island_around_pts(pts, height=1.8)
    obstacle_map = tsdf_planner.get_obstacle_map(height=1.8)
    # convolution to get the obstacles together with surroundings
    kernel_size = int(0.3 / tsdf_planner._voxel_size)
    kernel = np.ones((kernel_size, kernel_size))
    obstacle_map_convolved = ndimage.convolve(
        obstacle_map.astype(float), kernel, mode="constant", cval=0.0
    )

    # assign colors to the map
    ft_map[unoccupied_high > 0] = [200, 200, 200]  # gray
    ft_map[(tsdf_planner.unexplored == 0) & (unoccupied_high > 0)] = [194, 246, 198]  # green
    ft_map[
        (obstacle_map_convolved > 0)
        & (obstacle_map_convolved < kernel_size ** 2 / 2)
        ] = [100, 100, 100]
    ft_map[(obstacle_map_convolved >= kernel_size ** 2 / 2)] = [0, 0, 0]

    ax1.imshow(ft_map)
    ax1.axis("off")

    agent_orientation = tsdf_planner.rad2vector(angle)

    ax1.scatter(
        cur_point[1],
        cur_point[0],
        c=(23 / 255, 188 / 255, 243 / 255),
        s=400,
        label="current",
        zorder=3
    )
    end_x, end_y = (
        cur_point[1] + agent_orientation[1] * 5 * arr_scale,
        cur_point[0] + agent_orientation[0] * 5 * arr_scale,
    )
    ax1.plot(
        [cur_point[1], end_x],
        [cur_point[0], end_y],
        color="black",
        linewidth=5 * arr_scale,
        zorder=3
    )

    # draw track
    # 黑色底线（增强对比）
    ax1.plot(
        pts_voxels_seq[:, 1],
        pts_voxels_seq[:, 0],
        linewidth=4,
        color=(0, 0, 0),
        zorder=1
    )

    # 橙色主线
    ax1.plot(
        pts_voxels_seq[:, 1],
        pts_voxels_seq[:, 0],
        linewidth=2,
        color=(1.0, 140 / 255, 0),
        zorder=2
    )

    # draw track step label
    for i, pt in enumerate(pts_voxels_seq):
        y, x = pt[0], pt[1]

        ax1.text(
            x,
            y,
            f"T{i}",
            color="black",
            fontsize=7,
            ha="center",
            va="center",
            zorder=6,
            bbox=dict(
                boxstyle="circle,pad=0.18",  # 🔥 小圆关键参数
                facecolor="white",
                edgecolor="black",
                linewidth=1.2,
            ),
        )
    if draw_frontiers:
        for frontier in tsdf_planner.frontiers:
            ax1.scatter(
                frontier.position[1], frontier.position[0], color="m", s=30, alpha=1, zorder=3
            )
            normal = frontier.orientation
            dx, dy = normal * 10 * arr_scale
            arrow = FancyArrowPatch(
                posA=(frontier.position[1], frontier.position[0]),
                posB=(frontier.position[1] + dy, frontier.position[0] + dx),
                arrowstyle=f"Simple, tail_width={0.5}, head_width={5}, head_length={5}",
                linewidth=3,
                color="m",
                mutation_scale=1,
                zorder=4
            )

            ax1.add_patch(arrow)

            # draw frontier label
            offset = 2  # 避免遮挡箭头
            lx = frontier.position[1] + offset
            ly = frontier.position[0] + offset

            ax1.text(
                lx,
                ly,
                f"F{frontier.frontier_id}",
                color="m",
                fontsize=7,
                ha="center",
                va="center",
                zorder=6,
                bbox=dict(
                    boxstyle="circle,pad=0.18",  # 🔥 小圆
                    facecolor="white",
                    edgecolor="m",
                    linewidth=1.2,
                ),
            )
    return fig


def draw_bbox_on_image(image, bbox, label=None, color=(0, 0, 255), thickness=3):
    """
    image: np.ndarray, RGB or BGR image, shape (H, W, 3)
    bbox: [x1, y1, x2, y2]
    label: optional text shown above the box
    color: box color
    thickness: box thickness
    """
    vis = image.copy()
    h, w = vis.shape[:2]

    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    x1 = max(0, min(x1, w - 1))
    x2 = max(0, min(x2, w - 1))
    y1 = max(0, min(y1, h - 1))
    y2 = max(0, min(y2, h - 1))

    cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)

    if label is not None:
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        text_thickness = 2
        (tw, th), baseline = cv2.getTextSize(str(label), font, font_scale, text_thickness)

        text_x = x1
        text_y = max(0, y1 - th - baseline - 4)

        cv2.rectangle(
            vis,
            (text_x, text_y),
            (text_x + tw + 6, text_y + th + baseline + 6),
            color,
            -1,
        )
        cv2.putText(
            vis,
            str(label),
            (text_x + 3, text_y + th + 3),
            font,
            font_scale,
            (255, 255, 255),
            text_thickness,
            cv2.LINE_AA,
        )

    return vis


def send_generate_request_ori(
        messages,
        task_name,
        config=None,
):
    client = OpenAI(api_key=config.api_key, base_url=config.base_url)
    api_params = dict(temperature=config.temperature,
                      top_p=config.top_p,
                      max_tokens=config.max_tokens)

    try:
        print(f"🔍 Calling model {config.model_name} for {task_name} ...")
        response = client.chat.completions.create(
            model=config.model_name,
            messages=messages,
            **api_params
        )
        # print(f"Received response: {response.choices[0].message}")

        # Extract the response content
        if response.choices and len(response.choices) > 0:
            return response.choices[0].message.content
        else:
            print(f"Unexpected response format: {response}")
            return None
    except openai.RateLimitError as e:
        logging.info("Rate limit error,")
    except Exception as e:
        logging.info(f"Request failed: {e}")
        time.sleep(60)
    return None



