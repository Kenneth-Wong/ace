"""
End-to-end minimal pipeline:
1) Stitch N photos -> equirect-like panorama using OpenCV Stitcher
2) Sample panorama into perspective "strips" (by yaw) for VLM analysis
3) VLM returns a label per strip (JSON). (This script includes a placeholder VLM.)
4) Merge consecutive strips with same label (+ optional smoothing)
5) Export each merged functional region as a perspective image

Dependencies:
  pip install opencv-python numpy

Usage examples:
  # 1) Stitch + sample strips (produces panorama.jpg + views/*.jpg + views/strip_views_meta.json)
  python pano_functional_regions.py stitch-and-sample --images_glob "images/*.jpg"

  # 2) After you run VLM externally and produce views/strip_labels.json, merge+export
  python pano_functional_regions.py merge-and-export --pano "panorama.jpg" --labels_json "views/strip_labels.json"

  # 3) One-shot with placeholder VLM (not real): stitch + sample + label + export
  python pano_functional_regions.py full-demo --images_glob "images/*.jpg"
"""

import argparse
import glob
import json
import math
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


# -----------------------------
# Utilities
# -----------------------------
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def crop_black_border(img: np.ndarray, tol: int = 5) -> np.ndarray:
    """Crop black border from stitched panorama."""
    if img is None or img.size == 0:
        return img
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = gray > tol
    if not np.any(mask):
        return img
    ys, xs = np.where(mask)
    y0, y1 = ys.min(), ys.max()
    x0, x1 = xs.min(), xs.max()
    return img[y0 : y1 + 1, x0 : x1 + 1]


def deg2rad(x: float) -> float:
    return x * math.pi / 180.0


def circular_distance_deg(a: float, b: float) -> float:
    """distance on circle [0,360)."""
    d = (a - b) % 360.0
    return min(d, 360.0 - d)


def clamp_int(v: float, lo: int, hi: int) -> int:
    return int(max(lo, min(hi, round(v))))


# -----------------------------
# 1) Stitching with OpenCV
# -----------------------------
def stitch_panorama(
    imgs,
    mode: str = "PANORAMA",
    max_side: int = 1600,
    pano_confidence_thresh: float = 0.6,
    out_path: str = "panorama.jpg",
    crop_border: bool = True,
) -> np.ndarray:
    imgs_proc = []
    for p in imgs:
        if isinstance(p, str):
            im = cv2.imread(p, cv2.IMREAD_COLOR)
        else:
            im = p
        # optional downscale for stability/speed
        h, w = im.shape[:2]
        s = min(1.0, max_side / max(h, w))
        if s < 1.0:
            im = cv2.resize(im, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        imgs_proc.append(im)
    imgs = imgs_proc
    if len(imgs) < 2:
        raise RuntimeError("Need at least 2 valid images to stitch.")

    stitcher_mode = cv2.Stitcher_PANORAMA if mode.upper() == "PANORAMA" else cv2.Stitcher_SCANS
    stitcher = cv2.Stitcher_create(stitcher_mode)

    # Some setters may not exist depending on OpenCV build
    try:
        stitcher.setPanoConfidenceThresh(float(pano_confidence_thresh))
    except Exception:
        pass
    try:
        stitcher.setWaveCorrection(True)
    except Exception:
        pass

    status, pano = stitcher.stitch(imgs)
    if status != cv2.Stitcher_OK:
        raise RuntimeError(f"OpenCV stitch failed, status={status}. Try mode=SCANS or more overlap.")

    if crop_border:
        pano = crop_black_border(pano)

    cv2.imwrite(out_path, pano)
    return pano


# -----------------------------
# 2) Panorama -> perspective views (yaw strips)
# -----------------------------
@dataclass
class ViewMeta:
    yaw_deg: float
    pitch_deg: float
    fov_deg: float
    out_w: int
    out_h: int


def rotation_matrix_yaw_pitch(yaw: float, pitch: float) -> np.ndarray:
    """
    World axes convention:
      +Y up, +Z forward (theta=0), +X right.
    yaw: rotation around Y
    pitch: rotation around X
    """
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)

    R_yaw = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    R_pitch = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)
    return R_pitch @ R_yaw


def pano_to_perspective(pano_bgr: np.ndarray, meta: ViewMeta) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Sample an equirectangular-like panorama into a perspective view.
    Returns view_bgr and mapping (map_x, map_y) for potential backprojection.
    """
    H, W = pano_bgr.shape[:2]
    out_w, out_h = meta.out_w, meta.out_h
    yaw = deg2rad(meta.yaw_deg)
    pitch = deg2rad(meta.pitch_deg)
    fov = deg2rad(meta.fov_deg)

    fx = (out_w / 2.0) / math.tan(fov / 2.0)
    fy = fx
    cx = (out_w - 1) / 2.0
    cy = (out_h - 1) / 2.0

    jj, ii = np.meshgrid(np.arange(out_w), np.arange(out_h))
    x = (jj - cx) / fx
    y = (ii - cy) / fy
    z = np.ones_like(x)
    d_cam = np.stack([x, y, z], axis=-1).astype(np.float64)
    d_cam /= (np.linalg.norm(d_cam, axis=-1, keepdims=True) + 1e-9)

    R = rotation_matrix_yaw_pitch(yaw, pitch)
    d_world = d_cam @ R.T  # row vectors

    theta = np.arctan2(d_world[..., 0], d_world[..., 2])  # [-pi, pi]
    phi = np.arcsin(np.clip(d_world[..., 1], -1.0, 1.0))  # [-pi/2, pi/2]

    u = (theta + math.pi) / (2 * math.pi) * W
    v = (phi + (math.pi / 2)) / math.pi * H

    map_x = u.astype(np.float32)
    map_y = v.astype(np.float32)

    view_bgr = cv2.remap(
        pano_bgr,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_WRAP,  # horizontal wrap
    )
    mapping = {"map_x": map_x, "map_y": map_y, "pano_W": np.array([W]), "pano_H": np.array([H])}
    return view_bgr, mapping


def sample_strip_views(
    pano_bgr: np.ndarray,
    out_dir: str = "views",
    strip_deg: float = 10.0,
    pitch_deg: float = 0.0,
    fov_deg: float = 60.0,
    view_size: int = 1024,
) -> List[Dict[str, Any]]:
    """
    Sample the panorama into a set of perspective views, one per yaw-strip center.
    Returns metadata list for all views.
    """
    ensure_dir(out_dir)
    metas: List[Dict[str, Any]] = []

    # strip centers: 0, strip, 2*strip, ...
    n = int(round(360.0 / strip_deg))
    for i in range(n):
        yaw_center = (i * strip_deg) % 360.0
        meta = ViewMeta(
            yaw_deg=yaw_center,
            pitch_deg=pitch_deg,
            fov_deg=fov_deg,
            out_w=view_size,
            out_h=view_size,
        )
        view, _ = pano_to_perspective(pano_bgr, meta)
        fn = f"strip_{i:03d}_yaw{yaw_center:.1f}.jpg"
        path = os.path.join(out_dir, fn)
        cv2.imwrite(path, view)

        metas.append(
            {
                "strip_index": i,
                "yaw_center": yaw_center,
                "strip_deg": strip_deg,
                "pitch_deg": pitch_deg,
                "fov_deg": fov_deg,
                "view_size": view_size,
                "view_path": path,
            }
        )

    meta_path = os.path.join(out_dir, "strip_views_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({"strip_deg": strip_deg, "views": metas}, f, ensure_ascii=False, indent=2)

    return metas


# -----------------------------
# 3) VLM labeling (placeholder) + IO
# -----------------------------
DEFAULT_LABELS = [
    "living_room",
    "dining",
    "tea_room",
    "kitchen",
    "corridor",
    "bathroom",
    "bedroom",
    "other",
]


def vlm_label_placeholder(view_bgr: np.ndarray) -> Tuple[str, float]:
    """
    Placeholder VLM:
    - This is NOT a real VLM.
    - It returns 'other' always, to let you run the pipeline end-to-end.
    Replace this with your actual VLM call.
    """
    return "other", 0.5


def label_views_with_vlm_placeholder(
    views_meta: List[Dict[str, Any]],
    out_labels_json: str = "views/strip_labels.json",
) -> Dict[str, Any]:
    results = []
    for m in views_meta:
        img = cv2.imread(m["view_path"], cv2.IMREAD_COLOR)
        if img is None:
            label, conf = "other", 0.0
        else:
            label, conf = vlm_label_placeholder(img)

        results.append(
            {
                "strip_index": m["strip_index"],
                "yaw_center": m["yaw_center"],
                "label": label,
                "conf": float(conf),
            }
        )

    payload = {"labels": results}
    ensure_dir(os.path.dirname(out_labels_json) or ".")
    with open(out_labels_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return payload


# -----------------------------
# 4) Merge strips into functional regions
# -----------------------------
def smooth_labels_majority(
    seq: List[Dict[str, Any]],
    window: int = 3,
) -> List[Dict[str, Any]]:
    """
    Simple smoothing on circular sequence:
    replace each label by majority label in its neighborhood (size=window).
    window should be odd (3,5,...). If <=1, no smoothing.
    """
    if window <= 1:
        return seq
    if window % 2 == 0:
        window += 1
    half = window // 2
    n = len(seq)
    out = []
    for i in range(n):
        votes: Dict[str, float] = {}
        for k in range(-half, half + 1):
            j = (i + k) % n
            lab = seq[j]["label"]
            w = seq[j].get("conf", 1.0)
            votes[lab] = votes.get(lab, 0.0) + float(w)
        new_label = max(votes.items(), key=lambda x: x[1])[0]
        out.append({**seq[i], "label_smoothed": new_label})
    return out


def merge_strips_to_regions(
    strip_labels: List[Dict[str, Any]],
    strip_deg: float,
    conf_thr: float = 0.3,
    smooth_window: int = 3,
    use_smoothed: bool = True,
) -> List[Dict[str, Any]]:
    """
    Merge consecutive strips with same label into regions on circular yaw.
    Output regions with yaw_start/yaw_end in degrees (0..360), may wrap.
    """
    # sort by strip_index
    strip_labels = sorted(strip_labels, key=lambda x: x["strip_index"])
    # ensure length matches 360/strip_deg ideally, but we don't hard require.

    # threshold low-confidence as 'other'
    normalized = []
    for s in strip_labels:
        lab = s["label"]
        conf = float(s.get("conf", 1.0))
        if conf < conf_thr:
            lab = "other"
        normalized.append({**s, "label": lab, "conf": conf})

    smoothed = smooth_labels_majority(normalized, window=smooth_window)
    # choose which label to merge on
    key = "label_smoothed" if use_smoothed else "label"

    n = len(smoothed)
    if n == 0:
        return []

    # Merge on circular sequence: find a break point where label changes to start merging
    labels_seq = [smoothed[i][key] for i in range(n)]
    # pick start where label differs from previous
    start = 0
    for i in range(n):
        if labels_seq[i] != labels_seq[i - 1]:
            start = i
            break

    regions = []
    cur_label = labels_seq[start]
    cur_inds = [smoothed[start]["strip_index"]]
    cur_confs = [float(smoothed[start].get("conf", 1.0))]

    def region_from_inds(label: str, inds: List[int], confs: List[float]) -> Dict[str, Any]:
        # yaw range as [start, end) based on strip index * strip_deg
        inds_sorted = sorted(inds)
        yaw_start = (inds_sorted[0] * strip_deg) % 360.0
        yaw_end = ((inds_sorted[-1] + 1) * strip_deg) % 360.0  # end is next strip boundary
        conf_mean = float(np.mean(confs)) if confs else 0.0
        return {
            "label": label,
            "strip_indices": inds_sorted,
            "yaw_start_deg": yaw_start,
            "yaw_end_deg": yaw_end,  # if yaw_start > yaw_end => wraps
            "conf_mean": conf_mean,
        }

    # iterate from start+1 ... start+n-1 circularly
    for t in range(1, n):
        i = (start + t) % n
        lab = labels_seq[i]
        idx = smoothed[i]["strip_index"]
        conf = float(smoothed[i].get("conf", 1.0))
        if lab == cur_label:
            cur_inds.append(idx)
            cur_confs.append(conf)
        else:
            regions.append(region_from_inds(cur_label, cur_inds, cur_confs))
            cur_label = lab
            cur_inds = [idx]
            cur_confs = [conf]

    regions.append(region_from_inds(cur_label, cur_inds, cur_confs))

    # optional: merge first and last if same label (can happen after circular merge)
    if len(regions) >= 2 and regions[0]["label"] == regions[-1]["label"]:
        merged = {
            "label": regions[0]["label"],
            "strip_indices": sorted(regions[-1]["strip_indices"] + regions[0]["strip_indices"]),
            "yaw_start_deg": regions[-1]["yaw_start_deg"],
            "yaw_end_deg": regions[0]["yaw_end_deg"],
            "conf_mean": float(np.mean([regions[-1]["conf_mean"], regions[0]["conf_mean"]])),
        }
        regions = [merged] + regions[1:-1]

    return regions


# -----------------------------
# 5) Export each functional region as an image
# -----------------------------
def export_regions_as_perspective(
    pano_bgr: np.ndarray,
    regions: List[Dict[str, Any]],
    out_dir: str = "regions_out",
    pitch_deg: float = 0.0,
    view_h: int = 1024,
    min_fov_deg: float = 45.0,
    max_fov_deg: float = 120.0,
    fov_margin_deg: float = 10.0,
) -> List[Dict[str, Any]]:
    """
    Export each region as a perspective view:
      yaw_center = middle of region
      fov = region width (+ margin), clamped
    Regions may wrap (yaw_start > yaw_end).
    """
    ensure_dir(out_dir)
    exports = []

    for ridx, r in enumerate(regions):
        label = r["label"]
        ys = float(r["yaw_start_deg"])
        ye = float(r["yaw_end_deg"])

        # compute width on circle
        if ys <= ye:
            width = ye - ys
            center = (ys + ye) / 2.0
        else:
            # wraps
            width = (360.0 - ys) + ye
            center = (ys + width / 2.0) % 360.0

        fov = float(np.clip(width + fov_margin_deg, min_fov_deg, max_fov_deg))
        meta = ViewMeta(
            yaw_deg=center,
            pitch_deg=pitch_deg,
            fov_deg=fov,
            out_w=int(view_h * 1.0),  # square output by default
            out_h=int(view_h * 1.0),
        )
        view, _ = pano_to_perspective(pano_bgr, meta)
        fn = f"region_{ridx:02d}_{label}_yaw{center:.1f}_fov{fov:.1f}.jpg"
        out_path = os.path.join(out_dir, fn)
        cv2.imwrite(out_path, view)

        exports.append(
            {
                "region_index": ridx,
                "label": label,
                "yaw_start_deg": ys,
                "yaw_end_deg": ye,
                "yaw_center_deg": center,
                "fov_deg": fov,
                "out_path": out_path,
                "conf_mean": float(r.get("conf_mean", 0.0)),
            }
        )

    # write manifest
    manifest_path = os.path.join(out_dir, "regions_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump({"regions": exports}, f, ensure_ascii=False, indent=2)

    return exports


# -----------------------------
# CLI commands
# -----------------------------
def cmd_stitch_and_sample(args: argparse.Namespace) -> None:
    image_paths = sorted(glob.glob(args.images_glob))
    if not image_paths:
        raise FileNotFoundError(f"No images matched: {args.images_glob}")

    print(f"[1/2] Stitching {len(image_paths)} images ...")
    pano = stitch_panorama(
        image_paths,
        mode=args.stitch_mode,
        max_side=args.max_side,
        pano_confidence_thresh=args.pano_conf,
        out_path=args.pano_out,
        crop_border=True,
    )
    print(f"Saved panorama to: {args.pano_out}  (size={pano.shape[1]}x{pano.shape[0]})")

    print(f"[2/2] Sampling strip views: strip={args.strip_deg}°, fov={args.view_fov}° ...")
    views_meta = sample_strip_views(
        pano_bgr=pano,
        out_dir=args.views_dir,
        strip_deg=args.strip_deg,
        pitch_deg=args.pitch_deg,
        fov_deg=args.view_fov,
        view_size=args.view_size,
    )
    print(f"Saved {len(views_meta)} strip views to: {args.views_dir}")
    print(f"Meta: {os.path.join(args.views_dir, 'strip_views_meta.json')}")
    print("\nNext step: run your VLM on views/*.jpg and write views/strip_labels.json")
    print("Expected JSON format:\n"
          "{\n"
          '  "labels": [\n'
          '    {"strip_index":0,"yaw_center":0.0,"label":"living_room","conf":0.85},\n'
          "    ...\n"
          "  ]\n"
          "}\n")


def cmd_merge_and_export(args: argparse.Namespace) -> None:
    pano = cv2.imread(args.pano, cv2.IMREAD_COLOR)
    if pano is None:
        raise FileNotFoundError(args.pano)

    with open(args.labels_json, "r", encoding="utf-8") as f:
        payload = json.load(f)
    strip_labels = payload["labels"]

    # infer strip_deg from meta if provided, else from CLI
    strip_deg = float(args.strip_deg)

    regions = merge_strips_to_regions(
        strip_labels=strip_labels,
        strip_deg=strip_deg,
        conf_thr=args.conf_thr,
        smooth_window=args.smooth_window,
        use_smoothed=not args.no_smooth,
    )

    ensure_dir(args.regions_dir)
    regions_path = os.path.join(args.regions_dir, "merged_regions.json")
    with open(regions_path, "w", encoding="utf-8") as f:
        json.dump({"strip_deg": strip_deg, "regions": regions}, f, ensure_ascii=False, indent=2)

    print(f"Merged into {len(regions)} regions. Saved: {regions_path}")

    exports = export_regions_as_perspective(
        pano_bgr=pano,
        regions=regions,
        out_dir=args.regions_dir,
        pitch_deg=args.pitch_deg,
        view_h=args.region_view_size,
        min_fov_deg=args.min_fov,
        max_fov_deg=args.max_fov,
        fov_margin_deg=args.fov_margin,
    )
    print(f"Exported {len(exports)} region images to: {args.regions_dir}")
    print(f"Manifest: {os.path.join(args.regions_dir, 'regions_manifest.json')}")


def cmd_full_demo(args: argparse.Namespace) -> None:
    # stitch
    image_paths = sorted(glob.glob(args.images_glob))
    if not image_paths:
        raise FileNotFoundError(f"No images matched: {args.images_glob}")

    print(f"[1/4] Stitching {len(image_paths)} images ...")
    pano = stitch_panorama(
        image_paths=image_paths,
        mode=args.stitch_mode,
        max_side=args.max_side,
        pano_confidence_thresh=args.pano_conf,
        out_path=args.pano_out,
        crop_border=True,
    )
    print(f"Saved panorama to: {args.pano_out}")

    # sample
    print(f"[2/4] Sampling strip views ...")
    views_meta = sample_strip_views(
        pano_bgr=pano,
        out_dir=args.views_dir,
        strip_deg=args.strip_deg,
        pitch_deg=args.pitch_deg,
        fov_deg=args.view_fov,
        view_size=args.view_size,
    )
    print(f"Saved strip views to: {args.views_dir}")

    # placeholder VLM labeling (you should replace with real)
    print(f"[3/4] Labeling strip views with placeholder VLM (NOT real) ...")
    labels_payload = label_views_with_vlm_placeholder(
        views_meta=views_meta,
        out_labels_json=os.path.join(args.views_dir, "strip_labels.json"),
    )
    print(f"Saved labels to: {os.path.join(args.views_dir, 'strip_labels.json')}")

    # merge + export
    print(f"[4/4] Merging and exporting regions ...")
    regions = merge_strips_to_regions(
        strip_labels=labels_payload["labels"],
        strip_deg=float(args.strip_deg),
        conf_thr=args.conf_thr,
        smooth_window=args.smooth_window,
        use_smoothed=not args.no_smooth,
    )
    ensure_dir(args.regions_dir)
    with open(os.path.join(args.regions_dir, "merged_regions.json"), "w", encoding="utf-8") as f:
        json.dump({"strip_deg": float(args.strip_deg), "regions": regions}, f, ensure_ascii=False, indent=2)

    export_regions_as_perspective(
        pano_bgr=pano,
        regions=regions,
        out_dir=args.regions_dir,
        pitch_deg=args.pitch_deg,
        view_h=args.region_view_size,
        min_fov_deg=args.min_fov,
        max_fov_deg=args.max_fov,
        fov_margin_deg=args.fov_margin,
    )
    print(f"Done. Check: {args.regions_dir}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    # stitch-and-sample
    p1 = sub.add_parser("stitch-and-sample")
    p1.add_argument("--images_glob", type=str, required=True, help='e.g. "images/*.jpg"')
    p1.add_argument("--stitch_mode", type=str, default="PANORAMA", choices=["PANORAMA", "SCANS"])
    p1.add_argument("--max_side", type=int, default=1600)
    p1.add_argument("--pano_conf", type=float, default=0.6)
    p1.add_argument("--pano_out", type=str, default="panorama.jpg")
    p1.add_argument("--views_dir", type=str, default="views")
    p1.add_argument("--strip_deg", type=float, default=10.0, help="yaw strip step in degrees (e.g. 10)")
    p1.add_argument("--pitch_deg", type=float, default=0.0)
    p1.add_argument("--view_fov", type=float, default=60.0)
    p1.add_argument("--view_size", type=int, default=1024)
    p1.set_defaults(func=cmd_stitch_and_sample)

    # merge-and-export
    p2 = sub.add_parser("merge-and-export")
    p2.add_argument("--pano", type=str, required=True, help="stitched panorama image path")
    p2.add_argument("--labels_json", type=str, required=True, help="strip_labels.json from your VLM")
    p2.add_argument("--strip_deg", type=float, default=10.0, help="must match sampling strip_deg")
    p2.add_argument("--conf_thr", type=float, default=0.3)
    p2.add_argument("--smooth_window", type=int, default=3)
    p2.add_argument("--no_smooth", action="store_true")
    p2.add_argument("--regions_dir", type=str, default="regions_out")
    p2.add_argument("--pitch_deg", type=float, default=0.0)
    p2.add_argument("--region_view_size", type=int, default=1024)
    p2.add_argument("--min_fov", type=float, default=45.0)
    p2.add_argument("--max_fov", type=float, default=120.0)
    p2.add_argument("--fov_margin", type=float, default=10.0)
    p2.set_defaults(func=cmd_merge_and_export)

    # full-demo
    p3 = sub.add_parser("full-demo")
    p3.add_argument("--images_glob", type=str, required=True)
    p3.add_argument("--stitch_mode", type=str, default="PANORAMA", choices=["PANORAMA", "SCANS"])
    p3.add_argument("--max_side", type=int, default=1600)
    p3.add_argument("--pano_conf", type=float, default=0.6)
    p3.add_argument("--pano_out", type=str, default="panorama.jpg")
    p3.add_argument("--views_dir", type=str, default="views")
    p3.add_argument("--strip_deg", type=float, default=10.0)
    p3.add_argument("--pitch_deg", type=float, default=0.0)
    p3.add_argument("--view_fov", type=float, default=60.0)
    p3.add_argument("--view_size", type=int, default=1024)
    p3.add_argument("--conf_thr", type=float, default=0.3)
    p3.add_argument("--smooth_window", type=int, default=3)
    p3.add_argument("--no_smooth", action="store_true")
    p3.add_argument("--regions_dir", type=str, default="regions_out")
    p3.add_argument("--region_view_size", type=int, default=1024)
    p3.add_argument("--min_fov", type=float, default=45.0)
    p3.add_argument("--max_fov", type=float, default=120.0)
    p3.add_argument("--fov_margin", type=float, default=10.0)
    p3.set_defaults(func=cmd_full_demo)

    return p


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
