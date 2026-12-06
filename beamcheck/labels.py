"""Surface classes for real returns, from a pretrained segmentation of the HDR camera images (PROTOCOL.md).

Each of the three HDR cameras (front, left, right; 10 Hz, 1920 x 1280, equidistant fisheye, about 118 deg
across) is segmented with Mask2Former (Swin-L) trained on ADE20K, whose 150 classes are mapped onto the
protocol's eight surface classes below. A return gets the class of the pixel it projects to in the image
nearest in time, with:

- motion: the point is placed in the map with the pose at its own firing time and projected with the camera
  pose at the image time (both DLIO, interpolated; camera mounts from the dataset's tf);
- occlusion: each camera sits about 15 cm from the LiDAR, so it can see something else in front of a
  return. A return is kept only if no other return of the same scan that projects into the same or a
  neighbouring 4 x 4 px cell is more than 3% + 5 cm closer to the camera;
- boundaries: the pixel's whole 9 x 9 neighbourhood must carry the same ADE20K class, so returns on a class
  edge (where the LiDAR-camera alignment matters most) stay unlabelled;
- where two cameras see a return, the one that sees it nearer its image centre is used.

The rear sector (about 40 deg behind the robot) is seen by no HDR camera at the scan's time and stays
unlabelled, as do returns after the last image (the cameras stop about 9 s before the LiDAR on HEAP-1).
The class map was fixed by looking at segmented images and the ADE20K classes of five validation scans'
returns, before any score was broken down by class.
"""
import io
from dataclasses import dataclass

import numpy as np
import yaml
from scipy import ndimage
from scipy.spatial.transform import Rotation

from . import grandtour as gt

CAMERAS = ("hdr_front", "hdr_left", "hdr_right")
CLASSES = ("pavement", "gravel/dirt", "grass", "trees and bushes", "building wall", "glass", "vehicle", "other")
HARD = ("pavement", "gravel/dirt", "building wall")       # the protocol's gated surfaces
UNLABELLED = -1

# ADE20K class names (the model's id2label) for each protocol class; every other ADE20K class is "other".
# On HEAP-1, "rock" covers boulders as well as some gravel, and "bridge" is a concrete overpass: both are hard
# but neither is ground or a building wall, so both stay "other" and out of the gated set.
ADE = {
    "pavement": ["road", "sidewalk", "floor", "path", "runway"],
    "gravel/dirt": ["earth", "sand", "dirt track", "land"],
    "grass": ["grass", "field"],
    "trees and bushes": ["tree", "plant", "palm", "flower"],
    "building wall": ["wall", "building", "house", "skyscraper"],
    "glass": ["windowpane", "glass", "mirror"],
    "vehicle": ["car", "truck", "bus", "van", "minibike", "bicycle", "boat", "ship", "airplane"],
}

MODEL = "facebook/mask2former-swin-large-ade-semantic"
MODELS = gt.DATA / "models"
SEG_SIZE = (960, 640)              # model input (w, h): the image halved, keeping its 3:2 shape
EDGE_PX = 4                        # half width of the neighbourhood that must be one ADE20K class
ZBUF_PX = 4                        # occlusion buffer cell (px)
OCCLUDED = (0.03, 0.05)            # relative and absolute depth margin (m)
MAX_GAP = 0.06                     # s, image to scan-middle time


# ---------------------------------------------------------------- cameras

def _in_box(t):
    """A metadata transform as (rotation frame -> box_base, frame origin in box_base).

    The yaml's rotation and translation map box_base coordinates into the frame (p_frame = R p_box + t). Read
    the other way round, all three HDR cameras would look the same way; read this way they look forward, left
    and right with the same up, and LiDAR points overlay the images (scripts/label_surfaces.py --overlay).
    """
    q, p = t["rotation"], t["translation"]
    r = Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]])
    return r.inv(), -r.inv().apply([p["x"], p["y"], p["z"]])


@dataclass
class Camera:
    name: str
    f: np.ndarray                  # fx, fy
    c: np.ndarray                  # cx, cy
    k: np.ndarray                  # equidistant distortion k1..k4
    size: tuple                    # width, height
    rot: Rotation                  # camera -> Hesai frame
    pos: np.ndarray                # camera centre in the Hesai frame

    def project(self, p):
        """Pixel (u, v) and angle off the optical axis (rad) of camera-frame points; ok if inside the image."""
        x, y, z = np.asarray(p, float).T
        r = np.hypot(x, y)
        th = np.arctan2(r, z)
        t2 = th * th
        thd = th * (1 + t2 * (self.k[0] + t2 * (self.k[1] + t2 * (self.k[2] + t2 * self.k[3]))))
        s = np.where(r > 1e-9, thd / np.maximum(r, 1e-9), 0.0)
        u, v = self.f[0] * x * s + self.c[0], self.f[1] * y * s + self.c[1]
        ok = (th < np.radians(80)) & (u >= 0) & (u < self.size[0] - 0.5) & (v >= 0) & (v < self.size[1] - 0.5)
        return u, v, th, ok


def cameras(mission):
    meta = gt.mission_dir(mission) / "metadata"
    load = lambda n: yaml.safe_load(open(meta / f"{n}.yaml"))
    rh, th = _in_box(load("hesai_points")["transform"])
    out = []
    for name in CAMERAS:
        m = load(name)
        ci = load(f"{name}_caminfo")["camera_info"]
        assert ci["distortion_model"] == "equidistant"
        rc, tc = _in_box(m["transform"])
        K = ci["K"]
        out.append(Camera(name, np.array([K[0], K[4]]), np.array([K[2], K[5]]), np.array(ci["D"][:4], float),
                          (ci["width"], ci["height"]), rh.inv() * rc, rh.inv().apply(tc - th)))
    return out


# ---------------------------------------------------------------- images and their segmentation

class Images:
    """One camera's JPEGs (images/<camera>.tar) and their timestamps (data/<camera>.tar)."""

    def __init__(self, mission, name):
        self.mission, self.name = mission, name
        self.t = gt.array(mission, name, "timestamp").all().astype(float).ravel()
        self._store = None

    @property
    def store(self):
        if self._store is None:
            self._store = gt.TarStore(gt.mission_dir(self.mission) / "images" / f"{self.name}.tar")
        return self._store

    def nearest(self, t):
        j = int(np.clip(np.searchsorted(self.t, t), 1, len(self.t) - 1))
        j = j - 1 if abs(self.t[j - 1] - t) <= abs(self.t[j] - t) else j
        return j, abs(self.t[j] - t)

    def image(self, i):
        from PIL import Image
        return Image.open(io.BytesIO(self.store.get(f"{self.name}/{i:06d}.jpeg"))).convert("RGB")


class Segmenter:
    def __init__(self, device=None):
        import torch
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
        self.torch = torch
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        kw = dict(cache_dir=MODELS, local_files_only=True)
        self.proc = AutoImageProcessor.from_pretrained(MODEL, **kw)
        self.model = Mask2FormerForUniversalSegmentation.from_pretrained(MODEL, use_safetensors=True, **kw)
        self.model.to(self.device).eval()
        self.names = {int(k): v.strip() for k, v in self.model.config.id2label.items()}

    def __call__(self, img):
        """ADE20K class id per pixel (uint8, image size)."""
        small = img.resize(SEG_SIZE, resample=2)
        x = self.proc(images=small, do_resize=False, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model(**x)
        seg = self.proc.post_process_semantic_segmentation(out, target_sizes=[img.size[::-1]])[0]
        return seg.cpu().numpy().astype(np.uint8)


def seg_path(mission, name, i):
    return gt.mission_dir(mission) / "derived" / "seg" / name / f"{i:06d}.png"


def segmentation(mission, name, i, segmenter=None, images=None):
    """Cached ADE20K segmentation of image i of a camera (computed with `segmenter` if not cached)."""
    from PIL import Image
    p = seg_path(mission, name, i)
    if not p.exists():
        if segmenter is None:
            raise FileNotFoundError(p)
        seg = segmenter((images or Images(mission, name)).image(i))
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(seg).save(p)
    return np.asarray(Image.open(p))


def protocol_lut(names):
    """ADE20K id -> protocol class index (len(CLASSES) - 1 is 'other')."""
    lut = np.full(256, CLASSES.index("other"), np.int8)
    by_name = {v: k for k, v in names.items()}
    for cls, ade in ADE.items():
        for a in ade:
            lut[by_name[a]] = CLASSES.index(cls)
    return lut


def ade_names():
    import json
    cfg = next((MODELS / f"models--{MODEL.replace('/', '--')}" / "snapshots").glob("*/config.json"))
    return {int(k): v.strip() for k, v in json.loads(cfg.read_text())["id2label"].items()}


# ---------------------------------------------------------------- labelling a scan

def label_points(p_map, cams, cam_poses, segs):
    """Protocol class per map point (UNLABELLED where no camera sees it cleanly), the ADE20K id, and the camera.

    cam_poses: per camera (Rotation camera -> map, centre in the map) at its image time, or None.
    segs: per camera the ADE20K segmentation of that image, or None.
    """
    n = len(p_map)
    best = np.full(n, np.inf)
    ade = np.full(n, 255, np.uint8)
    cam_of = np.full(n, -1, np.int8)
    for c, (cam, pose, seg) in enumerate(zip(cams, cam_poses, segs)):
        if pose is None or seg is None:
            continue
        q = pose[0].inv().apply(p_map - pose[1])
        u, v, th, ok = cam.project(q)
        depth = np.linalg.norm(q, axis=1)
        idx = np.where(ok)[0]
        if not len(idx):
            continue
        bu, bv = (u[idx] // ZBUF_PX).astype(int), (v[idx] // ZBUF_PX).astype(int)
        zb = np.full((cam.size[1] // ZBUF_PX + 1, cam.size[0] // ZBUF_PX + 1), np.inf)
        np.minimum.at(zb, (bv, bu), depth[idx])
        zb = ndimage.minimum_filter(zb, size=3, mode="nearest")
        vis = depth[idx] <= zb[bv, bu] * (1 + OCCLUDED[0]) + OCCLUDED[1]
        w = 2 * EDGE_PX + 1
        clean = ndimage.maximum_filter(seg, size=w) == ndimage.minimum_filter(seg, size=w)
        ui, vi = np.round(u[idx]).astype(int), np.round(v[idx]).astype(int)
        ui, vi = np.minimum(ui, cam.size[0] - 1), np.minimum(vi, cam.size[1] - 1)
        good = vis & clean[vi, ui]
        better = th[idx[good]] < best[idx[good]]
        take = idx[good][better]
        best[take] = th[take]
        ade[take] = seg[vi[good][better], ui[good][better]]
        cam_of[take] = c
    return ade, cam_of


def label_grid(grid, traj, cams, images, segs_for):
    """Labels of a real scan's firing grid: (32, 2000) protocol class (int8), ADE20K id (uint8), camera (int8).

    segs_for(camera index, image index) returns the segmentation of that image.
    """
    hit = np.isfinite(grid.range)
    xyz, tf = grid.xyz[hit], grid.fire_time[hit]
    r, p = traj.at(tf)
    p_map = r.apply(xyz) + p
    mid = grid.stamp + 0.05
    poses, segs = [], []
    for c, (cam, im) in enumerate(zip(cams, images)):
        i, gap = im.nearest(mid)
        if gap > MAX_GAP:
            poses.append(None); segs.append(None)
            continue
        rh, ph = traj.at([im.t[i]])
        poses.append((rh * cam.rot, rh.apply(cam.pos)[0] + ph[0]))
        segs.append(segs_for(c, i))
    ade, cam_of = label_points(p_map, cams, poses, segs)
    lut = protocol_lut(ade_names())
    cls = np.where(ade == 255, UNLABELLED, lut[np.minimum(ade, 255)]).astype(np.int8)
    out_cls = np.full(grid.range.shape, UNLABELLED, np.int8)
    out_ade = np.full(grid.range.shape, 255, np.uint8)
    out_cam = np.full(grid.range.shape, -1, np.int8)
    out_cls[hit], out_ade[hit], out_cam[hit] = cls, ade, cam_of
    return out_cls, out_ade, out_cam

