"""Preview a reference motion NPZ directly in MuJoCo.

This utility bypasses policy inference and writes the saved reference pose into
the MuJoCo model frame by frame. It is useful when ``play.py`` looks wrong and
you need to determine whether the reference file itself is malformed.
"""

from __future__ import annotations

import argparse
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
import xml.sax.saxutils

import numpy as np


QuatFormat = Literal["xyzw", "wxyz"]
PreviewMode = Literal["robot", "bodies"]
StoredJointOrder = Literal["as-stored", "l0-v2-xml", "isaac-alpha"]

L0_V2_JOINT_NAMES = (
  "left_hip_pitch_joint",
  "left_hip_roll_joint",
  "left_hip_yaw_joint",
  "left_knee_joint",
  "left_ankle_pitch_joint",
  "left_ankle_roll_joint",
  "right_hip_pitch_joint",
  "right_hip_roll_joint",
  "right_hip_yaw_joint",
  "right_knee_joint",
  "right_ankle_pitch_joint",
  "right_ankle_roll_joint",
  "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "left_elbow_roll_joint",
  "right_shoulder_pitch_joint",
  "right_shoulder_roll_joint",
  "right_elbow_roll_joint",
  "neck_yaw_joint",
  "neck_pitch_joint",
  "neck_roll_joint",
)
L0_V2_BODY_NAMES = (
  "base_link",
  "left_hip_pitch_link",
  "left_hip_roll_link",
  "left_hip_yaw_link",
  "left_knee_link",
  "left_ankle_pitch_link",
  "left_ankle_roll_link",
  "right_hip_pitch_link",
  "right_hip_roll_link",
  "right_hip_yaw_link",
  "right_knee_link",
  "right_ankle_pitch_link",
  "right_ankle_roll_link",
  "left_shoulder_pitch_link",
  "left_shoulder_roll_link",
  "left_elbow_roll_link",
  "right_shoulder_pitch_link",
  "right_shoulder_roll_link",
  "right_elbow_roll_link",
  "neck_yaw_link",
  "neck_pitch_link",
  "neck_roll_link",
)
L0_V2_ISAAC_ALPHA_JOINT_NAMES = tuple(sorted(L0_V2_JOINT_NAMES))

DEFAULT_ROBOT = "l0_v2"
DEFAULT_FILES = {
  "l0_v2": (
    "motion/l0_v2/dance1_subject2_cleaned.npz",
    "src/assets/robots/l0_v2/xmls/l0_v2.xml",
  ),
  "g1": (
    "src/assets/motions/g1/1307.npz",
    "src/assets/robots/unitree_g1/xmls/g1.xml",
  ),
}
DEFAULT_QUAT_FORMAT: QuatFormat = "wxyz"
DEFAULT_CSV_QUAT_FORMAT: QuatFormat = "xyzw"


@dataclass(frozen=True)
class PreviewMotion:
  kind: Literal["tracking", "qpos"]
  fps: float
  qpos: np.ndarray
  source_keys: tuple[str, ...]
  root_body_index: int | None = None
  quat_format: QuatFormat | None = None
  root_source: str | None = None
  joint_source: str | None = None
  root_is_fallback: bool = False
  body_pos_w: np.ndarray | None = None
  body_quat_w: np.ndarray | None = None


def _repo_root() -> Path:
  return Path(__file__).resolve().parents[1]


def _resolve_path(path_like: str) -> Path:
  path = Path(path_like).expanduser()
  if path.is_absolute() or path.exists():
    return path.resolve()
  return (_repo_root() / path).resolve()


def _parse_frame_spec(spec: str | None, count: int) -> list[int]:
  if spec is None:
    return list(range(count))

  indices: list[int] = []
  for part in spec.split(","):
    part = part.strip()
    if not part:
      continue
    if ":" in part:
      pieces = part.split(":")
      if len(pieces) > 3:
        raise ValueError(f"Invalid frame range: {part}")
      values = [int(piece) if piece else None for piece in pieces]
      start, stop, step = (values + [None, None, None])[:3]
      indices.extend(range(start or 0, stop if stop is not None else count, step or 1))
    else:
      indices.append(int(part))

  bad = [idx for idx in indices if idx < 0 or idx >= count]
  if bad:
    raise ValueError(f"Frame index out of range for {count} frames: {bad[:5]}")
  if not indices:
    raise ValueError("No frames selected.")
  return indices


def _fps_from_npz(data: np.lib.npyio.NpzFile) -> float:
  if "fps" not in data.files:
    return 50.0
  fps = np.asarray(data["fps"], dtype=np.float64).reshape(-1)
  if fps.size != 1:
    raise ValueError(f"fps must be scalar or length-1, got shape {data['fps'].shape}")
  if not np.isfinite(fps[0]) or fps[0] <= 0:
    raise ValueError(f"fps must be finite and positive, got {fps[0]}")
  return float(fps[0])


def _quat_to_mujoco_wxyz(quat: np.ndarray, quat_format: QuatFormat) -> np.ndarray:
  if quat.shape[-1] != 4:
    raise ValueError(f"Quaternion last dimension must be 4, got {quat.shape}")
  if quat_format == "wxyz":
    return quat
  if quat_format == "xyzw":
    return quat[..., [3, 0, 1, 2]]
  raise ValueError(f"Unsupported quaternion format: {quat_format}")


def _validate_finite(name: str, array: np.ndarray) -> None:
  if not np.all(np.isfinite(array)):
    bad = np.argwhere(~np.isfinite(array))
    raise ValueError(f"{name} contains non-finite values, first bad index: {bad[0]}")


def _root_body_index_from_name(
  data: np.lib.npyio.NpzFile, root_body_name: str | None, root_body_index: int
) -> int:
  if root_body_name is None:
    return root_body_index
  if "body_names" not in data.files:
    raise KeyError(
      "--root-body-name was set, but this NPZ has no body_names key. "
      "Use --root-body-index instead."
    )
  body_names = [str(name) for name in data["body_names"]]
  try:
    return body_names.index(root_body_name)
  except ValueError as exc:
    raise ValueError(
      f"Root body {root_body_name!r} not found in body_names. "
      f"Available examples: {body_names[:10]}"
    ) from exc


def _names_from_npz(data: np.lib.npyio.NpzFile, key: str) -> list[str] | None:
  if key not in data.files:
    return None
  return [str(name) for name in data[key]]


def _reorder_by_names(
  values: np.ndarray,
  source_names: list[str],
  target_names: tuple[str, ...],
  value_name: str,
) -> np.ndarray:
  missing = [name for name in target_names if name not in source_names]
  if missing:
    raise ValueError(f"{value_name} is missing names required by target robot: {missing}")
  indexes = [source_names.index(name) for name in target_names]
  return values[:, indexes]


def _load_tracking_root_qpos(
  data: np.lib.npyio.NpzFile,
  body_pos_w: np.ndarray,
  body_quat_w: np.ndarray,
  root_index: int,
  quat_format: QuatFormat,
) -> tuple[np.ndarray, np.ndarray, str, bool]:
  if "root_state_w" in data.files:
    root_state_w = np.asarray(data["root_state_w"], dtype=np.float64)
    if root_state_w.ndim != 2 or root_state_w.shape[1] < 7:
      raise ValueError(f"root_state_w must have shape [T, >=7], got {root_state_w.shape}")
    return (
      root_state_w[:, 0:3],
      _quat_to_mujoco_wxyz(root_state_w[:, 3:7], quat_format),
      "root_state_w",
      False,
    )
  if "root_pos_w" in data.files and "root_quat_w" in data.files:
    root_pos_w = np.asarray(data["root_pos_w"], dtype=np.float64)
    root_quat_w = np.asarray(data["root_quat_w"], dtype=np.float64)
    if root_pos_w.ndim != 2 or root_pos_w.shape[1] != 3:
      raise ValueError(f"root_pos_w must have shape [T, 3], got {root_pos_w.shape}")
    if root_quat_w.ndim != 2 or root_quat_w.shape[1] != 4:
      raise ValueError(f"root_quat_w must have shape [T, 4], got {root_quat_w.shape}")
    return (
      root_pos_w,
      _quat_to_mujoco_wxyz(root_quat_w, quat_format),
      "root_pos_w/root_quat_w",
      False,
    )
  if "base_pos_w" in data.files and "base_quat_w" in data.files:
    base_pos_w = np.asarray(data["base_pos_w"], dtype=np.float64)
    base_quat_w = np.asarray(data["base_quat_w"], dtype=np.float64)
    if base_pos_w.ndim != 2 or base_pos_w.shape[1] != 3:
      raise ValueError(f"base_pos_w must have shape [T, 3], got {base_pos_w.shape}")
    if base_quat_w.ndim != 2 or base_quat_w.shape[1] != 4:
      raise ValueError(f"base_quat_w must have shape [T, 4], got {base_quat_w.shape}")
    return (
      base_pos_w,
      _quat_to_mujoco_wxyz(base_quat_w, quat_format),
      "base_pos_w/base_quat_w",
      False,
    )
  return (
    body_pos_w[:, root_index],
    _quat_to_mujoco_wxyz(body_quat_w[:, root_index], quat_format),
    f"body[{root_index}]",
    True,
  )


def _source_joint_names_for_order(
  stored_joint_order: StoredJointOrder,
  target_joint_names: tuple[str, ...] | None,
) -> tuple[str, ...] | None:
  if stored_joint_order == "as-stored":
    return None
  if stored_joint_order == "l0-v2-xml":
    return L0_V2_JOINT_NAMES
  if stored_joint_order == "isaac-alpha":
    return L0_V2_ISAAC_ALPHA_JOINT_NAMES
  raise ValueError(f"Unsupported stored joint order: {stored_joint_order}")


def _load_motion_npz(
  path: Path,
  root_body_index: int,
  quat_format: QuatFormat,
  root_body_name: str | None = None,
  target_joint_names: tuple[str, ...] | None = None,
  stored_joint_order: StoredJointOrder = "as-stored",
) -> PreviewMotion:
  with np.load(path, allow_pickle=True) as data:
    fps = _fps_from_npz(data)
    source_keys = tuple(data.files)

    if "qpos" in data.files:
      qpos = np.asarray(data["qpos"], dtype=np.float64)
      if qpos.ndim != 2:
        raise ValueError(f"qpos must have shape [T, nq], got {qpos.shape}")
      _validate_finite("qpos", qpos)
      body_pos_w = body_quat_w = None
      if "body_pos_w" in data.files and "body_quat_w" in data.files:
        body_pos_w = np.asarray(data["body_pos_w"], dtype=np.float64)
        body_quat_w = np.asarray(data["body_quat_w"], dtype=np.float64)
        if body_pos_w.ndim != 3 or body_pos_w.shape[-1] != 3:
          raise ValueError(f"body_pos_w must have shape [T, B, 3], got {body_pos_w.shape}")
        if body_quat_w.ndim != 3 or body_quat_w.shape[-1] != 4:
          raise ValueError(
            f"body_quat_w must have shape [T, B, 4], got {body_quat_w.shape}"
          )
        if body_pos_w.shape[0] != qpos.shape[0] or body_quat_w.shape[0] != qpos.shape[0]:
          raise ValueError(
            "Frame counts differ: "
            f"qpos={qpos.shape[0]}, "
            f"body_pos_w={body_pos_w.shape[0]}, "
            f"body_quat_w={body_quat_w.shape[0]}"
          )
        _validate_finite("body_pos_w", body_pos_w)
        _validate_finite("body_quat_w", body_quat_w)
        body_quat_w = _quat_to_mujoco_wxyz(body_quat_w, quat_format)
      return PreviewMotion(
        kind="qpos",
        fps=fps,
        qpos=qpos,
        source_keys=source_keys,
        body_pos_w=body_pos_w,
        body_quat_w=body_quat_w,
      )

    required = {"joint_pos", "body_pos_w", "body_quat_w"}
    missing = required.difference(data.files)
    if missing:
      raise KeyError(
        f"{path} is neither raw qpos NPZ nor tracking-ready NPZ; "
        f"missing keys: {sorted(missing)}"
      )

    joint_pos = np.asarray(data["joint_pos"], dtype=np.float64)
    body_pos_w = np.asarray(data["body_pos_w"], dtype=np.float64)
    body_quat_w = np.asarray(data["body_quat_w"], dtype=np.float64)
    if joint_pos.ndim != 2:
      raise ValueError(f"joint_pos must have shape [T, D], got {joint_pos.shape}")
    if body_pos_w.ndim != 3 or body_pos_w.shape[-1] != 3:
      raise ValueError(f"body_pos_w must have shape [T, B, 3], got {body_pos_w.shape}")
    if body_quat_w.ndim != 3 or body_quat_w.shape[-1] != 4:
      raise ValueError(
        f"body_quat_w must have shape [T, B, 4], got {body_quat_w.shape}"
      )
    if not (joint_pos.shape[0] == body_pos_w.shape[0] == body_quat_w.shape[0]):
      raise ValueError(
        "Frame counts differ: "
        f"joint_pos={joint_pos.shape[0]}, "
        f"body_pos_w={body_pos_w.shape[0]}, "
        f"body_quat_w={body_quat_w.shape[0]}"
      )
    if body_pos_w.shape[1] != body_quat_w.shape[1]:
      raise ValueError(
        f"body count differs: body_pos_w={body_pos_w.shape[1]}, "
        f"body_quat_w={body_quat_w.shape[1]}"
      )

    root_index = _root_body_index_from_name(data, root_body_name, root_body_index)
    if root_index < 0 or root_index >= body_pos_w.shape[1]:
      raise ValueError(
        f"root body index {root_index} out of range for {body_pos_w.shape[1]} bodies"
      )

    _validate_finite("joint_pos", joint_pos)
    _validate_finite("body_pos_w", body_pos_w)
    _validate_finite("body_quat_w", body_quat_w)

    joint_source = "as stored"
    joint_names = _names_from_npz(data, "joint_names")
    if target_joint_names is not None and joint_names is not None:
      joint_pos = _reorder_by_names(
        joint_pos,
        source_names=joint_names,
        target_names=target_joint_names,
        value_name="joint_pos",
      )
      joint_source = "joint_names remap"
    elif target_joint_names is not None and stored_joint_order != "as-stored":
      source_joint_names = _source_joint_names_for_order(
        stored_joint_order, target_joint_names
      )
      assert source_joint_names is not None
      joint_pos = _reorder_by_names(
        joint_pos,
        source_names=list(source_joint_names),
        target_names=target_joint_names,
        value_name="joint_pos",
      )
      joint_source = f"{stored_joint_order} remap"

    root_pos, root_quat, root_source, root_is_fallback = _load_tracking_root_qpos(
      data=data,
      body_pos_w=body_pos_w,
      body_quat_w=body_quat_w,
      root_index=root_index,
      quat_format=quat_format,
    )

    qpos = np.zeros((joint_pos.shape[0], 7 + joint_pos.shape[1]), dtype=np.float64)
    qpos[:, 0:3] = root_pos
    qpos[:, 3:7] = root_quat
    qpos[:, 7:] = joint_pos
    return PreviewMotion(
      kind="tracking",
      fps=fps,
      qpos=qpos,
      source_keys=source_keys,
      root_body_index=root_index,
      quat_format=quat_format,
      root_source=root_source,
      joint_source=joint_source,
      root_is_fallback=root_is_fallback,
      body_pos_w=body_pos_w,
      body_quat_w=_quat_to_mujoco_wxyz(body_quat_w, quat_format),
    )


def _load_motion_csv(
  path: Path,
  fps: float,
  quat_format: QuatFormat,
) -> PreviewMotion:
  motion = np.loadtxt(path, delimiter=",")
  if motion.ndim == 1:
    motion = motion[None, :]
  if motion.ndim != 2:
    raise ValueError(f"CSV motion must have shape [T, D], got {motion.shape}")
  if motion.shape[1] < 7:
    raise ValueError(f"CSV motion needs at least root pos+quat columns, got {motion.shape}")
  dof_count = motion.shape[1] - 7
  if dof_count >= 2:
    # CSV files produced by the IsaacLab converter store two contact-mask columns
    # after the robot DOFs.
    maybe_l0_dofs = dof_count - 2
    if maybe_l0_dofs == len(L0_V2_JOINT_NAMES):
      dof_count = maybe_l0_dofs
  qpos = np.zeros((motion.shape[0], 7 + dof_count), dtype=np.float64)
  qpos[:, 0:3] = motion[:, 0:3]
  qpos[:, 3:7] = _quat_to_mujoco_wxyz(motion[:, 3:7], quat_format)
  qpos[:, 7:] = motion[:, 7 : 7 + dof_count]
  _validate_finite("csv qpos", qpos)
  return PreviewMotion(
    kind="qpos",
    fps=fps,
    qpos=qpos,
    source_keys=("csv",),
    quat_format=quat_format,
    root_source="csv[:, 0:7]",
    joint_source="csv dof columns",
  )


def _print_summary(
  motion_file: Path,
  xml_file: Path,
  motion: PreviewMotion,
  mode: PreviewMode,
) -> None:
  qpos = motion.qpos
  root_pos = qpos[:, 0:3]
  quat = qpos[:, 3:7]
  joints = qpos[:, 7:]
  quat_norm = np.linalg.norm(quat, axis=1)
  duration = qpos.shape[0] / motion.fps

  print(f"[INFO] Motion file: {motion_file}")
  print(f"[INFO] XML file:    {xml_file}")
  print(f"[INFO] Mode:        {mode}")
  print(f"[INFO] Format:      {motion.kind}")
  print(f"[INFO] Keys:        {', '.join(motion.source_keys)}")
  print(f"[INFO] Frames:      {qpos.shape[0]}")
  print(f"[INFO] FPS:         {motion.fps:g}")
  print(f"[INFO] Duration:    {duration:.3f}s")
  if mode == "bodies":
    if motion.body_pos_w is None or motion.body_quat_w is None:
      print("[WARN] Body marker mode needs body_pos_w/body_quat_w; this motion has none.")
    else:
      body_quat_norm = np.linalg.norm(motion.body_quat_w, axis=-1)
      print("[INFO] Body mode:   direct body_pos_w/body_quat_w markers")
      print(f"[INFO] Body pos:    {motion.body_pos_w.shape}")
      print(f"[INFO] Body quat:   {motion.body_quat_w.shape}")
      print(
        "[INFO] Body0 xyz:  "
        f"min={np.array2string(motion.body_pos_w[:, 0].min(axis=0), precision=3)} "
        f"max={np.array2string(motion.body_pos_w[:, 0].max(axis=0), precision=3)}"
      )
      print(
        "[INFO] Body quat norm: "
        f"min={body_quat_norm.min():.6f} max={body_quat_norm.max():.6f} "
        f"mean={body_quat_norm.mean():.6f}"
      )
    return
  print(f"[INFO] qpos shape:  {qpos.shape}")
  if motion.root_body_index is not None:
    print(f"[INFO] Root body:   index {motion.root_body_index}")
  if motion.quat_format is not None:
    print(f"[INFO] Root quat:   interpreted as {motion.quat_format}")
  if motion.root_source is not None:
    print(f"[INFO] Root source: {motion.root_source}")
    if motion.root_is_fallback:
      print(
        "[WARN] Root source is a body array fallback. For IsaacLab-generated NPZ, "
        "save root_pos_w/root_quat_w from root_states for an exact MuJoCo preview."
      )
  if motion.joint_source is not None:
    print(f"[INFO] Joint src:   {motion.joint_source}")
  print(
    "[INFO] Root xyz:   "
    f"min={np.array2string(root_pos.min(axis=0), precision=3)} "
    f"max={np.array2string(root_pos.max(axis=0), precision=3)}"
  )
  print(
    "[INFO] Quat norm:  "
    f"min={quat_norm.min():.6f} max={quat_norm.max():.6f} "
    f"mean={quat_norm.mean():.6f}"
  )
  if joints.shape[1] > 0:
    print(
      "[INFO] Joint pos:  "
      f"min={joints.min():+.3f} max={joints.max():+.3f} "
      f"mean={joints.mean():+.3f}"
    )


def _apply_qpos(
  model: object,
  data: object,
  qpos: np.ndarray,
  center_xy: bool,
  zero_z: bool,
) -> None:
  import mujoco

  if qpos.shape[0] != model.nq:
    raise ValueError(f"Motion qpos width {qpos.shape[0]} does not match model.nq {model.nq}")

  data.qpos[:] = model.key_qpos[0] if model.nkey > 0 else 0.0
  data.qvel[:] = 0.0
  data.qpos[:] = qpos
  if center_xy:
    data.qpos[0:2] = 0.0
  if zero_z:
    data.qpos[2] = 0.0
  mujoco.mj_forward(model, data)


def _print_frame(index: int, qpos: np.ndarray) -> None:
  print(
    f"[frame {index:06d}] "
    f"root=({qpos[0]:+.3f}, {qpos[1]:+.3f}, {qpos[2]:+.3f}) "
    f"quat_wxyz=({qpos[3]:+.3f}, {qpos[4]:+.3f}, {qpos[5]:+.3f}, {qpos[6]:+.3f})",
    flush=True,
  )


def _build_robot_model(xml_file: Path, add_floor: bool) -> object:
  """Load the robot MuJoCo model, optionally injecting a visual ground plane.

  The floor is added in-memory via ``MjSpec`` so the on-disk robot XML (used by
  training) stays untouched. The plane is non-colliding (contype/conaffinity 0),
  so it is purely visual; previews only ``mj_forward`` a fixed qpos and never
  step physics, hence it cannot affect anything. Falls back to a plain load if
  the spec edit fails for any reason.
  """
  import mujoco

  if not add_floor:
    return mujoco.MjModel.from_xml_path(str(xml_file))

  try:
    spec = mujoco.MjSpec.from_file(str(xml_file))
    tex = spec.add_texture()
    tex.name = "preview_grid_tex"
    tex.type = mujoco.mjtTexture.mjTEXTURE_2D
    tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
    tex.rgb1 = [0.2, 0.3, 0.4]
    tex.rgb2 = [0.1, 0.2, 0.3]
    tex.width = 300
    tex.height = 300
    mat = spec.add_material()
    mat.name = "preview_grid_mat"
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "preview_grid_tex"
    mat.texrepeat = [5, 5]
    mat.texuniform = True
    mat.reflectance = 0.2
    floor = spec.worldbody.add_geom()
    floor.name = "preview_floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [0, 0, 0.05]
    floor.material = "preview_grid_mat"
    floor.contype = 0
    floor.conaffinity = 0
    light = spec.worldbody.add_light()
    light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    light.pos = [0, 0, 3]
    light.dir = [0, 0, -1]
    light.diffuse = [0.6, 0.6, 0.6]
    return spec.compile()
  except Exception as exc:  # pragma: no cover - defensive fallback
    print(f"[WARN] Could not inject preview floor ({exc}); loading XML as-is.")
    return mujoco.MjModel.from_xml_path(str(xml_file))


def _preview_motion(
  xml_file: Path,
  motion: PreviewMotion,
  frame_indices: list[int],
  speed: float,
  loop: bool,
  center_xy: bool,
  zero_z: bool,
  print_every: int,
  add_floor: bool = True,
) -> None:
  import mujoco
  import mujoco.viewer

  if speed <= 0:
    raise ValueError(f"--speed must be positive, got {speed}")
  if print_every <= 0:
    raise ValueError(f"--print-every must be positive, got {print_every}")

  model = _build_robot_model(xml_file, add_floor=add_floor)
  data = mujoco.MjData(model)
  if motion.qpos.shape[1] != model.nq:
    raise ValueError(
      f"Motion qpos width {motion.qpos.shape[1]} does not match model.nq {model.nq}. "
      "Use the matching --xml-file for this robot."
    )

  frame_dt = 1.0 / motion.fps / speed
  print("[INFO] Close the viewer window or press Ctrl-C to stop.")
  with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
      for frame_index in frame_indices:
        if not viewer.is_running():
          break
        qpos = motion.qpos[frame_index]
        _apply_qpos(model, data, qpos, center_xy=center_xy, zero_z=zero_z)
        if frame_index % print_every == 0:
          _print_frame(frame_index, qpos)
        viewer.sync()
        time.sleep(frame_dt)
      if not loop:
        break


def _body_marker_names(body_count: int) -> list[str]:
  if body_count == len(L0_V2_BODY_NAMES):
    return list(L0_V2_BODY_NAMES)
  return [f"body_{idx:02d}" for idx in range(body_count)]


def _make_body_marker_xml(body_count: int) -> str:
  bodies = []
  for idx, name in enumerate(_body_marker_names(body_count)):
    safe_name = xml.sax.saxutils.escape(name)
    radius = 0.035 if idx == 0 else 0.025
    rgba = "0.9 0.2 0.2 1" if idx == 0 else "0.85 0.85 0.85 1"
    bodies.append(
      f"""
      <body name="{safe_name}" mocap="true">
        <geom type="sphere" size="{radius}" rgba="{rgba}"/>
        <site name="{safe_name}_x" pos="0.08 0 0" size="0.008" rgba="1 0 0 1"/>
        <site name="{safe_name}_y" pos="0 0.08 0" size="0.008" rgba="0 1 0 1"/>
        <site name="{safe_name}_z" pos="0 0 0.08" size="0.008" rgba="0 0.4 1 1"/>
      </body>"""
    )
  return f"""<mujoco model="ref_body_markers">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <visual>
    <global offwidth="1280" offheight="720"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3" width="300" height="300"/>
    <material name="grid" texture="grid" texrepeat="5 5" reflectance="0.2"/>
  </asset>
  <worldbody>
    <geom name="floor" type="plane" size="20 20 0.1" material="grid"/>
    <light pos="0 0 5" dir="0 0 -1" diffuse="1 1 1"/>
    {''.join(bodies)}
  </worldbody>
</mujoco>
"""


def _preview_body_markers(
  motion: PreviewMotion,
  frame_indices: list[int],
  speed: float,
  loop: bool,
  center_xy: bool,
  print_every: int,
) -> None:
  import mujoco
  import mujoco.viewer

  if motion.body_pos_w is None or motion.body_quat_w is None:
    raise ValueError("--mode bodies requires an NPZ with body_pos_w and body_quat_w")
  if speed <= 0:
    raise ValueError(f"--speed must be positive, got {speed}")
  if print_every <= 0:
    raise ValueError(f"--print-every must be positive, got {print_every}")

  body_pos = motion.body_pos_w.copy()
  if center_xy:
    body_pos[:, :, 0:2] -= body_pos[:, 0:1, 0:2]

  with tempfile.NamedTemporaryFile("w", suffix=".xml", delete=False) as f:
    f.write(_make_body_marker_xml(body_pos.shape[1]))
    marker_xml = f.name

  model = mujoco.MjModel.from_xml_path(marker_xml)
  data = mujoco.MjData(model)
  if model.nmocap != body_pos.shape[1]:
    raise RuntimeError(f"Marker model has {model.nmocap} mocap bodies, expected {body_pos.shape[1]}")

  frame_dt = 1.0 / motion.fps / speed
  print("[INFO] Body marker mode: showing saved body_pos_w/body_quat_w directly.")
  print("[INFO] Red sphere is body index 0. Close the viewer window or press Ctrl-C to stop.")
  with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
      for frame_index in frame_indices:
        if not viewer.is_running():
          break
        data.mocap_pos[:] = body_pos[frame_index]
        data.mocap_quat[:] = motion.body_quat_w[frame_index]
        mujoco.mj_forward(model, data)
        if frame_index % print_every == 0:
          pos = body_pos[frame_index, 0]
          print(
            f"[frame {frame_index:06d}] body0=({pos[0]:+.3f}, {pos[1]:+.3f}, {pos[2]:+.3f})",
            flush=True,
          )
        viewer.sync()
        time.sleep(frame_dt)
      if not loop:
        break


def main() -> None:
  parser = argparse.ArgumentParser(
    description="Preview a ref motion NPZ directly, without policy inference."
  )
  parser.add_argument(
    "--robot",
    choices=tuple(DEFAULT_FILES),
    default=DEFAULT_ROBOT,
    help="Robot preset used when --motion-file or --xml-file is omitted.",
  )
  parser.add_argument("--motion-file", default=None)
  parser.add_argument("--xml-file", default=None)
  parser.add_argument(
    "--csv-fps",
    type=float,
    default=30.0,
    help="FPS used when --motion-file points to a raw CSV file.",
  )
  parser.add_argument(
    "--csv-quat-format",
    choices=("xyzw", "wxyz"),
    default=DEFAULT_CSV_QUAT_FORMAT,
    help="Quaternion format for raw CSV root quaternion columns.",
  )
  parser.add_argument(
    "--mode",
    choices=("robot", "bodies"),
    default="robot",
    help=(
      "robot writes qpos into the L0 MuJoCo model. bodies shows saved "
      "body_pos_w/body_quat_w directly as markers, avoiding joint/root-order ambiguity."
    ),
  )
  parser.add_argument(
    "--root-body-index",
    type=int,
    default=0,
    help=(
      "Root body index used for tracking-ready NPZ files. Defaults to 0, matching "
      "MotionCommand's body_pos_w[:, 0] usage."
    ),
  )
  parser.add_argument(
    "--root-body-name",
    default=None,
    help="Root body name for tracking-ready NPZ files with a body_names key.",
  )
  parser.add_argument(
    "--quat-format",
    choices=("xyzw", "wxyz"),
    default=DEFAULT_QUAT_FORMAT,
    help=(
      "Quaternion format for tracking-ready body_quat_w. L0_V2 files produced "
      "by qpos_to_npz_l0_v2.py use MJLab/MuJoCo wxyz. Raw qpos files are "
      "passed through as-is."
    ),
  )
  parser.add_argument(
    "--stored-joint-order",
    choices=("as-stored", "l0-v2-xml", "isaac-alpha"),
    default="as-stored",
    help=(
      "How to interpret joint_pos when the NPZ has no joint_names key. "
      "Use isaac-alpha for old IsaacLab exports if robot.data.joint_pos was "
      "stored in IsaacLab's name-sorted articulation order."
    ),
  )
  parser.add_argument(
    "--frames",
    default=None,
    help="Comma/range frame selection, e.g. '0,10,100:200:2'. Defaults to all frames.",
  )
  parser.add_argument("--speed", type=float, default=1.0, help="Playback speed scale.")
  parser.add_argument("--loop", action="store_true", help="Loop selected frames.")
  parser.add_argument(
    "--center-xy",
    action="store_true",
    help="Set root x/y to zero while previewing, useful for inspecting pose in place.",
  )
  parser.add_argument(
    "--zero-z",
    action="store_true",
    help="Set root z to zero while previewing. Disabled by default.",
  )
  parser.add_argument(
    "--print-every",
    type=int,
    default=50,
    help="Print one frame summary every N original frame indices.",
  )
  parser.add_argument(
    "--summary-only",
    action="store_true",
    help="Only validate and print motion stats; do not open the viewer.",
  )
  parser.add_argument(
    "--no-floor",
    action="store_true",
    help=(
      "Disable the visual ground plane injected in robot mode. The floor is "
      "added in-memory and never touches the on-disk robot XML."
    ),
  )
  args = parser.parse_args()

  default_motion_file, default_xml_file = DEFAULT_FILES[args.robot]
  motion_file = _resolve_path(args.motion_file or default_motion_file)
  xml_file = _resolve_path(args.xml_file or default_xml_file)
  if not motion_file.exists():
    raise FileNotFoundError(motion_file)
  if not xml_file.exists():
    raise FileNotFoundError(xml_file)

  if motion_file.suffix.lower() == ".csv":
    motion = _load_motion_csv(
      motion_file,
      fps=args.csv_fps,
      quat_format=args.csv_quat_format,
    )
  else:
    motion = _load_motion_npz(
      motion_file,
      root_body_index=args.root_body_index,
      root_body_name=args.root_body_name,
      quat_format=args.quat_format,
      target_joint_names=L0_V2_JOINT_NAMES if args.robot == "l0_v2" else None,
      stored_joint_order=args.stored_joint_order,
    )
  frame_indices = _parse_frame_spec(args.frames, motion.qpos.shape[0])

  _print_summary(motion_file, xml_file, motion, mode=args.mode)
  print(f"[INFO] Selected:    {len(frame_indices)} frames")
  if args.summary_only:
    return

  if args.mode == "bodies":
    _preview_body_markers(
      motion=motion,
      frame_indices=frame_indices,
      speed=args.speed,
      loop=args.loop,
      center_xy=args.center_xy,
      print_every=args.print_every,
    )
  else:
    _preview_motion(
      xml_file=xml_file,
      motion=motion,
      frame_indices=frame_indices,
      speed=args.speed,
      loop=args.loop,
      center_xy=args.center_xy,
      zero_z=args.zero_z,
      print_every=args.print_every,
      add_floor=not args.no_floor,
    )


if __name__ == "__main__":
  main()
