"""Convert a raw L0_V2 pose NPZ into a tracking-ready NPZ."""
##读取原始 NPZ
#→ 验证 L0_V2 关节顺序
#→ 把 wxyz 四元数临时转换为现有脚本需要的 xyzw
#→ 复用现有 MuJoCo FK 转换代码
from __future__ import annotations

import argparse
import re
import tempfile
from pathlib import Path

import numpy as np

from pinocchio_txt_to_npz_l0_v2 import L0_V2_JOINT_NAMES, convert


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--input-file", required=True)
  parser.add_argument("--output-file", required=True)
  parser.add_argument(
    "--xml-file",
    default="src/assets/robots/l0_v2/xmls/l0_v2.xml",
  )
  parser.add_argument(
    "--quat-order",
    choices=("wxyz", "xyzw"),
    default="wxyz",
  )
  args = parser.parse_args()

  input_file = Path(args.input_file).expanduser().resolve()
  output_file = Path(args.output_file).expanduser().resolve()
  xml_file = Path(args.xml_file).expanduser().resolve()

  with np.load(input_file, allow_pickle=False) as data:
    root_pos = np.asarray(data["root_pos"], dtype=np.float64)
    root_quat = np.asarray(data["root_quat_w"], dtype=np.float64)
    joint_pos = np.asarray(data["joint_pos"], dtype=np.float64)
    fps = float(np.asarray(data["fps"]).reshape(-1)[0])

    if "joint_names" in data.files:
      source_names = [
        re.sub(r"^J\d+_", "", str(name))
        for name in data["joint_names"]
      ]
      if tuple(source_names) != tuple(L0_V2_JOINT_NAMES):
        raise ValueError(
          "Joint order does not match L0_V2 XML order.\n"
          f"Source:   {source_names}\n"
          f"Expected: {list(L0_V2_JOINT_NAMES)}"
        )

  if root_pos.ndim != 2 or root_pos.shape[1] != 3:
    raise ValueError(f"root_pos must have shape [T, 3], got {root_pos.shape}")

  if root_quat.ndim != 2 or root_quat.shape[1] != 4:
    raise ValueError(
      f"root_quat_w must have shape [T, 4], got {root_quat.shape}"
    )

  if joint_pos.ndim != 2 or joint_pos.shape[1] != 21:
    raise ValueError(f"joint_pos must have shape [T, 21], got {joint_pos.shape}")

  if not (
    root_pos.shape[0] == root_quat.shape[0] == joint_pos.shape[0]
  ):
    raise ValueError("Frame counts do not match")

  for name, values in (
    ("root_pos", root_pos),
    ("root_quat_w", root_quat),
    ("joint_pos", joint_pos),
  ):
    if not np.all(np.isfinite(values)):
      raise ValueError(f"{name} contains NaN or Inf")

  quat_norm = np.linalg.norm(root_quat, axis=1)
  if np.any(quat_norm < 1.0e-8):
    raise ValueError("root_quat_w contains a zero quaternion")
  root_quat = root_quat / quat_norm[:, None]

  # pinocchio_txt_to_npz_l0_v2.py expects input TXT quaternion as xyzw.
  if args.quat_order == "wxyz":
    root_quat_xyzw = root_quat[:, [1, 2, 3, 0]]
  else:
    root_quat_xyzw = root_quat

  raw_qpos_xyzw = np.concatenate(
    [root_pos, root_quat_xyzw, joint_pos],
    axis=1,
  )

  with tempfile.TemporaryDirectory() as temporary_directory:
    temporary_txt = Path(temporary_directory) / "l0_v2_qpos_xyzw.txt"
    np.savetxt(temporary_txt, raw_qpos_xyzw)

    convert(
      input_file=temporary_txt,
      output_file=output_file,
      xml_file=xml_file,
      fps=fps,
    )


if __name__ == "__main__":
  main()