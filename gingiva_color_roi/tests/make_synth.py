# -*- coding: utf-8 -*-
"""生成一个合成的'牙弓壁'用于自测（圆柱面 r=12，高 16 mm，牙弓角度 ±60°）：
  下 8 mm 是牙齿（标签 11 / 21 按角度分左右），上 8 mm 是牙龈（标签 0）；
  右侧(21)牙龈故意更红 —— 检查 a* 是否更高、环带是否只在龈缘上方 2 mm、唇侧过滤是否生效。"""
import json, os
import numpy as np
import trimesh

here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "synth")
os.makedirs(out, exist_ok=True)

n_th, n_h = 120, 80
th = np.linspace(-60, 60, n_th + 1)
hh = np.linspace(0, 16, n_h + 1)
TH, HH = np.meshgrid(np.deg2rad(th), hh, indexing="ij")
R = 12.0
X = R * np.sin(TH); Y = R * np.cos(TH) - 10
V = np.column_stack([X.ravel(), Y.ravel(), HH.ravel()])

def vid(i, j):  # i: theta idx, j: height idx
    return i * (n_h + 1) + j

F = []
for i in range(n_th):
    for j in range(n_h):
        a, b, c, d = vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1)
        F += [[a, b, c], [a, c, d]]
F = np.array(F, dtype=np.int64)

H = HH.ravel(); T = TH.ravel()
labels = np.zeros(len(V), dtype=np.int64)
labels[H <= 8] = np.where(T[H <= 8] <= 0, 11, 21)
C = np.zeros((len(V), 3), dtype=np.uint8)
C[:] = (235, 235, 225)                       # 牙齿偏白
gin = H > 8
C[gin & (T <= 0)] = (220, 150, 150)         # 左侧牙龈：粉
C[gin & (T > 0)] = (200, 90, 90)            # 右侧牙龈：更红

mesh = trimesh.Trimesh(V, F, vertex_colors=C, process=False)
mesh.export(os.path.join(out, "synth_upper.ply"))
mesh.export(os.path.join(out, "synth_upper.obj"))   # 测 obj 重新对齐路径
with open(os.path.join(out, "synth_upper.json"), "w") as f:
    json.dump({"id_synth": {"jaw": "upper", "labels": labels.tolist(), "instances": labels.tolist()}}, f)
print("synthetic mesh written:", V.shape, F.shape, "gingiva verts:", int(gin.sum()))
