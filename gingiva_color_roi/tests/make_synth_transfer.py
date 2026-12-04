# -*- coding: utf-8 -*-
"""造两个合成"牙龈条带"用于 roi_transfer.py 自测：
ref = 治疗前：粉色，角度范围 [-0.15, 0.15] rad（中心段）
tgt = 治疗后：偏红，全范围 [-0.5, 0.5] rad，并整体旋转 2° + 平移 0.2mm（模拟未对齐）
"""
import os
import numpy as np
import trimesh

R = 30.0   # 牙弓半径 mm


def band(t_range, n_t=60, n_s=8, band_h=6.0):
    ts = np.linspace(t_range[0], t_range[1], n_t)
    ss = np.linspace(0, band_h, n_s)
    V = []
    for t in ts:
        for s in ss:
            x, z = R * np.sin(t), -R * (1 - np.cos(t))
            V.append([x, s, z])
    V = np.array(V)
    F = []
    for i in range(n_t - 1):
        for j in range(n_s - 1):
            a = i * n_s + j
            F += [[a, a + n_s, a + 1], [a + 1, a + n_s, a + n_s + 1]]
    return V, np.array(F)


def colorize(V, base, noise=8, seed=0):
    rng = np.random.default_rng(seed)
    C = np.tile(np.array(base, float), (len(V), 1))
    C += rng.normal(0, noise, C.shape)
    return np.clip(C, 0, 255).astype(np.uint8)


here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "synth_xfer")
os.makedirs(out, exist_ok=True)

# 参考：粉色，中心段
Vr, Fr = band((-0.15, 0.15))
mr = trimesh.Trimesh(Vr, Fr, process=False)
mr.visual.vertex_colors = np.hstack([colorize(Vr, [200, 120, 130], seed=1),
                                     np.full((len(Vr), 1), 255, np.uint8)])
mr.export(os.path.join(out, "ref_gingiva.ply"))

# 目标：偏红，全牙段，旋转 2 度 + 平移 0.2mm
Vt, Ft = band((-0.5, 0.5), n_t=160)
th = np.deg2rad(2.0)
rot = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
Vt = Vt @ rot.T + np.array([0.15, 0.1, 0.0])
mt = trimesh.Trimesh(Vt, Ft, process=False)
mt.visual.vertex_colors = np.hstack([colorize(Vt, [215, 95, 100], seed=2),
                                     np.full((len(Vt), 1), 255, np.uint8)])
mt.export(os.path.join(out, "target_upper.ply"))

print("written:", out)
