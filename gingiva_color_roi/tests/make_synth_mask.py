# -*- coding: utf-8 -*-
"""gingiva_mask_apply.py 自测数据：
原始副本 = 牙齿(白) + 牙龈(粉) 的牙弓段
涂色副本 = 同一 mesh，牙龈被涂成绿色 #00B050
"""
import os
import numpy as np
import trimesh

R = 30.0


def band(t_range, n_t=120, n_s=10, band_h=8.0):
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


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(here, "synth_mask")
    os.makedirs(out, exist_ok=True)

    V, F = band((-0.5, 0.5))
    rng = np.random.default_rng(3)
    C = np.zeros((len(V), 3))
    gingiva = V[:, 1] >= 3.0            # 上半段当牙龈（s>=3mm），下半段当"牙"
    C[gingiva] = [200, 120, 130]        # 粉色牙龈
    C[~gingiva] = [245, 245, 245]       # 白色"牙"
    C += rng.normal(0, 6, C.shape)
    C = np.clip(C, 0, 255).astype(np.uint8)

    def save(path, colors):
        m = trimesh.Trimesh(V, F, process=False)
        m.visual.vertex_colors = np.hstack([colors, np.full((len(V), 1), 255, np.uint8)])
        m.export(path)

    save(os.path.join(out, "C01_upper_original.ply"), C)          # 原始颜色
    Crec = C.copy()
    Crec[gingiva] = [0, 176, 80]                                   # 牙龈涂成绿色
    save(os.path.join(out, "C01_upper_recolored.ply"), Crec)      # 涂色副本
    print("written:", out, "| gingiva verts:", int(gingiva.sum()), "/", len(V))


if __name__ == "__main__":
    main()
