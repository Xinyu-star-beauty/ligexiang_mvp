# -*- coding: utf-8 -*-
"""gingiva_margin_band.py 自测数据（基于 make_synth_mask 的牙弓段）：
original        = 牙齿(白, s<3) + 牙龈(粉, s>=3)
painted_margin  = 同一 mesh，分界线(s==3.0)涂色：左半(t<0)绿#00B050=牙位11，右半红#FF0000=牙位21
gingiva_extract = 纯牙龈副本（只留 s>=3 的面）
"""
import os
import numpy as np
import trimesh

R = 30.0


def band(t_range, n_t=120, n_s=17, band_h=8.0):
    ts = np.linspace(t_range[0], t_range[1], n_t)
    ss = np.linspace(0, band_h, n_s)   # 步长 0.5mm，s=3.0 在网格上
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
    out = os.path.join(here, "synth_margin")
    os.makedirs(out, exist_ok=True)

    V, F = band((-0.5, 0.5))
    rng = np.random.default_rng(5)
    C = np.zeros((len(V), 3))
    gingiva = V[:, 1] >= 3.0
    C[gingiva] = [200, 120, 130]
    C[~gingiva] = [245, 245, 245]
    C += rng.normal(0, 6, C.shape)
    C = np.clip(C, 0, 255).astype(np.uint8)

    def save(path, colors):
        m = trimesh.Trimesh(V, F, process=False)
        m.visual.vertex_colors = np.hstack([colors, np.full((len(V), 1), 255, np.uint8)])
        m.export(path)

    save(os.path.join(out, "C01_upper.ply"), C)                     # 完整真颜色

    Cm = C.copy()
    margin = np.abs(V[:, 1] - 3.0) < 0.01
    left = margin & (V[:, 0] < 0)
    right = margin & (V[:, 0] >= 0)
    Cm[left] = [0, 176, 80]        # 11=00B050
    Cm[right] = [255, 0, 0]        # 21=FF0000
    save(os.path.join(out, "C01_margin_painted.ply"), Cm)           # 分界线涂色副本
    print("margin verts:", int(margin.sum()), "left", int(left.sum()), "right", int(right.sum()))

    # 纯牙龈副本：只留 s>=3 的面
    f_in = gingiva[F].all(axis=1)
    m = trimesh.Trimesh(V, F[f_in], vertex_colors=np.hstack([C, np.full((len(V), 1), 255, np.uint8)]),
                        process=False)
    m.export(os.path.join(out, "C01_gingiva_only.ply"))
    print("written:", out)


if __name__ == "__main__":
    main()
