# -*- coding: utf-8 -*-
"""
gingiva_margin_band.py —— 龈缘（牙-龈分界）冠方 2 mm 条带的颜色分析（文献同款 ROI）

对应文献：Hassan MA et al. J Periodontol 2025（DOI 10.1002/JPER.24-0389）：
          上颌前牙唇侧、龈缘冠方 2 mm 宽条带，CIELAB L*a*b* + HSV。

前置操作（在 MeshLab 里做一次）：
  在牙-龈分界线上涂一种醒目颜色（Paint 笔刷，选"顶点颜色"模式，沿分界线画一条线）。
  只涂唇/颊侧、只涂你要分析的前牙区。要逐牙位输出的话，每颗牙的分界段涂不同颜色。

用法：
  # 0) 先看涂色副本里的主要颜色，确认分界线的 hex
  python gingiva_margin_band.py --painted 分界线涂色副本.ply --list

  # 1) 整条前牙区一个值（分界线涂一种颜色）
  python gingiva_margin_band.py --painted 涂色副本.ply --color 00B050 --original 完整副本.ply --band 2.0 --patient C01 --out results

  # 2) 逐牙位（每种颜色对应一个 FDI 牙位，可重复 --color）
  python gingiva_margin_band.py --painted 涂色副本.ply --color 13=00B050 --color 12=FF0000 --color 11=00FF00 --original 完整副本.ply --band 2.0 --patient C01 --out results

  # 可选：--gingiva 纯牙龈副本.ply  把条带限制在你 filter 确认过的牙龈区域内
  #（分界线涂准了的话通常不需要）

逻辑：
  分界线涂色点 → 按坐标映射到完整副本 → 距分界线 ≤ band 毫米 & 属于牙龈侧的点
  = 2 mm 条带 → 逐点面积加权算 CIELAB L*a*b* + HSV 输出 CSV + QC 文件。
  逐牙模式下，乳头区同时靠近两颗牙的点归给更近的那颗。
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import trimesh
from scipy.spatial import cKDTree
from skimage import color as skcolor

ROI_COLORS = np.array(
    [[230, 60, 60], [60, 160, 230], [70, 200, 90], [240, 180, 40],
     [180, 80, 220], [250, 120, 200], [60, 200, 200], [250, 140, 60],
     [120, 120, 240], [200, 160, 60]], dtype=np.uint8)
MARGIN_COLOR = np.array([20, 20, 20], dtype=np.uint8)
DIM_COLOR = np.array([185, 185, 185], dtype=np.uint8)


def load_mesh(path):
    mesh = trimesh.load(path, force="mesh", process=False)
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int64)
    vis = getattr(mesh, "visual", None)
    kind = getattr(vis, "kind", None)
    C = None
    if kind == "texture":
        C = np.asarray(vis.to_color().vertex_colors)
    elif kind == "vertex":
        C = np.asarray(vis.vertex_colors)
    elif kind == "face":
        fc = np.asarray(vis.face_colors, dtype=np.float64)
        acc = np.zeros((len(V), 4))
        cnt = np.zeros(len(V))
        for k in range(3):
            np.add.at(acc, F[:, k], fc)
            np.add.at(cnt, F[:, k], 1)
        C = acc / np.maximum(cnt, 1)[:, None]
    if C is None or len(C) != len(V):
        sys.exit(f"[错误] {path} 里没有颜色信息，请用 PLY 或 OBJ(含贴图)。")
    if C.shape[1] == 3:
        C = np.hstack([C, np.full((len(V), 1), 255.0)])
    return V, F, np.clip(np.rint(C[:, :3]), 0, 255).astype(np.uint8)


def parse_color(s):
    s = s.strip().lstrip("#")
    if "," in s:
        rgb = [int(x) for x in s.split(",")]
    elif len(s) == 6:
        rgb = [int(s[i:i + 2], 16) for i in (0, 2, 4)]
    else:
        sys.exit(f"[错误] 颜色 {s} 请填 hex（如 00B050）或 R,G,B")
    return np.array(rgb, dtype=np.float64)


def hex_of(rgb):
    return "#{:02X}{:02X}{:02X}".format(*np.clip(np.rint(rgb), 0, 255).astype(int))


def list_colors(C, top=12):
    key = (C[:, 0].astype(np.int64) << 16) | (C[:, 1].astype(np.int64) << 8) | C[:, 2]
    uniq, cnt = np.unique(key, return_counts=True)
    order = np.argsort(-cnt)[:top]
    print(f"[颜色清单] {len(C)} 个顶点里最主要的 {min(top, len(uniq))} 种颜色：")
    for i in order:
        k = int(uniq[i])
        print(f"  #{k:06X}  ({k >> 16},{(k >> 8) & 255},{k & 255})  "
              f"占 {cnt[i] / len(C):.1%}  ({cnt[i]} 个顶点)")


def face_areas(V, F):
    tri = V[F]
    return 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)


def wmean(vals, w):
    return (vals * w[:, None]).sum(axis=0) / w.sum()


def wsd(vals, w):
    m = wmean(vals, w)
    return np.sqrt((w[:, None] * (vals - m) ** 2).sum(axis=0) / w.sum())


def main():
    ap = argparse.ArgumentParser(description="龈缘冠方 2 mm 条带颜色分析（Hassan 2025 同款 ROI）")
    ap.add_argument("--painted", required=True, help="分界线涂了颜色的副本 PLY/OBJ")
    ap.add_argument("--color", action="append", default=[],
                    help="分界线颜色：hex 或 牙位=hex（如 21=00B050），可重复")
    ap.add_argument("--original", help="完整真颜色副本（推荐；不填则用涂色副本自身颜色并剔除分界线顶点）")
    ap.add_argument("--gingiva", help="可选：纯牙龈副本，把条带限制在该区域内")
    ap.add_argument("--band", type=float, default=2.0, help="条带宽度（毫米），默认 2.0")
    ap.add_argument("--tol", type=float, default=60.0, help="颜色容差（RGB 欧氏距离），默认 60")
    ap.add_argument("--dist", type=float, default=0.2, help="涂色副本→完整副本顶点配对最大距离 mm")
    ap.add_argument("--scale", type=float, default=1.0, help="坐标单位换算成毫米的倍数")
    ap.add_argument("--patient", help="患者/样本编号")
    ap.add_argument("--out", default="results", help="输出文件夹")
    ap.add_argument("--list", action="store_true", help="只列出涂色副本的主要颜色")
    args = ap.parse_args()

    print(f"[读取] 涂色副本：{args.painted}")
    Vp, Fp, Cp = load_mesh(args.painted)
    if args.list:
        list_colors(Cp)
        return
    if not args.color:
        sys.exit("[错误] 请用 --color 指定分界线的颜色（先 --list 查看）。")

    # 解析颜色分组：[{tooth 或 band, rgb}]
    groups = []
    for s in args.color:
        if "=" in s:
            tooth, hexs = s.split("=", 1)
            groups.append((tooth.strip(), parse_color(hexs)))
        else:
            groups.append(("band", parse_color(s)))
    per_tooth = any(g[0] != "band" for g in groups)

    print(f"[读取] 完整副本：{args.original or '（未指定，用涂色副本自身颜色）'}")
    if args.original:
        Vo, Fo, Co = load_mesh(args.original)
        Vo = Vo * args.scale
        Vp = Vp * args.scale
    else:
        print("[警告] 未指定 --original：条带里将剔除分界线顶点本身（其颜色是涂的假色），"
              "其余颜色按真颜色处理。")
        Vo, Fo, Co = Vp.copy(), Fp, Cp
        Vo = Vo * args.scale

    # ---- 1) 涂色副本里找分界线顶点，映射到完整副本 -----------------------------
    used_p = np.zeros(len(Vp), bool)
    used_p[Fp] = True
    margin_idx = {}      # group -> 完整副本上的分界点索引
    for name, rgb in groups:
        dcol = np.linalg.norm(Cp.astype(np.float64) - rgb[None, :], axis=1)
        mask_pm = (dcol <= args.tol) & used_p
        if mask_pm.sum() < 5:
            sys.exit(f"[错误] 分界线颜色 {hex_of(rgb)} 只匹配到 {mask_pm.sum()} 个有效顶点，"
                     f"先 --list 确认颜色，或调大 --tol。")
        if args.original:
            d, _ = cKDTree(Vp[mask_pm]).query(Vo)
            m = d <= args.dist
        else:
            m = mask_pm
        margin_idx[name] = np.where(m)[0]
        print(f"[识别] 分界线 {hex_of(rgb)} → {name if name != 'band' else '整条'}: "
              f"{mask_pm.sum()} 个涂色点 → 完整副本上 {m.sum()} 个配对点")

    # ---- 2) 可选：牙龈区域限制 ---------------------------------------------------
    ging_mask = np.ones(len(Vo), bool)
    if args.gingiva:
        Vg, Fg, _ = load_mesh(args.gingiva)
        Vg = Vg * args.scale
        used_g = np.zeros(len(Vg), bool)
        used_g[Fg] = True
        d, idx = cKDTree(Vo).query(Vg[used_g])
        if float(np.median(d)) > args.dist:
            sys.exit(f"[错误] 牙龈副本与完整副本配不上（中位距离 {np.median(d):.3f} mm）。")
        ging_mask = np.zeros(len(Vo), bool)
        ging_mask[idx[d <= args.dist]] = True
        print(f"[限制] 条带限定在纯牙龈区域内（占完整副本 {ging_mask.mean():.1%}）")
    else:
        print("[警告] 未指定 --gingiva：条带以分界线为中心向两侧扩 2 mm，会把牙齿面也算进去！")
        print("       强烈建议加 --gingiva 纯牙龈副本.ply，把条带限制在牙龈侧。")

    # ---- 3) 圈 2 mm 条带 ---------------------------------------------------------
    n = len(Vo)
    assigned = np.full(n, -1, dtype=np.int64)   # 组序号
    best = np.full(n, np.inf)
    for gi, (name, _) in enumerate(groups):
        d, _ = cKDTree(Vo[margin_idx[name]]).query(Vo)
        cand = ging_mask & (d <= args.band) & (d < best)
        best[cand] = d[cand]
        assigned[cand] = gi
    n_band = int((assigned >= 0).sum())
    print(f"[条带] 宽度 {args.band} mm → 牙龈侧顶点 {n_band} 个（占完整副本 {n_band / n:.1%}）")
    if n_band < 10:
        sys.exit("[错误] 条带顶点太少，检查分界线是否涂在牙-龈交界、方向是否正确。")

    # ---- 4) 逐组统计（面积加权 CIELAB + HSV）------------------------------------
    va = np.zeros(n)
    np.add.at(va, Fo, (face_areas(Vo, Fo) / 3.0)[:, None])
    rgb = Co.astype(np.float64) / 255.0
    lab = skcolor.rgb2lab(rgb)
    hsv = skcolor.rgb2hsv(rgb)

    rows = []
    for gi, (name, _) in enumerate(groups):
        idx = np.where(assigned == gi)[0]
        if len(idx) < 10:
            print(f"  [提示] 组 {name} 的条带顶点 <10，跳过")
            continue
        w = va[idx]
        L, a, b = wmean(lab[idx], w)
        sL, sa, sb = wsd(lab[idx], w)
        S, Vv, H = wmean(hsv[idx], w)
        hx = hex_of(np.average(Co[idx].astype(np.float64), axis=0, weights=w))
        rows.append(dict(patient=args.patient or "unknown", tooth=name,
                         n_vertices=len(idx), area_mm2=round(float(w.sum()), 2),
                         L_mean=round(L, 2), a_mean=round(a, 2), b_mean=round(b, 2),
                         L_sd=round(sL, 2), a_sd=round(sa, 2), b_sd=round(sb, 2),
                         S_mean=round(S, 3), V_mean=round(Vv, 3), H_mean=round(H, 3), hex=hx))
        print(f"  {name}: 顶点 {len(idx)}，面积 {w.sum():.1f} mm²，"
              f"L* {L:.1f}  a* {a:.1f}  b* {b:.1f}  S {S:.3f}  {hx}")

    if not rows:
        sys.exit("[结束] 没有产生任何统计行。")

    # ---- 5) 输出 -----------------------------------------------------------------
    os.makedirs(args.out, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.painted))[0]
    df = pd.DataFrame(rows)
    csv_path = os.path.join(args.out, f"margin_band_results.csv")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"[输出] 统计 CSV：{csv_path}（可直接与 --delta 或 Prism 衔接）")

    Cout = np.tile(DIM_COLOR, (n, 1)).astype(np.uint8)
    Cout[ging_mask] = Co[ging_mask]           # 牙龈区域保留真颜色（未入条的暗一点? 保持真色）
    Cout[ging_mask & (assigned < 0)] = DIM_COLOR  # 牙龈但不在条带内 → 变灰以突出条带
    for gi, (name, _) in enumerate(groups):
        Cout[assigned == gi] = ROI_COLORS[gi % len(ROI_COLORS)]
    Cout[np.concatenate([margin_idx[k] for k in margin_idx])] = MARGIN_COLOR
    qc = trimesh.Trimesh(Vo, Fo, vertex_colors=Cout, process=False)
    qc_path = os.path.join(args.out, f"QC_band_{stem}.ply")
    qc.export(qc_path)
    print(f"[必查] QC 文件：{qc_path}")
    print("       MeshLab 里检查：彩色条带 = 分界线冠方 2 mm 牙龈；黑色 = 分界线；灰色 = 其余。")
    print("       条带应贴着分界线、只在牙龈侧；跑到牙齿上或太宽 → 分界线要重涂或调 --band。")


if __name__ == "__main__":
    main()
