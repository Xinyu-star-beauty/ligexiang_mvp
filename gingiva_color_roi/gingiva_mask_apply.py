# -*- coding: utf-8 -*-
"""
gingiva_mask_apply.py —— 把"涂色副本里确认好的牙龈边界"套回原始颜色的那份口扫

背景：为了好分割，你在 mesh 的一个副本里把牙龈涂成了醒目的纯色（比如绿色）。
      副本的边界确认好了，但副本颜色是假的；颜色分析要用原始颜色的那份。
      本脚本干三件事：
        1) 在涂色副本里按颜色认出牙龈顶点；
        2) 按顶点坐标一一对应，映射到原始副本（同一份 mesh，距离≈0，自动校验）；
        3) 输出：带真颜色的牙龈 mesh（可直接进下一步颜色计算）
              + QC 文件（原始颜色保留、牙龈以外变灰，MeshLab 里检查边界套没套准）
              + 颜色统计 CSV。

用法（三步）：
  # 第 1 步：查看涂色副本里有哪些主要颜色，找到你涂的那个颜色的 hex
  python gingiva_mask_apply.py --recolored 涂色副本.ply --list

  # 第 2 步：把边界套回原始副本（--color 填第 1 步看到的 hex）
  python gingiva_mask_apply.py --recolored 涂色副本.ply --color 00B050 --original 原始副本.ply --out results

  # 第 3 步：拿真颜色牙龈算颜色（接 gingiva_color_roi.py）
  python gingiva_color_roi.py --mesh results\\原始名_gingiva_truecolor.ply --whole --patient C01 --out results

参数：
  --color  涂上去的牙龈颜色，hex（如 00B050）或 "R,G,B"。不填则把涂色副本的全部
           顶点当牙龈（适用于你已经在副本里删过牙、只留了牙龈的情况）
  --tol    颜色容差，RGB 欧氏距离，默认 60。涂色是均匀纯色，一般不用动
  --dist   两副本顶点配对的最大距离（毫米），默认 0.5。同一份 mesh 应为 0，
           若报错"配不上"说明两个文件不是同一份扫描导出的
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import trimesh
from scipy.spatial import cKDTree
from skimage import color as skcolor

DIM_COLOR = np.array([185, 185, 185], dtype=np.uint8)   # QC 里非牙龈区变灰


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
        sys.exit("[错误] --color 请填 hex（如 00B050）或 R,G,B（如 0,176,80）")
    return np.array(rgb, dtype=np.float64)


def hex_of(rgb):
    return "#{:02X}{:02X}{:02X}".format(*np.clip(np.rint(rgb), 0, 255).astype(int))


def list_colors(C, top=12):
    """按出现次数列出主要颜色，帮用户找到涂上去的那个颜色。"""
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


def main():
    ap = argparse.ArgumentParser(description="把涂色副本里确认好的牙龈边界套回原始颜色副本")
    ap.add_argument("--recolored", required=True, help="涂了颜色的副本 PLY/OBJ")
    ap.add_argument("--original", help="原始颜色副本（不填则直接在涂色副本上取区域）")
    ap.add_argument("--color", help="涂上去的牙龈颜色 hex（如 00B050）或 R,G,B")
    ap.add_argument("--tol", type=float, default=60.0, help="颜色容差（RGB 欧氏距离），默认 60")
    ap.add_argument("--dist", type=float, default=0.5, help="两副本顶点配对最大距离 mm，默认 0.5")
    ap.add_argument("--scale", type=float, default=1.0, help="坐标单位换算成毫米的倍数")
    ap.add_argument("--patient", help="患者/样本编号")
    ap.add_argument("--out", default="results", help="输出文件夹")
    ap.add_argument("--list", action="store_true", help="只列出涂色副本的主要颜色，不做处理")
    args = ap.parse_args()

    print(f"[读取] 涂色副本：{args.recolored}")
    Vr, Fr, Cr = load_mesh(args.recolored)
    print(f"  顶点 {len(Vr)}，三角面 {len(Fr)}")

    if args.list:
        list_colors(Cr)
        return

    # ---- 1) 在涂色副本里认牙龈 ------------------------------------------------
    # MeshLab 删面后孤立顶点会残留在文件里，只认"被三角面真正引用"的顶点
    used_r = np.zeros(len(Vr), bool)
    used_r[Fr] = True
    n_orphan = int((~used_r).sum())
    if n_orphan:
        print(f"[提示] 涂色副本里有 {n_orphan} 个孤立顶点（删面后的残留，不属于任何面），已自动忽略")

    if args.color:
        tgt = parse_color(args.color)
        dcol = np.linalg.norm(Cr.astype(np.float64) - tgt[None, :], axis=1)
        mask_r = (dcol <= args.tol) & used_r
        if mask_r.sum() < 10:
            sys.exit(f"[错误] 按颜色 {hex_of(tgt)}±{args.tol:.0f} 只找到 {mask_r.sum()} 个顶点。"
                     f"先跑 --list 看看实际颜色是哪个 hex，或把 --tol 调大。")
        print(f"[识别] 颜色 {hex_of(tgt)} ± {args.tol:.0f} → 牙龈顶点 {mask_r.sum()} 个 "
              f"({mask_r.sum() / max(used_r.sum(), 1):.1%} of 有效顶点)")
    else:
        mask_r = used_r
        print(f"[识别] 未指定 --color，把涂色副本的全部有效顶点当牙龈（{mask_r.sum()} 个）")

    # ---- 2) 映射到原始副本 ------------------------------------------------------
    if args.original:
        print(f"[读取] 原始副本：{args.original}")
        Vo, Fo, Co = load_mesh(args.original)
        Vo = Vo * args.scale
        Vr = Vr * args.scale
        # 校验方向：牙龈点 -> 原始副本（原始副本是全牙弓时，反方向的中位距离
        # 天生就大，不能用来判断配对好坏）
        d_e2o, _ = cKDTree(Vo).query(Vr[mask_r])
        med_e2o = float(np.median(d_e2o))
        d_o2r, _ = cKDTree(Vr[mask_r]).query(Vo)
        mask_o = d_o2r <= args.dist
        print(f"[配对] 牙龈点在原始副本上的落点距离：中位数 {med_e2o:.4f} mm，最大 {d_e2o.max():.4f} mm")
        print(f"[配对] 原始副本 {mask_o.mean():.1%} 的顶点落在牙龈区内"
              f"（其余是牙齿等非牙龈部分，正常）")
        if med_e2o > args.dist:
            sys.exit(f"[错误] 牙龈点在原始副本上配不上（中位距离 {med_e2o:.3f} mm > 阈值 "
                     f"{args.dist} mm）：两个文件多半不是同一份扫描导出的，"
                     "或其中一个被移动/缩放过。请确认后重试。")
    else:
        Vo, Fo, Co = Vr, Fr, Cr
        mask_o = mask_r
        Vo = Vo * args.scale

    if mask_o.sum() < 10:
        sys.exit("[错误] 原始副本上匹配到的牙龈顶点 <10 个，中止。")

    # ---- 3) 输出 ---------------------------------------------------------------
    os.makedirs(args.out, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.original or args.recolored))[0]
    patient = args.patient or stem.split("_")[0]

    # 3a. 带真颜色的牙龈 mesh：只保留三个顶点都在牙龈区内的面
    f_in = mask_o[Fo].all(axis=1)
    Fsel = Fo[f_in]
    ging = trimesh.Trimesh(Vo, Fsel, vertex_colors=Co, face_colors=None, process=False)
    ging_path = os.path.join(args.out, f"{stem}_gingiva_truecolor.ply")
    ging.export(ging_path)
    print(f"[输出] 带真颜色的牙龈 mesh：{ging_path}（面 {len(Fsel)}/{len(Fo)}）")

    # 3b. QC：原始颜色保留，牙龈以外变灰
    Cqc = np.tile(DIM_COLOR, (len(Vo), 1)).astype(np.uint8)
    Cqc[mask_o] = Co[mask_o]
    qc = trimesh.Trimesh(Vo, Fo, vertex_colors=Cqc, process=False)
    qc_path = os.path.join(args.out, f"QC_{stem}.ply")
    qc.export(qc_path)
    print(f"[必查] QC 文件：{qc_path}")
    print("       用 MeshLab 打开：彩色部分 = 套过去的牙龈边界，灰色 = 其余。")
    print("       对比涂色副本检查边界是否一致，不一致说明两份文件没对上。")

    # 3c. 颜色统计（面积加权，和 gingiva_color_roi.py 同一套算法）
    va = np.zeros(len(Vo))
    np.add.at(va, Fsel, (face_areas(Vo, Fsel) / 3.0)[:, None])
    idx = np.where(mask_o)[0]
    w = va[idx]
    rgb = Co[idx].astype(np.float64) / 255.0
    lab = skcolor.rgb2lab(rgb)
    hsv = skcolor.rgb2hsv(rgb)
    L, a, b = (lab * w[:, None]).sum(axis=0) / w.sum()
    S, Vv = (hsv[:, 1:] * w[:, None]).sum(axis=0) / w.sum()
    wq = np.average(Co[idx].astype(np.float64), axis=0, weights=w).round().astype(int)
    row = dict(patient=patient, scan=stem, tooth="whole",
               n_vertices=int(mask_o.sum()), area_mm2=round(float(w.sum()), 2),
               L_mean=round(L, 2), a_mean=round(a, 2), b_mean=round(b, 2),
               S_mean=round(S, 3), V_mean=round(Vv, 3), hex=hex_of(wq))
    df = pd.DataFrame([row])
    csv_path = os.path.join(args.out, "gingiva_color_results.csv")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"[颜色统计] 顶点 {row['n_vertices']}，面积 {row['area_mm2']} mm²，"
          f"L* {L:.1f}  a* {a:.1f}  b* {b:.1f}  {row['hex']}")
    print(f"[输出] 统计 CSV：{csv_path}")
    print(f"[下一步] 多个患者跑完后，直接把这个 CSV 丢进 Prism 做统计；"
          f"或用 gingiva_color_roi.py --delta 比较前后两组 CSV。")


if __name__ == "__main__":
    main()
