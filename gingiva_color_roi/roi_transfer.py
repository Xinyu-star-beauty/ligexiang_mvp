# -*- coding: utf-8 -*-
"""
roi_transfer.py —— 把"确认好的牙龈范围"搬运到另一个扫描上（同一患者，治疗前 vs 治疗后）

思路（两步）：
  第 1 步：两个扫描先对齐（配准）。推荐在 MeshLab 里做 ICP（以牙齿为基准），
          保存对齐后的第二个扫描。如果懒得对齐也可以先直接跑本脚本——
          脚本会报告"中位最近点距离"，>1 mm 就说明必须先做 ICP。
  第 2 步：本脚本把参考 ROI 的每个顶点，按最近点关系映射到目标扫描上：
          目标扫描中"离参考 ROI 顶点 <= --dist 毫米"的顶点，就是同一块牙龈。
          然后对两边分别算面积加权 CIELAB 均值，并给出 ΔE00。

用法：
  python roi_transfer.py --ref C01_pre_gingiva.ply --target C01_post_upper.ply --patient C01 --out results

输入说明：
  --ref    参考扫描上确认好的牙龈区域文件（MeshLab 里删掉牙齿后导出的 PLY，
           或从 QC 文件截取的 ROI），必须带颜色（要算治疗前的颜色）。
  --target 另一个扫描（对齐后的完整牙弓，或同样是删过牙的牙龈文件），必须带颜色。
  --dist   迁移阈值，默认 0.8 mm。牙龈肿胀明显可放到 1.2；对齐很好可收紧到 0.5。

输出：
  roi_transfer_results.csv   一行汇总：两边各自的 L*/a*/b*/饱和度/面积 + ΔE00 + a* 差值
  QC_target_<name>.ply       目标扫描的 QC 文件：迁移到的区域标红，其余灰色，
                             用 MeshLab 打开检查"圈对没有"——必做！
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import trimesh
from scipy.spatial import cKDTree
from skimage import color as skcolor

ROI_HL = np.array([250, 70, 70], dtype=np.uint8)     # QC 高亮色（红）
BG_COLOR = np.array([170, 170, 170], dtype=np.uint8)


def load_mesh(path):
    """和 gingiva_color_roi.py 相同的读法：process=False 保顶点顺序，贴图转逐顶点颜色。"""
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
        sys.exit(f"[错误] {path} 里没有颜色信息。STL 不含颜色，请导出 OBJ(含贴图) 或 PLY。")
    if C.shape[1] == 3:
        C = np.hstack([C, np.full((len(V), 1), 255.0)])
    return V, F, np.clip(np.rint(C[:, :3]), 0, 255).astype(np.uint8)


def face_areas(V, F):
    tri = V[F]
    return 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)


def vertex_areas_inside(V, F, mask):
    """只由"三个顶点都在 ROI 内"的三角面贡献顶点面积，避免边缘顶点面积虚增。"""
    fi = np.where(mask[F].all(axis=1))[0]
    va = np.zeros(len(V))
    if len(fi):
        np.add.at(va, F[fi], (face_areas(V, F)[fi] / 3.0)[:, None])
    return va


def vertex_areas_all(V, F):
    va = np.zeros(len(V))
    np.add.at(va, F, (face_areas(V, F) / 3.0)[:, None])
    return va


def to_lab_hsv(C):
    rgb = C.astype(np.float64) / 255.0
    return skcolor.rgb2lab(rgb), skcolor.rgb2hsv(rgb)


def wmean(vals, w):
    return (vals * w[:, None]).sum(axis=0) / w.sum()


def hex_color(C, w):
    m = np.average(C.astype(np.float64), axis=0, weights=w).round().astype(int)
    return "#{:02X}{:02X}{:02X}".format(*m)


def stats_of(V, F, C, mask, scale):
    """一个 ROI 的面积加权颜色统计。mask=顶点布尔掩膜。"""
    idx = np.where(mask)[0]
    if len(idx) < 10:
        sys.exit(f"[错误] ROI 顶点只有 {len(idx)} 个（<10），范围太小或迁移失败，先看 QC 文件。")
    va = vertex_areas_inside(V, F, mask) * scale * scale
    w = va[idx]
    lab, hsv = to_lab_hsv(C)
    L, a, b = wmean(lab[idx], w)
    S, Vv = wmean(hsv[idx][:, 1:], w)
    return dict(n_vertices=len(idx), area_mm2=round(float(w.sum()), 2),
                L_mean=L, a_mean=a, b_mean=b, S_mean=S, V_mean=Vv,
                hex=hex_color(C[idx], w))


def main():
    ap = argparse.ArgumentParser(description="把确认好的牙龈 ROI 映射到另一个扫描（同患者前后对比）")
    ap.add_argument("--ref", required=True, help="参考 ROI 文件（MeshLab 确认好的牙龈 PLY，带颜色）")
    ap.add_argument("--target", required=True, help="另一个扫描（建议先用 MeshLab ICP 对齐过），带颜色")
    ap.add_argument("--patient", help="患者/样本编号")
    ap.add_argument("--out", default="results", help="输出文件夹")
    ap.add_argument("--dist", type=float, default=0.8, help="迁移阈值（毫米），默认 0.8")
    ap.add_argument("--scale", type=float, default=1.0, help="坐标单位换算成毫米的倍数")
    args = ap.parse_args()

    patient = args.patient or os.path.splitext(os.path.basename(args.ref))[0].split("_")[0]
    ref_name = os.path.splitext(os.path.basename(args.ref))[0]
    tgt_name = os.path.splitext(os.path.basename(args.target))[0]

    print(f"[读取] 参考 ROI：{args.ref}")
    Vr, Fr, Cr = load_mesh(args.ref)
    print(f"[读取] 目标扫描：{args.target}")
    Vt, Ft, Ct = load_mesh(args.target)
    scale = args.scale
    Vr = Vr * scale
    Vt = Vt * scale

    # ---- 第 2 步：最近点迁移 ------------------------------------------------
    d_t2r, _ = cKDTree(Vr).query(Vt)     # 目标每个顶点 -> 参考ROI的最近距离（用于圈范围）
    mask = d_t2r <= args.dist
    frac = mask.mean()

    # 配准体检：看"参考ROI -> 目标"的方向（参考ROI很小、目标是大牙弓，
    # 反方向的中位距离天生就大，不能用来判断对齐好坏）
    d_r2t, _ = cKDTree(Vt).query(Vr)
    med_rt = float(np.median(d_r2t))
    frac_rt1 = (d_r2t <= 1.0).mean()
    print(f"[配准体检] 参考ROI顶点在目标扫描上的落点距离：中位数 {med_rt:.2f} mm，"
          f"1 mm 内占 {frac_rt1:.0%}")
    print(f"[配准体检] 阈值 {args.dist} mm 圈到的目标顶点占 {frac:.1%}")
    if med_rt > 1.0:
        print("[警告] 落点中位距离 > 1 mm：两个扫描很可能没对齐！请先在 MeshLab 里做 ICP 配准，")
        print("       导出对齐后的目标扫描再重跑本脚本（参考《操作手册》第三章）。")
        print("       （牙龈前后会有形态变化，个别点偏远是正常的，看中位数）")
    if frac < 0.02:
        sys.exit("[错误] 迁移到的顶点 <2%，多半是没对齐或参考 ROI 不属于这个患者，中止。")

    # ---- 两边分别算颜色 ------------------------------------------------------
    ref_stats = stats_of(Vr, Fr, Cr, np.ones(len(Vr), bool), scale)
    tgt_stats = stats_of(Vt, Ft, Ct, mask, scale)
    for tag, s in (("参考(治疗前)", ref_stats), ("目标(治疗后)", tgt_stats)):
        print(f"  {tag}: 顶点 {s['n_vertices']}, 面积 {s['area_mm2']} mm², "
              f"L* {s['L_mean']:.1f}  a* {s['a_mean']:.1f}  b* {s['b_mean']:.1f}  {s['hex']}")

    lab_r = np.array([ref_stats["L_mean"], ref_stats["a_mean"], ref_stats["b_mean"]])
    lab_t = np.array([tgt_stats["L_mean"], tgt_stats["a_mean"], tgt_stats["b_mean"]])
    dE00 = float(skcolor.deltaE_ciede2000(lab_r, lab_t))

    row = dict(patient=patient, dist_mm=args.dist,
               ref_scan=ref_name, ref_n_vertices=ref_stats["n_vertices"],
               ref_area_mm2=ref_stats["area_mm2"],
               ref_L=ref_stats["L_mean"], ref_a=ref_stats["a_mean"],
               ref_b=ref_stats["b_mean"], ref_S=ref_stats["S_mean"], ref_hex=ref_stats["hex"],
               tgt_scan=tgt_name, tgt_n_vertices=tgt_stats["n_vertices"],
               tgt_area_mm2=tgt_stats["area_mm2"],
               tgt_L=tgt_stats["L_mean"], tgt_a=tgt_stats["a_mean"],
               tgt_b=tgt_stats["b_mean"], tgt_S=tgt_stats["S_mean"], tgt_hex=tgt_stats["hex"],
               da_star=tgt_stats["a_mean"] - ref_stats["a_mean"], dE00=round(dE00, 3))
    print(f"[结果] ΔE00 = {dE00:.2f}   Δa* = {row['da_star']:+.2f}")
    print("       （ΔE00 > 1 大致肉眼可辨，> 2 明显；Δa* 为正 = 治疗后更红）")

    # ---- 输出 ---------------------------------------------------------------
    os.makedirs(args.out, exist_ok=True)
    df = pd.DataFrame([row])
    out_csv = os.path.join(args.out, "roi_transfer_results.csv")
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"[完成] 汇总已写入 {out_csv}")

    Cout = np.tile(BG_COLOR, (len(Vt), 1)).astype(np.uint8)
    Cout[mask] = ROI_HL
    qc = trimesh.Trimesh(Vt, Ft, vertex_colors=Cout, process=False)
    qc_path = os.path.join(args.out, f"QC_transfer_{tgt_name}.ply")
    qc.export(qc_path)
    print(f"[必做] 用 MeshLab 打开 {qc_path} 检查红色区域：")
    print("       应该正好罩住你在参考扫描上圈的那块牙龈；偏了就回去重新 ICP 对齐。")


if __name__ == "__main__":
    main()
