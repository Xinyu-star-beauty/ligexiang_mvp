# -*- coding: utf-8 -*-
"""
gingiva_color_roi.py —— 口扫（IOS）牙龈颜色批量分析

流程：
  带颜色 mesh (PLY / OBJ+贴图)  +  牙位标签 (3DTeethSeg 格式 json，可选)
    -> 每颗牙唇侧龈缘 ring 毫米宽的环带 ROI
    -> 按三角面面积加权，计算 CIELAB / HSV 均值
    -> 输出 CSV（给 Prism / SPSS / R 用）+ QC PLY（在 MeshLab 里检查 ROI 位置）

三种用法：
  1) 单个文件 + 牙位标签（ToothGroupNetwork 等推理输出的 json）
     python gingiva_color_roi.py --mesh case1_upper.obj --labels case1_upper.json --patient C1 --out results
  2) 只有牙龈 mesh（MeshLab 手动删牙后导出的 PLY），不分牙，算整体
     python gingiva_color_roi.py --mesh case1_gingiva.ply --whole --patient C1 --out results
  3) 批量：文件夹里每个 mesh 配一个同名/同前缀的 json
     python gingiva_color_roi.py --batch scans/ --out results
  4) 两组结果逐位点的 ΔE00（如治疗前 vs 治疗后）
     python gingiva_color_roi.py --delta before.csv after.csv --out delta.csv

常用可调参数：
  --ring 2.0     环带宽度（毫米），文献模板用 2 mm
  --margin 1.0   剔除离扫描边缘多少毫米的顶点（边缘常有阴影/伪影）
  --teeth 13,12,11,21,22,23   只分析这些 FDI 牙位
  --no-buccal    不做唇/颊侧过滤（腭/舌侧也一起算）
  --up-axis 2    与咬合面垂直的坐标轴：0=x, 1=y, 2=z（ToothGroupNetwork 约定 z 朝上）
  --scale 1.0    坐标单位换算成毫米的倍数（单位是 0.1 mm 就填 0.1）
"""
import argparse
import glob
import json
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
TOOTH_COLOR = np.array([245, 245, 245], dtype=np.uint8)
BG_COLOR = np.array([170, 170, 170], dtype=np.uint8)


# ---------------------------------------------------------------- 读取
def load_mesh(path):
    """返回 顶点坐标 V、三角面 F、顶点颜色 C(0-255 RGB)。process=False 保证不改动顶点顺序。"""
    mesh = trimesh.load(path, force="mesh", process=False)
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int64)
    vis = getattr(mesh, "visual", None)
    kind = getattr(vis, "kind", None)
    C = None
    if kind == "texture":
        C = np.asarray(vis.to_color().vertex_colors)      # 贴图 -> 逐顶点颜色
    elif kind == "vertex":
        C = np.asarray(vis.vertex_colors)
    elif kind == "face":
        fc = np.asarray(vis.face_colors, dtype=np.float64)  # 逐面颜色 -> 顶点取相邻面均值
        acc = np.zeros((len(V), 4))
        cnt = np.zeros(len(V))
        for k in range(3):
            np.add.at(acc, F[:, k], fc)
            np.add.at(cnt, F[:, k], 1)
        C = acc / np.maximum(cnt, 1)[:, None]
    if C is None or len(C) != len(V):
        sys.exit(f"[错误] {path} 里没有找到颜色信息。STL 不含颜色，请导出 OBJ(含贴图) 或 PLY。")
    if C.shape[1] == 3:
        C = np.hstack([C, np.full((len(V), 1), 255.0)])
    return V, F, np.clip(np.rint(C[:, :3]), 0, 255).astype(np.uint8)


def load_labels(path, n_vertices, V, mesh_path):
    """读取 3DTeethSeg 格式 json 的逐顶点标签；若加载后的顶点数与文件不一致，按坐标对齐。"""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    rec = data if isinstance(data, dict) and "labels" in data else next(iter(data.values()))
    labels = np.asarray(rec["labels"], dtype=np.int64)
    if len(labels) == n_vertices:
        return labels
    # OBJ 顶点可能被加载器按 UV 拆分，这里用原始 obj 的 v 行坐标重新对齐
    if not mesh_path.lower().endswith(".obj"):
        sys.exit(f"[错误] 标签数({len(labels)}) 与顶点数({n_vertices}) 不一致。")
    pts = []
    with open(mesh_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                p = line.split()
                pts.append([float(p[1]), float(p[2]), float(p[3])])
    if len(pts) != len(labels):
        sys.exit(f"[错误] obj 顶点数({len(pts)}) 与标签数({len(labels)}) 不一致，json 不是这个 mesh 的。")
    d, idx = cKDTree(np.asarray(pts)).query(V)
    if d.max() > 1e-3:
        sys.exit(f"[错误] 顶点坐标对齐失败（最大偏差 {d.max():.4g}），json 与 mesh 不匹配。")
    return labels[idx]


# ---------------------------------------------------------------- 几何
def vertex_areas(V, F):
    """每个顶点的"代表面积" = 相邻三角面面积的三分之一之和。"""
    tri = V[F]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    va = np.zeros(len(V))
    for k in range(3):
        np.add.at(va, F[:, k], area / 3.0)
    return va


def vertex_normals(V, F):
    tri = V[F]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    n = np.linalg.norm(vn, axis=1)
    n[n == 0] = 1.0
    return vn / n[:, None]


def boundary_vertices(F):
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    ue, cnt = np.unique(e, axis=0, return_counts=True)
    return np.unique(ue[cnt == 1])


def ring_roi(V, F, labels, teeth, ring, margin, buccal, up_axis, va):
    """
    返回 assigned: 长度=顶点数，值 i 表示该顶点属于 teeth[i] 的 ROI，-1 表示不属于。
    规则：牙龈顶点(标签 0) 到某颗牙表面的最近距离 <= ring，归到最近的那颗牙。
    """
    assigned = np.full(len(V), -1, dtype=np.int64)
    G = np.where(labels == 0)[0]
    if len(G) == 0:
        sys.exit("[错误] 标签里没有 0（牙龈/背景），请检查 json 格式。")
    keep = va[G] > 0
    bv = boundary_vertices(F)
    if len(bv) and margin > 0:
        d, _ = cKDTree(V[bv]).query(V[G])
        keep &= d > margin
    best = np.full(len(G), np.inf)
    tooth_pts = []
    for i, t in enumerate(teeth):
        Tt = np.where(labels == t)[0]
        if len(Tt) == 0:
            print(f"  [提示] 未找到牙位 {t}，跳过")
            continue
        tooth_pts.append(V[Tt])
        d, _ = cKDTree(V[Tt]).query(V[G])
        sel = keep & (d <= ring) & (d < best)
        best[sel] = d[sel]
        assigned[G[sel]] = i
    if buccal and tooth_pts:
        tp = np.concatenate(tooth_pts)
        centroid = tp.mean(axis=0)
        radial = V - centroid
        radial[:, up_axis] = 0.0
        rn = np.linalg.norm(radial, axis=1)
        rn[rn == 0] = 1.0
        vn = vertex_normals(V, F)
        # 法线朝向可能因面片绕序而反，用"牙冠表面法线应背离牙冠中心"来统一方向
        tidx = np.where(labels != 0)[0]
        s = np.sign(np.median(np.einsum("ij,ij->i", vn[tidx], V[tidx] - V[tidx].mean(axis=0))))
        if s == 0:
            s = 1.0
        cosang = s * np.einsum("ij,ij->i", vn, radial) / rn
        sel = assigned >= 0
        assigned[sel & (cosang < 0.3)] = -1
    return assigned


# ---------------------------------------------------------------- 颜色
def to_lab_hsv(C):
    rgb = C.astype(np.float64) / 255.0
    return skcolor.rgb2lab(rgb), skcolor.rgb2hsv(rgb)      # sRGB -> CIELAB(D65), sRGB -> HSV


def wmean(vals, w):
    w = w.astype(np.float64)
    return (vals * w[:, None]).sum(axis=0) / w.sum()


def wsd(vals, w):
    w = w.astype(np.float64)
    m = wmean(vals, w)
    return np.sqrt((w[:, None] * (vals - m) ** 2).sum(axis=0) / w.sum())


def roi_rows(mask, lab, hsv, va, scale):
    idx = np.where(mask)[0]
    if len(idx) < 10:
        return None
    w = va[idx] * scale * scale
    L, a, b = wmean(lab[idx], w)
    sL, sa, sb = wsd(lab[idx], w)
    S, Vv = wmean(hsv[idx][:, 1:], w)
    return dict(n_vertices=len(idx), area_mm2=round(float(w.sum()), 2),
                L_mean=L, a_mean=a, b_mean=b, L_sd=sL, a_sd=sa, b_sd=sb,
                S_mean=S, V_mean=Vv)


def hex_color(C, w):
    m = np.average(C.astype(np.float64), axis=0, weights=w).round().astype(int)
    return "#{:02X}{:02X}{:02X}".format(*m)


def analyze(mesh_path, labels_path, args):
    name = os.path.splitext(os.path.basename(mesh_path))[0]
    patient = args.patient or name.split("_")[0]
    print(f"[处理] {mesh_path}")
    V, F, C = load_mesh(mesh_path)
    scale = args.scale
    V = V * scale
    va = vertex_areas(V, F)
    lab, hsv = to_lab_hsv(C)

    if args.whole:
        d = roi_rows(np.ones(len(V), bool), lab, hsv, va, 1.0)
        d.update(patient=patient, scan=name, tooth="whole", hex=hex_color(C, va))
        return [d], None

    labels = load_labels(labels_path, len(V), V, mesh_path)
    teeth = [int(x) for x in args.teeth.split(",") if x.strip()]
    assigned = ring_roi(V, F, labels, teeth, args.ring, args.margin,
                        not args.no_buccal, args.up_axis, va)
    rows = []
    for i, t in enumerate(teeth):
        d = roi_rows(assigned == i, lab, hsv, va, 1.0)
        if d is None:
            print(f"  [提示] 牙位 {t} 的 ROI 顶点太少（<10），已跳过，请检查 QC 文件")
            continue
        d.update(patient=patient, scan=name, tooth=t, hex=hex_color(C[assigned == i], va[assigned == i]))
        rows.append(d)
        print(f"  牙位 {t}: 顶点 {d['n_vertices']}, 面积 {d['area_mm2']} mm², "
              f"L* {d['L_mean']:.1f}  a* {d['a_mean']:.1f}  b* {d['b_mean']:.1f}  {d['hex']}")

    # QC：牙齿白色、各牙 ROI 不同颜色、其余灰色，导出后在 MeshLab 里看
    Cout = np.tile(BG_COLOR, (len(V), 1)).astype(np.uint8)
    Cout[labels != 0] = TOOTH_COLOR
    for i in range(len(teeth)):
        Cout[assigned == i] = ROI_COLORS[i % len(ROI_COLORS)]
    qc = trimesh.Trimesh(V, F, vertex_colors=Cout, process=False)
    return rows, qc


def find_label_json(mesh_path):
    stem = os.path.splitext(os.path.basename(mesh_path))[0]
    folder = os.path.dirname(os.path.abspath(mesh_path))
    cands = sorted(glob.glob(os.path.join(folder, stem + "*.json")))
    return cands[0] if cands else None


def run_delta(before_csv, after_csv, out_csv):
    a = pd.read_csv(before_csv)
    b = pd.read_csv(after_csv)
    m = a.merge(b, on=["patient", "tooth"], suffixes=("_before", "_after"))
    if len(m) == 0:
        sys.exit("[错误] 两个 CSV 按 patient+tooth 没匹配上任何行，请检查命名。")
    lab_a = m[["L_mean_before", "a_mean_before", "b_mean_before"]].to_numpy()
    lab_b = m[["L_mean_after", "a_mean_after", "b_mean_after"]].to_numpy()
    m["dE00"] = skcolor.deltaE_ciede2000(lab_a, lab_b)
    m["da_star"] = m["a_mean_after"] - m["a_mean_before"]
    cols = ["patient", "tooth", "L_mean_before", "a_mean_before", "b_mean_before",
            "L_mean_after", "a_mean_after", "b_mean_after", "da_star", "dE00"]
    m[cols].round(3).to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"[完成] ΔE00 已写入 {out_csv}（{len(m)} 个位点）")


def run_info(fp):
    """数据体检：不跑 ROI，只检查颜色/单位/朝向，第一步验证用。"""
    print(f"[体检] {fp}")
    V, F, C = load_mesh(fp)
    print(f"  顶点 {len(V)}，三角面 {len(F)}，颜色类型 {C.dtype}")
    uniq = np.unique(C, axis=0)
    mean_rgb = C.mean(axis=0).round(0).astype(int)
    print(f"  不同颜色的顶点值 {len(uniq)} 种；整体均值 RGB = {mean_rgb.tolist()}  "
          f"hex #{mean_rgb[0]:02X}{mean_rgb[1]:02X}{mean_rgb[2]:02X}")
    if len(uniq) < 10:
        print("  [警告] 颜色种类太少，贴图可能没读进来（确认 OBJ 的 .mtl 和贴图在同目录）")
    bb_min, bb_max = V.min(axis=0), V.max(axis=0)
    diag = np.linalg.norm(bb_max - bb_min)
    print(f"  坐标范围 x[{bb_min[0]:.1f}, {bb_max[0]:.1f}] y[{bb_min[1]:.1f}, {bb_max[1]:.1f}] "
          f"z[{bb_min[2]:.1f}, {bb_max[2]:.1f}]，包围盒对角线 {diag:.1f}")
    if diag < 20:
        print(f"  [提示] 对角线只有 {diag:.1f}，单位可能不是毫米，试试 --scale 0.1 或 10")
    lp = find_label_json(fp)
    if lp:
        labels = load_labels(lp, len(V), V, fp)
        counts = {int(k): int(v) for k, v in zip(*np.unique(labels, return_counts=True))}
        print(f"  标签 {lp}：顶点数对齐 OK；各标签顶点数 {counts}")
        print(f"  （0=牙龈；11-48=FDI 牙位。上牙弓看 1x，下牙弓看 3x/4x）")
    else:
        print("  未找到配套 json（标签）。颜色分析需先用分割工具生成，或加 --whole 整体计算")


def main():
    ap = argparse.ArgumentParser(description="口扫牙龈颜色 ROI 分析")
    ap.add_argument("--mesh", help="单个 mesh 文件 (.obj/.ply)")
    ap.add_argument("--labels", help="与 --mesh 配套的牙位标签 json")
    ap.add_argument("--batch", help="批量模式：mesh 所在文件夹")
    ap.add_argument("--whole", action="store_true", help="不分牙：整个 mesh 都当牙龈")
    ap.add_argument("--patient", help="患者/样本编号（单个模式）")
    ap.add_argument("--out", default="results", help="输出文件夹（或 --delta 的输出文件名）")
    ap.add_argument("--ring", type=float, default=2.0)
    ap.add_argument("--margin", type=float, default=1.0)
    ap.add_argument("--teeth", default="13,12,11,21,22,23")
    ap.add_argument("--no-buccal", action="store_true")
    ap.add_argument("--up-axis", type=int, default=2, choices=[0, 1, 2])
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--delta", nargs=2, metavar=("BEFORE_CSV", "AFTER_CSV"))
    ap.add_argument("--info", action="store_true", help="只做数据体检，不跑分析")
    args = ap.parse_args()

    if args.delta:
        run_delta(args.delta[0], args.delta[1], args.out)
        return
    if not args.mesh and not args.batch:
        ap.print_help()
        return

    files = []
    if args.batch:
        for ext in ("*.obj", "*.ply", "*.OBJ", "*.PLY"):
            files += glob.glob(os.path.join(args.batch, ext))
        files = sorted(set(files))
    else:
        files = [args.mesh]

    if args.info:
        for fp in files:
            try:
                run_info(fp)
            except SystemExit as e:
                print(f"  {e}")
        return

    os.makedirs(args.out, exist_ok=True)
    all_rows = []
    for fp in files:
        lp = args.labels or find_label_json(fp)
        if lp is None and not args.whole:
            print(f"[跳过] {fp}：没找到配套 json（可加 --whole 整体计算）")
            continue
        try:
            rows, qc = analyze(fp, lp, args)
        except SystemExit as e:
            print(f"  {e}")
            continue
        all_rows += rows
        if qc is not None:
            stem = os.path.splitext(os.path.basename(fp))[0]
            qc.export(os.path.join(args.out, f"QC_{stem}.ply"))
    if not all_rows:
        sys.exit("[结束] 没有产生任何结果。")
    cols = ["patient", "scan", "tooth", "n_vertices", "area_mm2",
            "L_mean", "a_mean", "b_mean", "L_sd", "a_sd", "b_sd", "S_mean", "V_mean", "hex"]
    df = pd.DataFrame(all_rows)[cols].round(3)
    out_csv = os.path.join(args.out, "gingiva_color_results.csv")
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"[完成] {len(df)} 行结果已写入 {out_csv}")


if __name__ == "__main__":
    main()
