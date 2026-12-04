# 便携使用说明（拷到任何 Windows 电脑都能跑）

本文件夹自带 `..\runtime\`（便携版 Python 3.13 + numpy/scipy/trimesh/scikit-image/pandas），
**不需要在目标电脑安装任何东西**，双击或命令行都行。

## 文件对应关系

| 文件 | 干什么 |
|---|---|
| `gingiva_color_roi.py` | 主脚本：TGN 牙位标签 json → 牙龈 2 mm 环带 → CIELAB/HSV 统计 |
| `gingiva_color_roi.py --whole` | 已有纯牙龈/环带文件（不分牙）→ 整体统计 |
| `gingiva_mask_apply.py` | 涂色副本确认的牙龈区域 → 套回真颜色副本 |
| `gingiva_margin_band.py` | 手涂牙-龈分界线 → 分界冠方 2 mm 条带（无 TGN 标签时用） |
| `roi_transfer.py` | 把治疗前确认的 ROI 套到对齐后的治疗后扫描，出 ΔE00 |

## 用法（统一入口 run_analysis.bat）

```
run_analysis.bat 脚本名 [参数...]
```

例 1：TGN 标签模式（下颌 33-43，上颌改 13-23）
```
run_analysis.bat gingiva_color_roi.py --mesh ..\ligexiang_lower.obj --labels ..\ligexiang_lower.json --teeth 43,42,41,31,32,33 --patient ligexiang --out ..\results
```

例 2：已有环带文件，整体统计（已验证可跑）
```
run_analysis.bat gingiva_color_roi.py --whole --mesh ..\ligexiang_ring_2mm_gingiva.ply --patient ligexiang --out ..\results
```

例 3：数据体检（先跑这个确认颜色/单位/标签没问题）
```
run_analysis.bat gingiva_color_roi.py --info --mesh ..\ligexiang_lower.obj
```

不经过 bat 直接调便携 Python 也可以：
```
..\runtime\python\python.exe gingiva_color_roi.py --whole --mesh xxx.ply --out results
```

## 当前数据的体检结论（2026-12-03）

- `ligexiang_lower.obj`（Alliedstar 导出）：**真颜色**在 v 行里（46554 种），trimesh 可直接读 → 颜色分析用它
- `ligexiang_lower_colored.ply`：TGN 分割可视化（灰=牙龈，10 种鲜艳色=每颗牙标记色）→ **假颜色，只用来人眼检查分割，别喂给颜色分析**
- `ligexiang_ring_2mm_gingiva.ply`：带真颜色（9571 种）→ 可直接 --whole / 已出结果
- TGN 的标签 json（每顶点 0=牙龈、FDI=牙）需要在 Kaggle 跑完后下载到本文件夹，json 与 mesh 顶点必须一一对应

## 环境说明

- runtime/python：Windows x64 嵌入式 Python 3.13.11 + pip 及全部依赖（离线可用）
- 若以后要加依赖：`..\runtime\python\python.exe -m pip install 包名`（需联网）
- 完整方法学见本文件夹《口扫牙龈颜色分析操作手册.md》
