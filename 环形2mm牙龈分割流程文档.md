# 下颌模型环形 2mm 牙龈分割流程文档

> 项目：ligexiang 下颌模型（Alliedstar 口扫导出）
> 日期：2026-12-03
> 最终交付物：`ligexiang_ring_2mm_gingiva.ply` / `ligexiang_ring_2mm_gingiva.obj`（环形 2mm 区域内的真实牙龈，保留原始扫描组织颜色）

---

## 1. 任务目标

在下颌牙列模型上，以颜色标注的牙齿为基准，分割出**距牙齿表面 2mm 范围内的环形牙龈区域**，并将该区域从原始扫描数据中裁出，保留**真实牙龈组织颜色**（而非替代高亮色）。

## 2. 输入数据

| 文件 | 说明 |
|---|---|
| `ligexiang_lower.obj` | 原始扫描模型（Alliedstar 导出）：378153 顶点（分裂顶点格式）+ 126051 面，每个顶点带真实组织颜色（暖粉棕色） |
| `ligexiang_lower_colored.ply` | 标注版模型：64022 顶点（焊接顶点）+ 126051 面。牙齿用 10 种高饱和颜色标注（42511 顶点），牙龈统一为灰色 RGB(175,175,175)（21511 顶点） |

**关键发现**：OBJ 与 PLY **面片一一对应**（同面数、同形状，随机抽查 500/500 匹配）。PLY 是 OBJ 焊接顶点后的标注版，因此可以把在 PLY 上算好的区域直接按面索引映射回 OBJ，取回真实颜色。

模型坐标单位为 mm（整体约 69 × 53 × 17）。

## 3. 环境准备

```bash
python -m pip install numpy scipy trimesh matplotlib
```

## 4. 分割流程（5 步）

### 第 1 步：解析颜色标注，建立牙齿掩码

读取 PLY 顶点颜色，按饱和度（RGB 最大通道差 > 30）区分：

- 饱和度高 → 牙齿（10 种颜色，对应 10 颗牙）
- 灰色 → 牙龈

```python
import trimesh, numpy as np
ply = trimesh.load('ligexiang_lower_colored.ply', process=False)
rgb = ply.visual.vertex_colors[:, :3].astype(int)
teeth = (rgb.max(1) - rgb.min(1)) > 30   # 布尔掩码
```

### 第 2 步：计算牙齿区域的表面测地距离

以所有牙齿顶点为源，在网格表面沿边做 Dijkstra（权重 = 欧氏边长），得到每个顶点到牙齿区域的最短表面距离。这保证 2mm 是沿牙龈表面量取的真实距离，而不是空间直线距离。

```python
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

V, F = ply.vertices, ply.faces
edges = ply.edges_unique
L = np.linalg.norm(V[edges[:,0]] - V[edges[:,1]], axis=1)
r = np.concatenate([edges[:,0], edges[:,1]])
c = np.concatenate([edges[:,1], edges[:,0]])
A = coo_matrix((np.concatenate([L, L]), (r, c)), shape=(len(V), len(V))).tocsr()
A.sum_duplicates()

dist = dijkstra(A, indices=np.where(teeth)[0], limit=6.0)
dist = dist.min(axis=0)   # 到任意牙齿顶点的最小测地距离
dist[teeth] = 0
```

### 第 3 步：面级判定环形带（关键改进）

初版用"顶点级"判定（三角形 3 个顶点全部 ≤2mm 才保留），结果丢失跨边界三角形，环带只剩细边框。改为**面级判定**后为实心完整面片：

> 一个面属于环形带 ⇔ ① 面上**不含任何牙齿顶点**；② 面上 3 个顶点的测地距离**均值 ≤ 2mm**

```python
fmask = (~teeth[F].any(1)) & (dist[F].mean(axis=1) <= 2.0)
```

### 第 4 步：映射回原始 OBJ，裁出真实牙龈

按面索引把环形带掩码套到 OBJ 的面上，提取被引用顶点并重编号，颜色沿用 OBJ 原始顶点色（真实组织色）：

```python
obj = trimesh.load('ligexiang_lower.obj', process=False)
Vo, Fo = obj.vertices, obj.faces

Fring = Fo[fmask]
used = np.unique(Fring)
remap = np.full(len(Vo), -1, dtype=np.int64); remap[used] = np.arange(len(used))
Vn, Fn = Vo[used], remap[Fring]
Cn = obj.visual.vertex_colors[used]   # 真实牙龈颜色

gm = trimesh.Trimesh(Vn, Fn, process=False)
gm.visual = trimesh.visual.ColorVisuals(mesh=gm, vertex_colors=Cn)
gm.export('ligexiang_ring_2mm_gingiva.ply')
```

OBJ 格式导出（带 `v x y z r g b` 扩展顶点色，兼容 Alliedstar 系软件）：

```python
with open('ligexiang_ring_2mm_gingiva.obj', 'w') as f:
    cc = Cn[:, :3].astype(float) / 255.0
    for i in range(len(Vn)):
        f.write("v %.4f %.4f %.4f %.4f %.4f %.4f\n" %
                (Vn[i,0], Vn[i,1], Vn[i,2], cc[i,0], cc[i,1], cc[i,2]))
    for t in Fn:
        f.write("f %d %d %d\n" % (t[0]+1, t[1]+1, t[2]+1))
```

### 第 5 步：可视化验证

用 matplotlib Poly3DCollection 渲染整体 + 局部放大图，确认：环带为实心连续面片、沿双侧牙弓分布、扇贝状牙龈缘外形贴合牙颈、颜色为真实组织色。

## 5. 结果

| 指标 | 数值 |
|---|---|
| 环形带顶点 | 57345 |
| 环形带面片 | 19115 |
| 环形带面积 | 约 440 mm² |
| 牙齿标注区面积（参考） | 约 1724 mm² |

## 6. 踩过的坑（经验记录）

1. **顶点级判定产生破洞**：三角形 3 顶点全部 ≤2mm 才保留时，跨边界三角形被丢弃，环带变成空心细边框。改用面级"顶点距离均值 ≤2mm"判定解决。
2. **OBJ 与 PLY 顶点数不同**：OBJ 是分裂顶点格式（378153），PLY 是焊接顶点（64022），不能按顶点对应，必须**按面索引映射**（两者面片一一对应）。
3. **颜色丢失的假象**：二进制 PLY 带 alpha 通道时部分查看器不显示颜色；且 2mm 细环带在整体视图下视觉上像"轮廓线"，需局部放大确认是否实心。
4. **trimesh 5.x API 变化**：`ColorVisuals` 需用 `vertex_colors=` 关键字参数（旧版 `colors=` 已废弃）。

## 7. 文件清单（最终保留）

```
ligexiang_mvp/
├── ligexiang_lower.obj              # 原始扫描模型（真实组织色）
├── ligexiang_lower_colored.ply      # 牙齿颜色标注版
├── ligexiang_ring_2mm_gingiva.ply   # ★ 交付：环形 2mm 真实牙龈
├── ligexiang_ring_2mm_gingiva.obj   # ★ 交付：同内容 OBJ 格式
└── 环形2mm牙龈分割流程文档.md        # 本文档
```

## 8. 可调参数

- **环带宽度**：第 3 步中的 `2.0`（改 1.0 / 3.0 即得 1mm / 3mm 环带）
- **单侧环带**：在面级判定后额外按法向量或坐标过滤（如只保留颊侧）
- **判定方式**：均值 ≤2mm 会让带宽有 ±0.5mm 级别的过渡；若需更严格的 2mm 边界，可改用面重心距离 + 边长一半容差
