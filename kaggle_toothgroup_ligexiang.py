# %% [markdown]
# 上下颌口扫分割：ToothGroupNetwork 比赛 FinalModel
# 针对已启用的 Kaggle Python 3.13 / PyTorch 2.11 / CUDA 13 / T4 ×2。
# 开启 Internet，按顺序运行。代码保留现有 GPU PyTorch，不降级系统环境。
# 官方源码：https://github.com/limhoyeon/ToothGroupNetwork/tree/challenge_branch
# 输出是预测牙位和牙齿实例，不是人工标注；没有真值时不计算准确率。

# %%
# 1. 配置、GPU 检查和安装依赖
from pathlib import Path
import ast
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
import torch

DATA = Path('/kaggle/input/datasets/niexinyustarbeauty/3d-data-processing')
WEIGHTS = DATA / 'ckpts(challenge)'
WORK = Path('/kaggle/working/ligexiang_tgnet')
REPO = WORK / 'ToothGroupNetwork'
COMMIT = 'f184332d358af44dd5f96585020a6aa1d6aeb1ca'
GPU_IDS = [0, 1]  # 上颌用第 0 张卡，下颌用第 1 张卡；串行可改成 [0]
SEED = 2026
WORK.mkdir(parents=True, exist_ok=True)

def run(cmd, cwd=None, env=None, logfile=None):
    """显示进度并在命令失败时停止，避免用残缺结果继续运行。"""
    print('运行:', ' '.join(map(str, cmd)), flush=True)
    handle = open(logfile, 'w', encoding='utf-8') if logfile else None
    try:
        with subprocess.Popen(list(map(str, cmd)), cwd=cwd, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, bufsize=1) as proc:
            for line in proc.stdout:
                print(line, end='', flush=True)
                if handle:
                    handle.write(line)
                    handle.flush()
            code = proc.wait()
        if code:
            raise RuntimeError(f'命令失败，退出码 {code}；日志：{logfile}')
    finally:
        if handle:
            handle.close()

assert DATA.is_dir(), f'没有找到数据集：{DATA}'
assert torch.cuda.is_available(), '请先启用 Kaggle GPU。'
assert all(0 <= i < torch.cuda.device_count() for i in GPU_IDS), 'GPU_IDS 超出可用范围。'
nvcc = shutil.which('nvcc')
assert nvcc, '找不到 nvcc；需要 Kaggle GPU 开发环境。'
nvcc_text = subprocess.check_output([nvcc, '--version'], text=True)
nvcc_version = re.search(r'release (\d+\.\d+)', nvcc_text).group(1)
assert nvcc_version.split('.')[0] == torch.version.cuda.split('.')[0], 'nvcc 与 PyTorch CUDA 主版本不一致。'
print('Python:', sys.version.split()[0], '| PyTorch:', torch.__version__, '| CUDA:', torch.version.cuda)
for gpu in GPU_IDS:
    print(f'GPU {gpu}: {torch.cuda.get_device_name(gpu)}')

# 仅补齐依赖，不重新安装 torch，不强制降级 numpy。
run([sys.executable, '-m', 'pip', 'install', '--no-cache-dir',
     'open3d==0.20.0', 'trimesh', 'scikit-learn', 'scipy', 'matplotlib',
     'plotly', 'PyYAML', 'ninja', 'setuptools', 'wheel'],
    logfile=WORK / 'install.log')

# %%
# 2. 固定官方源码版本，适配 CUDA 编译，检查权重
if not REPO.exists():
    run(['git', 'clone', '--branch', 'challenge_branch', '--single-branch',
         'https://github.com/limhoyeon/ToothGroupNetwork.git', REPO])
    run(['git', 'checkout', '--detach', COMMIT], cwd=REPO)
head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip()
assert head == COMMIT, f'源码版本不符，请为本任务使用新的工作目录：{head}'

required_weights = [
    '0707_cosannealing_val.h5',
    '0809_sched_v2_fixed_Flip(fixed)_weight0.1_val.h5',
    '0809_reverse_sched_v2_fixed_Flip(fixed)_weight0.1_val.h5',
    '0805_mask_model_val.h5',
    '0808_sched_fixed_tf_cbl_2.0_second_Flip_val.h5',
    '0809_reverse_sched_fixed_tf_cbl_2.0_second_Flip_val.h5',
    '0805_bd_cbl_normal_rand_crop_4608_val.h5',
]
(REPO / 'ckpts').mkdir(exist_ok=True)
for name in required_weights:
    source = WEIGHTS / name
    assert source.is_file(), f'缺少权重：{source}'
    target = REPO / 'ckpts' / name
    if target.is_symlink():
        assert target.resolve() == source.resolve(), f'权重链接指向别处：{target}'
    elif target.exists():
        raise RuntimeError(f'发现非本流程创建的权重文件，请检查：{target}')
    else:
        target.symlink_to(source)

# 原有 THC 头文件已移除；这些文件没有使用 THC 函数，可删除无用 include。
for path in (REPO / 'external_libs/pointops/src').rglob('*.cpp'):
    content = path.read_text(encoding='utf-8')
    content = content.replace('#include <THC/THC.h>', '')
    path.write_text(content, encoding='utf-8')

# 不再编译 CUDA 13 不支持的 sm_61；由 TORCH_CUDA_ARCH_LIST 选择当前 GPU。
setup_text = '''from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
from glob import glob
sources = ["src/pointops_api.cpp"] + sorted(glob("src/*/*.cpp")) + sorted(glob("src/*/*.cu"))
setup(name="pointops", version="0.0.0", ext_modules=[CUDAExtension(
    "pointops_cuda", sources,
    extra_compile_args={"cxx": ["-O2"], "nvcc": ["-O2"]})],
    cmdclass={"build_ext": BuildExtension})
'''
(REPO / 'external_libs/pointops/setup.py').write_text(setup_text, encoding='utf-8')

# 明确以 state_dict 方式读取权重，先加载至 CPU；不启用任意对象反序列化。
class LoadPatch(ast.NodeTransformer):
    def visit_Call(self, node):
        self.generic_visit(node)
        if (isinstance(node.func, ast.Attribute) and node.func.attr == 'load'
                and isinstance(node.func.value, ast.Name) and node.func.value.id == 'torch'):
            node.keywords = [k for k in node.keywords if k.arg not in ('weights_only', 'map_location')]
            node.keywords += [ast.keyword(arg='weights_only', value=ast.Constant(True)),
                              ast.keyword(arg='map_location', value=ast.Constant('cpu'))]
        # 保留旧版 sklearn KMeans 的 n_init=10 默认行为。
        if isinstance(node.func, ast.Name) and node.func.id == 'KMeans':
            if not any(k.arg == 'n_init' for k in node.keywords):
                node.keywords.append(ast.keyword(arg='n_init', value=ast.Constant(10)))
        return node

for name in ('inference_pipeline_final.py', 'inference_pipeline_mid.py', 'tsg_utils.py'):
    path = REPO / name
    tree = LoadPatch().visit(ast.parse(path.read_text(encoding='utf-8')))
    path.write_text(ast.unparse(ast.fix_missing_locations(tree)) + '\n', encoding='utf-8')

ENV = os.environ.copy()
ENV.update({
    'CUDA_HOME': str(Path(nvcc).resolve().parent.parent),
    'TORCH_CUDA_ARCH_LIST': ';'.join(sorted({
        '.'.join(map(str, torch.cuda.get_device_capability(i))) for i in GPU_IDS
    })),
    'MAX_JOBS': '2', 'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2',
    'MPLBACKEND': 'Agg', 'PYTHONUNBUFFERED': '1',
})
run([sys.executable, '-m', 'pip', 'install', '--no-build-isolation', '--no-deps',
     '--force-reinstall', './external_libs/pointops'], cwd=REPO, env=ENV,
    logfile=WORK / 'pointops_build.log')

smoke = '''import torch
from external_libs.pointops.functions import pointops
torch.manual_seed(2026)
xyz = torch.rand(128, 3, device="cuda").contiguous()
off = torch.tensor([128], dtype=torch.int32, device="cuda")
new_off = torch.tensor([16], dtype=torch.int32, device="cuda")
idx = pointops.furthestsampling(xyz, off, new_off)
assert idx.numel() == 16 and idx.unique().numel() == 16
assert idx.min() >= 0 and idx.max() < 128
q = xyz[:16].contiguous()
near, dist = pointops.knnquery(4, xyz, q, off, new_off)
expected = torch.cdist(q, xyz, compute_mode="donot_use_mm_for_euclid_dist").topk(4, largest=False).values
torch.cuda.synchronize()
assert torch.allclose(dist, expected, atol=1e-5), "pointops KNN numerical check failed"
from inference_pipeline_final import InferencePipelineFinal
print("CUDA sampling / KNN numerical checks and model imports PASSED")
'''
run([sys.executable, '-c', smoke], cwd=REPO, env=ENV,
    logfile=WORK / 'pointops_check.log')

# %% [markdown]
# 3. 准备 OBJ，并查看输入方向
# 保留原始顶点顺序，不合并顶点、不自动旋转、不缩放坐标。
# 支持空行、v/vt/vn、v//vn 和负索引；仅接受三角网格，以免错误切分非凸多边形。
# 模型要求坐标方向与官方示意图一致，特别是 Y 轴指向牙弓后方。
# 先对照下方预览与官方图；方向不符时不要把未经校正的牙位当作可信结果。
# 官方方向图：https://user-images.githubusercontent.com/70117866/233266358-1f7139ff-3921-44d8-b5bf-1461645de2b3.png
# 如已知应施加的旋转，可在 ROTATIONS 中填写对应的 3×3 旋转矩阵。
# 输出 PLY/CSV 仍使用原始坐标。预览仅抽样显示，预测及导出使用全部顶点。

# %%
import numpy as np
import plotly.graph_objects as go

# 上颌摆正矩阵：由咬合平面拟合得到（消除约 6.6 度前倾 + 1.8 度横滚；
# 扇区最低点迭代拟合，牙尖残差 std 1.64mm）。模型本身未颠倒、Y 已指向后方。
ROTATIONS = {
    'upper': np.array([[0.999514, 0.001720, 0.031140],
                       [0.001720, 0.993917, -0.110114],
                       [-0.031140, 0.110114, 0.993431]]),
    'lower': np.eye(3),
}
RUN_DIR = WORK / ('run_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
INPUT = RUN_DIR / 'input' / 'ligexiang'
OUTPUT = RUN_DIR / 'results'
INPUT.mkdir(parents=True)
OUTPUT.mkdir()

def read_obj_ordered(path):
    vertices, faces = [], []
    with open(path, encoding='utf-8-sig') as handle:
        for line_no, raw in enumerate(handle, 1):
            parts = raw.partition('#')[0].split()
            if not parts:
                continue
            if parts[0] == 'v':
                if len(parts) < 4:
                    raise ValueError(f'{path}:{line_no}: 顶点坐标不完整')
                vertices.append([float(x) for x in parts[1:4]])
            elif parts[0] == 'f':
                if len(parts) != 4:
                    raise ValueError(f'{path}:{line_no}: 非三角形面；请先三角化网格。')
                face = []
                for token in parts[1:]:
                    index = int(token.split('/')[0])
                    if index == 0:
                        raise ValueError(f'{path}:{line_no}: OBJ 索引不能为 0')
                    face.append(index - 1 if index > 0 else len(vertices) + index)
                if min(face) < 0:
                    raise ValueError(f'{path}:{line_no}: 负索引越界')
                faces.append(face)
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    if not len(vertices) or not len(faces):
        raise ValueError(f'{path}: 空网格')
    if not np.isfinite(vertices).all() or faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError(f'{path}: 无效坐标或面索引')
    return vertices, faces

records = []
for jaw in ('upper', 'lower'):
    source = DATA / f'ligexiang_{jaw}.obj'
    vertices, faces = read_obj_ordered(source)
    rotation = np.asarray(ROTATIONS[jaw], dtype=float)
    assert rotation.shape == (3, 3) and np.allclose(rotation.T @ rotation, np.eye(3)), '需要正交旋转矩阵'
    assert np.isclose(np.linalg.det(rotation), 1), '不接受镜像变换，以免颠倒左右牙位'
    aligned = vertices @ rotation.T
    assert np.ptp(aligned[:, 1]) > 1e-8, 'Y 方向跨度为 0，模型无法归一化。'
    if len(vertices) < 24000:
        raise ValueError(f'{jaw} 只有 {len(vertices)} 个顶点；此流程需要至少 24000 个顶点，请保留原始高分辨率口扫。')
    target = INPUT / source.name
    with open(target, 'w', encoding='utf-8', newline='\n') as handle:
        for xyz in aligned:
            handle.write('v ' + ' '.join(format(float(x), '.17g') for x in xyz) + '\n')
        for tri in faces:
            handle.write('f ' + ' '.join(str(int(x) + 1) for x in tri) + '\n')
    # 同一索引位置保留原始坐标，结果不需要最近邻映射。
    np.savez(INPUT / f'{source.stem}_original.npz', vertices=vertices, faces=faces)
    record = {'jaw': jaw, 'source': str(source), 'input': str(target),
              'vertices': len(vertices), 'faces': len(faces),
              'sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
              'rotation': rotation.tolist()}
    records.append(record)
    print(f'{jaw}: {len(vertices):,} 个顶点，{len(faces):,} 个三角面')
    pick = np.random.default_rng(SEED).choice(len(vertices), min(40000, len(vertices)), replace=False)
    xyz = aligned[pick]
    fig = go.Figure(go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2],
                               mode='markers', marker={'size': 1, 'color': '#76a9cc'}))
    fig.update_layout(title=f'{jaw}：模型输入方向（请对照官方方向图）',
                      scene={'aspectmode': 'data', 'xaxis_title': 'X',
                             'yaxis_title': 'Y — should point posteriorly', 'zaxis_title': 'Z'})
    fig.write_html(str(RUN_DIR / f'{jaw}_input_preview.html'), include_plotlyjs=True)
    try:
        from IPython import get_ipython
        if get_ipython() is not None:
            fig.show()
    except ImportError:
        pass

manifest = {'model': 'ToothGroupNetwork challenge FinalModel', 'commit': COMMIT,
            'seed': SEED, 'python': sys.version, 'torch': torch.__version__,
            'cuda': torch.version.cuda, 'gpu_ids': GPU_IDS, 'inputs': records,
            'checkpoints': required_weights,
            'notes': ['Original train/eval behavior is preserved.',
                      'Labels refer to original OBJ vertex order, zero-based CSV indices.',
                      'Coordinate units are inherited from OBJ, not assumed to be mm.',
                      'Orientation must match the official challenge convention.']}
(OUTPUT / 'run_manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
run([sys.executable, '-m', 'pip', 'freeze'], logfile=OUTPUT / 'environment.txt')
patch_text = subprocess.check_output(['git', 'diff'], cwd=REPO, text=True)
(OUTPUT / 'compatibility.patch').write_text(patch_text, encoding='utf-8')

# %%
# 4. 写入执行文件：分割 + 原始顶点顺序校验 + 彩色 PLY / CSV / HTML
worker_text = r'''
from pathlib import Path
import colorsys
import csv
import json
import random
import sys
import time
import numpy as np
import torch
import trimesh
import plotly.graph_objects as go
from inference_pipeline_final import InferencePipelineFinal
from predict_utils import ScanSegmentation

scan = Path(sys.argv[1])
out = Path(sys.argv[2])
seed = int(sys.argv[3])
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.set_num_threads(2)
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
original = np.load(scan.with_name(scan.stem + "_original.npz"))
vertices, faces = original["vertices"], original["faces"]
jaw = scan.stem.rsplit("_", 1)[-1]
print("Starting", scan.name, "on", torch.cuda.get_device_name(0), flush=True)
start = time.monotonic()
model = ScanSegmentation(InferencePipelineFinal())
# 保留官方 train()/BatchNorm 行为；不擅自改成 eval()。
with torch.no_grad():
    labels, instances, returned_jaw = model.predict([str(scan)])
labels = np.asarray(labels, dtype=np.int32)
instances = np.asarray(instances, dtype=np.int32)
if returned_jaw != jaw or labels.shape != (len(vertices),) or instances.shape != labels.shape:
    raise ValueError("预测长度或颌别与原始 OBJ 不匹配，停止导出。")
allowed = {0} | (set(range(11, 19)) | set(range(21, 29)) if jaw == "upper"
                 else set(range(31, 39)) | set(range(41, 49)))
if not set(np.unique(labels)).issubset(allowed):
    raise ValueError("预测中有超出该颌 FDI 范围的标签，请检查模型。")
if not np.any(labels):
    raise ValueError("未检测到任何牙齿；检查方向及网格内容，停止导出。")
payload = {"id_patient": "ligexiang", "jaw": jaw,
           "labels": labels.tolist(), "instances": instances.tolist()}
(out / f"{scan.stem}.json").write_text(json.dumps(payload), encoding="utf-8")
np.savez_compressed(out / f"{scan.stem}_labels.npz", labels=labels, instances=instances)

unique = sorted(int(x) for x in np.unique(labels))
palette = {0: [175, 175, 175, 255]}
for fdi in unique:
    if fdi:
        rgb = colorsys.hsv_to_rgb((fdi * 0.61803398875) % 1, 0.7, 0.95)
        palette[fdi] = [round(c * 255) for c in rgb] + [255]
colors = np.asarray([palette[int(x)] for x in labels], dtype=np.uint8)
mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
mesh.visual.vertex_colors = colors
mesh.export(out / f"{scan.stem}_colored.ply")
with open(out / f"{scan.stem}_vertex_labels.csv", "w", newline="", encoding="utf-8-sig") as handle:
    writer = csv.writer(handle)
    writer.writerow(["vertex_index_0based", "x", "y", "z", "predicted_fdi", "instance_id"])
    writer.writerows((i, *map(float, xyz), int(labels[i]), int(instances[i]))
                     for i, xyz in enumerate(vertices))

# 每个三角形面积均分给三个顶点，再按预测牙位汇总；边界处属于近似估计。
triangles = vertices[faces]
face_area = 0.5 * np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                       triangles[:, 2] - triangles[:, 0]), axis=1)
vertex_area = np.bincount(faces.reshape(-1), weights=np.repeat(face_area / 3, 3), minlength=len(vertices))
rows = []
for fdi in unique:
    mask = labels == fdi
    xyz = vertices[mask]
    rows.append({"jaw": jaw, "predicted_fdi": fdi, "vertex_count": int(mask.sum()),
                 "area_input_units_squared": float(vertex_area[mask].sum()),
                 "centroid_x": float(xyz[:, 0].mean()), "centroid_y": float(xyz[:, 1].mean()),
                 "centroid_z": float(xyz[:, 2].mean())})
with open(out / f"{scan.stem}_summary.csv", "w", newline="", encoding="utf-8-sig") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

fig = go.Figure()
rng = np.random.default_rng(seed)
for fdi in unique:
    indices = np.flatnonzero(labels == fdi)
    limit = 8000 if fdi == 0 else 2500
    if len(indices) > limit:
        indices = rng.choice(indices, limit, replace=False)
    xyz = vertices[indices]
    rgb = palette[fdi][:3]
    name = "0: gingiva/background" if fdi == 0 else f"Predicted FDI {fdi}"
    fig.add_trace(go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="markers", name=name,
                              marker={"size": 1.5, "color": f"rgb({rgb[0]},{rgb[1]},{rgb[2]})"}))
fig.update_layout(title=f"{scan.stem} — predicted labels (sampled preview)", scene={"aspectmode": "data"})
fig.write_html(str(out / f"{scan.stem}_preview.html"), include_plotlyjs=True)
print("Predicted FDI:", [x for x in unique if x], flush=True)
print(f"DONE: {time.monotonic() - start:.1f} seconds", flush=True)
'''
WORKER = REPO / 'kaggle_predict_one.py'
WORKER.write_text(worker_text, encoding='utf-8')

# %% [markdown]
# 5. 执行上下颌分割
# 两张卡分别运行一个独立进程，不会把两卡显存合并。
# 每个进程的日志保存在对应的 upper/lower 日志文件；若失败，打印末尾错误并停止。
# 初次编译及 FinalModel 推理可能较慢。没有实际 GPU/权重运行记录前，不能保证所有旧模型兼容问题都已排除。

# %%
jobs = []
failed = []
try:
    for index, jaw in enumerate(('upper', 'lower')):
        gpu = GPU_IDS[index % len(GPU_IDS)]
        job_env = ENV.copy()
        job_env['CUDA_VISIBLE_DEVICES'] = str(gpu)
        log_path = OUTPUT / f'{jaw}_inference.log'
        log_handle = open(log_path, 'w', encoding='utf-8')
        cmd = [sys.executable, '-u', str(WORKER), str(INPUT / f'ligexiang_{jaw}.obj'), str(OUTPUT), str(SEED)]
        proc = subprocess.Popen(cmd, cwd=REPO, env=job_env, stdout=log_handle, stderr=subprocess.STDOUT)
        jobs.append((jaw, proc, log_handle, log_path))
        print(f'{jaw} 已启动：GPU {gpu}；日志 {log_path}', flush=True)
        if len(GPU_IDS) == 1:
            proc.wait()
    while any(proc.poll() is None for _, proc, _, _ in jobs):
        print('运行状态:', {jaw: ('运行中' if proc.poll() is None else f'结束({proc.returncode})')
                            for jaw, proc, _, _ in jobs}, flush=True)
        time.sleep(20)
finally:
    for jaw, proc, handle, log_path in jobs:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        handle.close()
        tail = log_path.read_text(encoding='utf-8', errors='replace').splitlines()[-35:]
        print(f'\n{jaw} 日志末尾：\n' + '\n'.join(tail))
        if proc.returncode != 0:
            failed.append(jaw)
if failed:
    raise RuntimeError(f'{failed} 执行失败；请保留并提供上述日志，不能将已有部分文件视为完整结果。')

# %%
# 6. 核对结果、生成下载包
all_rows = []
for record in records:
    stem = f'ligexiang_{record["jaw"]}'
    result = json.loads((OUTPUT / f'{stem}.json').read_text(encoding='utf-8'))
    assert len(result['labels']) == record['vertices'] == len(result['instances'])
    with open(OUTPUT / f'{stem}_summary.csv', encoding='utf-8-sig') as handle:
        all_rows.extend(csv.DictReader(handle))
    predicted = sorted(set(result['labels']) - {0})
    print(record['jaw'], '预测牙位:', predicted, '；不同牙位标签数:', len(predicted))
with open(OUTPUT / 'both_jaws_summary.csv', 'w', newline='', encoding='utf-8-sig') as handle:
    writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
    writer.writeheader()
    writer.writerows(all_rows)
for name in ('install.log', 'pointops_build.log', 'pointops_check.log'):
    shutil.copy2(WORK / name, OUTPUT / name)
(OUTPUT / 'README.txt').write_text(
    'JSON/NPZ: 每个原始 OBJ 顶点的预测 FDI 标签及实例编号。\n'
    '标签 0 为牙龈/背景；FDI 标签需要结合彩色三维图人工核对。\n'
    'PLY: 原始坐标和面，按预测 FDI 着色。CSV 顶点索引从 0 开始。\n'
    'summary: 表面面积按三角面均分到顶点估算，单位为原始 OBJ 坐标单位的平方。\n'
    'HTML: 抽样点云预览，可旋转/缩放；完整结果在 PLY 和 JSON 中。\n'
    '没有真实标注，未计算 Dice/IoU/准确率；不同牙位标签数不等同于已核实的临床牙齿数。\n',
    encoding='utf-8')
archive_base = Path('/kaggle/working') / f'ligexiang_results_{RUN_DIR.name}'
archive = shutil.make_archive(str(archive_base), 'zip', OUTPUT)
print('\n结果目录:', OUTPUT)
print('下载包:', archive)
try:
    from IPython.display import display, FileLink
    display(FileLink(archive))
except ImportError:
    pass
