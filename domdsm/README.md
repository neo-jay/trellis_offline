# DOM/DSM 建筑与地形重建交接

输入同一区域的正射影像和地表高程，输出带纹理的建筑 OBJ 和可直接查看的地形、建筑组合 GLB。默认从高差和颜色估算建筑区域，也支持自行提供掩膜。主流程用 CPU，无需 CUDA、TRELLIS 权重、桌面环境或分割模型。

## 首次安装和验收

在仓库根目录执行。使用 Linux x86_64、Python 3.10（含 venv 和 pip）、Bash、curl、GNU coreutils，确保模块目录可写。首次联网需能访问 Python 包索引和 raw.githubusercontent.com。请先阅读 [上游来源与许可](source/README.md)。

```bash
bash domdsm/run.sh --setup --demo /tmp/domdsm-demo
```

脚本创建独立的 `domdsm/.venv`，安装依赖并检查版本冲突，获取指定版本的 SAT2LoD2 文件并校验 SHA-256。若使用其他位置的 Python 3.10，在首次命令前加 `PYTHON=/实际路径/python`。已配好依赖和源码的环境可用 `--current` 复用当前 python3。

验收程序生成 320 × 320 的合成影像和高程，执行自动掩膜和重建，重新加载 GLB 检查地形、建筑、贴图及建筑范围。末行应显示 `PASS /tmp/domdsm-demo/results/scene.glb`。重复验收请换一个不存在的目录。

## 处理实际数据

```bash
bash domdsm/run.sh --dom /data/dom.tif --dsm /data/dsm.tif \
  --output-dir /data/results/block01 --workers 2
```

首次也可以把 `--setup` 放在 `run.sh` 后直接处理实际数据。安装完成后无需联网。输出目录须为空或不存在。建议先裁一个包含完整建筑的小区域，检查掩膜和模型后再分块处理。大图按像素生成地形网格，内存和文件体积增长较快。

| 输入 | 要求 |
| --- | --- |
| DOM | GeoTIFF，前三波段为 uint8 RGB |
| DSM | 单波段浮点 GeoTIFF，地表绝对高程以米计。先填补空值，当前检查要求 −100 < 最低值 < 最高值 < 1000 |
| 配准 | 同尺寸、同坐标系、相同仿射变换，北向上无旋转。建议使用米制投影、方形像素，直接在 TIFF 中保存地理信息 |
| 可选掩膜 | 追加 `--building-mask /data/mask.png`，同尺寸单通道黑白或灰度 PNG，非零为建筑 |

默认 `--workers 1`，可选 1 至 4。几何拟合长度参数 `--length-px` 默认 45，单位为像素。自动掩膜可能误收树木或漏掉低矮屋顶，先查看 `building_mask.png`，必要时修正后用新目录重跑。无建筑区域可只生成地形。

## 查看与集成

- `scene.glb` 可用 Blender 打开，包含 terrain 和 buildings 两个带贴图的对象，使用局部坐标。请保留原始地理参考数据。
- `building_model.obj`、`building_model.mtl`、`model_texture.jpg` 需一起复制。另有屋顶模型 `building_model_roof.obj` 和建筑参数 `building_3dmodel.json`。
- `run_summary.json` 记录成功输出路径，`invocation.json` 记录参数和运行状态。工作副本在 `log/work/`，可能包含原始数据。
- 只要建筑时用 `domdsm/.venv/bin/python domdsm/dom_dsm_reconstruct_cli.py` 替换上面的 `bash domdsm/run.sh`，参数不变。加 `--roof-only` 会移除完整建筑 OBJ、材质和纹理。

以下示例只导出地形。将 `--include` 换成 `buildings` 或 `both` 时，结果目录须已有匹配的建筑 OBJ 和材质。每次都会写入该目录下的 `scene.glb`，请先保留需要的旧文件。

```bash
mkdir -p /data/results/terrain
domdsm/.venv/bin/python domdsm/potsdam_scene_export.py \
  --dom /data/dom.tif --dsm /data/dsm.tif \
  --result-dir /data/results/terrain --include terrain --stride 2
```

## 离线安装

如果收到 `domdsm-wheelhouse.tar`，在仓库根目录执行 `tar xf domdsm-wheelhouse.tar`，跳过下方第一行。否则在系统架构和 Python 版本相同的联网环境准备依赖包。目标机还需要按 [源码准备说明](source/README.md) 放好已获授权的上游文件。

```bash
python3.10 -m pip wheel -r domdsm/requirements-standalone.txt --wheel-dir ./wheelhouse
# 将 wheelhouse 放到目标机，在仓库根目录执行
WHEELHOUSE="$PWD/wheelhouse" bash domdsm/run.sh --offline --demo /tmp/domdsm-offline
```

## 故障定位与可选实验

主程序退出码 1 表示输出目录冲突，2 表示参数错误，3 表示输入异常，4 表示环境或源码异常，9 表示重建或导出失败。安装阶段请查看 pip、curl 或校验报错。失败时保留终端日志，排查后换新目录重跑。

`potsdam_multi_examples.py` 为指定 Potsdam 2_10 图幅的三个固定窗口实验，依赖另备原始数据和 EGL 渲染环境。使用独立环境的 Python 执行，追加 `--retry` 重试失败案例，`--report` 汇总已有结果。`potsdam_compare.py` 提供裁剪、基线和对比工具。可选离屏渲染在 Debian/Ubuntu 上需 libgl1-mesa-dri、libegl1、libegl-mesa0 和 fonts-dejavu-core。通用重建和内置验收无需这些实验数据。
