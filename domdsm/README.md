# DOM + DSM → LoD-2 建筑重建（适配层）

从**正射影像（DOM）**与**数字表面模型（DSM）**生成建筑 LoD-2 模型，
并可导出「地形 + 建筑」一体的 `scene.glb`。

本目录只包含**本项目编写的适配层与工具**，不含重建算法本体。
算法来自俄亥俄州立大学 **SAT2LoD2**，须自行获取（见 `source/README.md`）。

---

## 一、环境

在 TRELLIS 既有 Python 环境中**只追加**依赖，不修改任何已有版本：

```bash
pip install -r requirements.txt
```

```
rasterio==1.3.11  affine==3.0.1  rdp==0.8  pyshp==2.3.1
fast-simplification==0.2.0  yacs==0.1.8
```

实测保持不变的版本：`numpy 1.26.3`、`scipy 1.14.1`、`trimesh 4.5.3`、
`torch 2.1.2+cu121`、`scikit-image 0.24.0`、`opencv 4.10.0`。

**不引入** PyQt5 / pyrender / PyOpenGL / pyglet：

| 上游依赖 | 本项目的替代 |
| --- | --- |
| PyQt5（仅进度条与弹窗） | `sat2lod2_compat.py` 里的 headless 桩，进度写 stdout |
| pyrender + PyOpenGL（出图） | `potsdam_render_gl.py`，用环境自带的 moderngl |

该算法**不需要 GPU**，纯 CPU 即可运行。

---

## 二、快速开始

```bash
# 1) 放置上游源码（一次性）
#    见 source/README.md，需接受 OSU EULA

# 2) 重建
python dom_dsm_reconstruct_cli.py \
  --dom  /data/dom.tif \
  --dsm  /data/dsm.tif \
  --output-dir /output/lod2/area_01

# 3) 合成地形 + 建筑（导出 scene.glb）
python potsdam_scene_export.py \
  --dom /data/dom.tif --dsm /data/dsm.tif \
  --result-dir /output/lod2/area_01
```

### 输入要求

| 项 | 要求 |
| --- | --- |
| DOM | GeoTIFF，≥ 3 波段 RGB |
| DSM | GeoTIFF，**浮点型**，每像素**最高**高程（不是 nDSM） |
| 网格 | 两幅栅格必须**同投影、同尺寸、同仿射变换**，否则返回 3 |
| 掩膜 | 可选 `--building-mask`；不传则按离地高度 + 绿度自动生成 |
| 世界文件 | `<dom>.tfw`，缺失时按 TIFF 仿射参数自动补写 |

### 主要参数

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--dom` / `--dsm` / `--output-dir` | 必填 | 输出目录须为空 |
| `--building-mask` | 自动生成 | 非 0 即建筑 |
| `--length-px` | 45 | 矩形拟合最短边长（像素） |
| `--workers` | 1 | 1–4，超过返回 2 |
| `--roof-only` | 关 | 只保留屋顶模型 |

### 退出码

| 码 | 含义 |
| --- | --- |
| 0 | 成功 |
| 1 | 路径或输出目录校验失败 |
| 2 | 命令行参数非法 |
| 3 | DOM/DSM 缺失、不可读、网格或坐标系不一致 |
| 4 | 运行环境检查未通过 |
| 9 | 重建或导出异常 |

---

## 三、输出

`dom_dsm_reconstruct_cli.py` 在 `--output-dir` 下写出：

```
building_model.obj / .mtl      仅建筑体块，带墙体
model_texture.jpg              正射投影贴图
building_model_roof.obj        仅屋顶
building_3dmodel.json          每个建筑基元的参数
building_polygon.json          二维轮廓
building_rectangle.json        分解后的矩形单元
building_corner.json           角点
building_mask.png              本次实际使用的掩膜
invocation.json                输入、参数、上游提交号
run_summary.json               状态与结果路径
log/
```

`potsdam_scene_export.py` 额外写出：

```
scene.glb        地形 + 建筑，GLB 双 primitive，各自带贴图
terrain_only.glb 仅 DSM 地形（可选）
```

### 为什么需要 scene.glb

**SAT2LoD2 只重建建筑，从不输出地面**，这是算法固有边界。
单独看 `building_model.obj` 会得到一组"漂浮的建筑块"，没有地面参照。

`scene.glb` 把两部分合成一个文件：

| primitive | 内容 | 几何量（Potsdam 60×60 m 案例） |
| --- | --- | --- |
| `terrain` | DSM 真实高程网格 + DOM 正射贴图 | ~717,600 面 |
| `buildings` | SAT2LoD2 LoD-2 拟合结果 | 404–2,184 面 |

两者共用同一局部坐标系（x=东、y=上、z=南），由裁片的
`site_origin_east_north_height_m` 锚点对齐，建筑包围盒落在对应地形范围内。

> **写成双 primitive 而非合并 mesh**：trimesh 每个 mesh 只能保留一套材质，
> 拼接会导致建筑贴图丢失。

---

## 四、兼容层说明

`sat2lod2_compat.py` 解决 numpy / trimesh / PyQt5 的版本漂移，
**上游源码一个字节都没改**（在 `source/SAT2LoD2` 内 `git status` 保持干净）：

| 上游写法 | 问题 | 处理 |
| --- | --- | --- |
| `np.int` | numpy ≥1.24 已移除 | 补回别名（仅用作切片索引，语义等价） |
| `np.array([float, arr, arr, int])` | 1.24 起拒绝不规则嵌套 | 捕获 `inhomogeneous shape` 后回退 `dtype=object` |
| `x != []`（12 处） | 1.26 直接抛 ValueError | AST 在导入期重写为 `len(x) > 0` |
| `simplify_quadratic_decimation` | trimesh 4.x 已移除 | 映射到 `simplify_quadric_decimation(face_count=...)` |
| `PyQt5` | 仅用于进度条/弹窗 | 桩替换，headless 运行 |

> AST 重写必须**绕过 `__pycache__`**（Loader 覆写 `get_code`），
> 否则会加载旧字节码而静默失效。

### 渲染

`potsdam_render_gl.py` 用 moderngl + Mesa llvmpipe 做离屏渲染，需要：

```bash
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6   # conda 的 libstdc++ 旧于 libLLVM-15
export LIBGL_DRIVERS_PATH=/usr/lib/x86_64-linux-gnu/dri
export LIBGL_ALWAYS_SOFTWARE=1
```

`LD_PRELOAD` 必须**在进程启动前**生效，运行时设置 `os.environ` 无效，
因此渲染子进程通过 `env=` 传入。

---

## 五、验证过的结果

Potsdam `2_10` 瓦片，60×60 m 裁片，10 cm 网格，单 worker、纯 CPU：

| 案例 | 场景 | 掩膜覆盖 | 建筑基元 | 输出面数 | 耗时 |
| --- | --- | ---: | ---: | ---: | ---: |
| A1 | 坡屋顶 + 树木 | — | — | 2,184 | — |
| A2 | 公路旁大屋顶 | 87.6%¹ | 25 | 1,028 | 63 s |
| A3 | 公寓 + 支路 | — | — | 564 | 236 s |
| B1 | 密集联排住宅 | 23.4% | 15 | 1,239 | 420 s |
| B2 | 独立式住宅 | 28.1% | 27 | 1,412 | 536 s |
| B3 | 长条公寓楼 | 39.9% | 25 | 404 | 956 s |

¹ A2 的掩膜为官方语义标签；其余为自动生成的掩膜覆盖比例。

**注意**：B3 掩膜最大、耗时最长，输出面数却最少。原因是长条连续屋面用少量大矩形
即可覆盖，不像分散小屋顶需要逐栋拟合。**输出面数不能当作建筑数量或质量指标。**

---

## 六、结果边界

1. `terrain` 是 **DSM 表面**，包含植被、围墙等一切高于地面的地物，**不是纯裸地**
2. 建筑**立面贴图由正射影像垂直投影得到**，不是立面实拍，墙面会拉伸
3. DSM 只记录每像素最高高程，**被遮挡的地面和立面不会被重建**
4. 只重建掩膜判定为建筑的部分
5. 输出是 **LoD-2 简化体块**，未做几何精度评定，不能作为实测尺寸或精度证明
6. 建筑基元数 ≠ 建筑栋数

---

## 七、许可

本目录下所有文件由本项目编写，可随 TRELLIS 离线包分发。

**SAT2LoD2 本体不在此仓库**，其许可为俄亥俄州立大学 EULA：

- 仅限**内部非商业**使用
- **禁止**以任何方式向第三方分发、传输或展示
- **禁止**修改、翻译、改编、合并或制作衍生作品

因此本仓库只包含适配层，使用方须自行获取上游并遵守其许可。
