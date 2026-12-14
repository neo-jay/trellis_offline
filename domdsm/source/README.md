# 上游源码与可选实验数据

几何重建使用 [GDAOSU/LOD2BuildingModel](https://github.com/GDAOSU/LOD2BuildingModel/tree/dc85a9785713e7fe411f71514c4fc17ba6c9fd00)，固定提交为 `dc85a9785713e7fe411f71514c4fc17ba6c9fd00`。请使用方先核对[原始许可](https://github.com/GDAOSU/LOD2BuildingModel/blob/dc85a9785713e7fe411f71514c4fc17ba6c9fd00/license)中的内部非商业用途、转交与修改限制。仓库仅保留校验清单和接入代码。

联网时由 `run.sh --setup` 从该提交直接下载清单中的文件。离线时由使用方将已获授权的同版本文件放在本目录的 `SAT2LoD2/`，确保 `SAT2LoD2/license` 与 `SAT2LoD2/code/*.py` 层级正确。保留原始字节和换行。可在仓库根目录检查：

```bash
(cd domdsm/source/SAT2LoD2 && sha256sum -c ../../upstream.sha256)
```

所有项目都应显示 OK。已有目录校验失败时脚本不会覆盖，请备份并检查文件层级、版本、换行和下载完整性。

可选 Potsdam 实验将 `top_potsdam_2_10_RGB.tif`、`dsm_potsdam_02_10.tif` 和对比所需的 `top_potsdam_2_10_label.tif` 放在本目录，保留配套世界文件。固定窗口按 0.05 米像素设计。普通用户使用自己的 DOM 和 DSM 时无需这些文件。
