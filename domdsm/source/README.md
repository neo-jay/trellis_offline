# Upstream sources are NOT bundled

This directory must be populated by the user before `dom_dsm_reconstruct_cli.py`
can run. Nothing here is distributed by this repository.

Required layout:

```
domdsm/source/
├── SAT2LoD2/
│   ├── code/                 # SAT2LoD2.py, building_*.py, hrnet_seg.py, dsm2mesh.py
│   ├── software/             # optional GUI assets, not needed for the CLI
│   └── license
└── mit_semseg_upstream/
    └── mit_semseg/           # imported transitively by hrnet_seg
```

## SAT2LoD2

Repository: https://github.com/GDAOSU/LOD2BuildingModel
Commit used for the reported results: `dc85a9785713e7fe411f71514c4fc17ba6c9fd00`

**License (read before use)** — The Ohio State University EULA:

- granted **only for internal, non-commercial** purposes;
- the Works **must not be distributed**, transmitted or displayed to third
  parties by sale, rental, lease, lending or **any other means**;
- **no modification**, translation, adaptation, merger or derivative works.

`sat2lod2_compat.py` therefore never edits upstream files on disk. All
compatibility handling (numpy aliases, ragged arrays, removed trimesh API,
headless PyQt5 stub, `x != []` comparisons) is applied **in-process at import
time**. `git status` inside `source/SAT2LoD2` stays clean.

Because redistribution is prohibited, this repository intentionally contains
none of the upstream code. Obtain it yourself and comply with the EULA.

## mit_semseg

Imported by `hrnet_seg.py` at module import time even when a building mask is
supplied (so the segmentation branch is never executed). Source archive used:
SHA-256 `30a84d58aba721ec52d8c1be9e0182b31b2927cd3329b8e7bd1de73368237bbf`.
