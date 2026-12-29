# Local changes to the OpenVLA code bases

`external/openvla/` and `external/openvla-oft/` are checkouts of public repositories
with a small number of local edits. These patch files hold exactly those edits, so the
two folders can be rebuilt from upstream at any time.

| Folder | Upstream | Base commit | Patch | What the patch adds |
|---|---|---|---|---|
| `external/openvla-oft/` | https://github.com/moojink/openvla-oft | `e4287e94541f459edc4feabc4e181f537cd569a8` | `openvla-oft.patch` | `PANDA_D3` / `PANDA_D4` constants (chunk 8, action 7, proprio 8, BOUNDS_Q99) and the `panda_pickplace_d3` / `panda_pickplace_d4` dataset registrations |
| `external/openvla/` | https://github.com/openvla/openvla | `c8f03f48af692657d3060c19588038c7220e9af9` | `openvla.patch` | Panda dataset registrations used by notebooks OpenVLA10–22 (multi-view, single-view, rotation recovery, D1) |

`openvla-oft` is used by OpenVLA23–51, TactilePipeline01/02 and the world-model / safety-filter
work. `openvla` is only used by the older notebooks OpenVLA10–22.

## Rebuild a folder from upstream

```bash
cd external
git clone https://github.com/moojink/openvla-oft.git
cd openvla-oft
git checkout e4287e94541f459edc4feabc4e181f537cd569a8
git apply ../patches/openvla-oft.patch
```

(Same for `openvla` with its own URL, commit and patch.)

## Install into the `openvla` conda env

Both are installed as editable packages. `--no-deps --no-build-isolation` installs only the
package link and leaves every other package in the environment untouched:

```bash
conda activate openvla
pip install --no-deps --no-build-isolation -e external/openvla
pip install --no-deps --no-build-isolation -e external/openvla-oft
```

Both packages provide a module called `prismatic`. A plain `import prismatic` loads the one
from `external/openvla`. Notebooks 23+ put `external/openvla-oft` first on `PYTHONPATH`
(`OFT_REPO`), so their workers use the OFT version.

If either folder moves, uninstall it (`pip uninstall openvla openvla-oft`) and install it
again from the new location. The notebooks also set the path in `OFT_REPO`.
