"""Episode-level splits and fixed-length tactile windows for the contact world model.

The cache files are generated from T3/baseline's saved tactile videos and labels.  Every
episode remains eligible, including episodes with no slip.  Splits are family-level (a real
demo and every DROPO replay of it stay in one split) to prevent near-duplicate leakage.

Labels are derived from the cached arrays at load time (see `derive_targets`), not taken
verbatim from slip_ground_truth.npz: that file's `slip_binary` and `holding_phase` follow the
*controller's* belief that it is holding the cube, so frames after the cube has already left the
fingers (dropped mid-carry, or released/dropped at the destination) were labelled "slip" and
used as in-hand-pose targets with the cube up to tens of metres away. Measured on the v1 train
split: 97% of slip-positive frames and 22% of pose-supervised frames had no finger contact.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

WINDOW_LEN = 24
WINDOW_STRIDE = 4
# Minimum number of sealed REAL OpenVLA rollouts seeding each held-out split. Since manifest v3 a
# held-out split is these seeds plus every DROPO replay of them (their "family"), so the split
# holds far more episodes than this.
TEST_SIZE = 50
VAL_SIZE = 50
# Target share of ALL cached episodes for validation and for test (each). Reached by generating
# DROPO replays of the sealed seeds only (OpenVLA45 Section 2), never by moving train episodes.
HELDOUT_FRACTION = 0.10
SPLIT_SEED = 20260923
CACHE_FILENAME = "worldmodel_cache.npz"
MANIFEST_FILENAME = "worldmodel_manifest.json"
# v2: val/test = 50 + 50 real rollouts; DROPO replays of them quarantined ("excluded").
# v3: same sealed seeds and identical per-frame labels; each seed's DROPO replays join its split.
MANIFEST_VERSION = 3
# Versions whose labels (derive_targets) match the current one -- a checkpoint trained under any
# of them can be evaluated on the current split. Only the held-out membership differs.
LABEL_COMPATIBLE_MANIFEST_VERSIONS = (2, 3)
# A no-contact gap shorter than this (while the controller holds) is a sensor/contact flicker,
# not a lost object. Measured: 69 of 886 such gaps are 1-2 frames; 802 are >= 6 frames.
LOST_MIN_RUN_FRAMES = 3


def _run_lengths(mask: np.ndarray) -> np.ndarray:
    """Length of the True-run each element belongs to (0 where mask is False)."""
    out = np.zeros(len(mask), dtype=np.int64)
    i = 0
    n = len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            out[i:j] = j - i
            i = j
        else:
            i += 1
    return out


def derive_targets(data: dict) -> dict[str, np.ndarray]:
    """Physically-grounded per-frame targets for one whole cached episode.

    - contact: either GelSight pad touches the cube.
    - pose_mask: controller holding AND real contact -- "in-hand pose" only where the object is
      actually in the hand.
    - slip: rolling-window slip flag, only while in contact (the tactile slip we want to detect).
    - object_lost: controller holding but no contact on either pad for >= LOST_MIN_RUN_FRAMES
      (dropped mid-carry, dropped at the destination, or a grasp that closed on nothing).
    - onset: first frame of the episode that is both holding and in contact (grasp established).
    - slip_regression_mask: contact frames; the continuous delta is meaningless (up to metres)
      once the cube has left the hand.
    """
    holding = np.asarray(data["holding_phase"], dtype=bool)
    contact = np.asarray(data["right_contact_state"], dtype=bool) | np.asarray(
        data["left_contact_state"], dtype=bool
    )
    no_contact_holding = holding & ~contact
    object_lost = no_contact_holding & (_run_lengths(no_contact_holding) >= LOST_MIN_RUN_FRAMES)
    pose_mask = holding & contact
    onset = np.zeros(len(holding), dtype=bool)
    established = np.flatnonzero(pose_mask)
    if len(established):
        onset[established[0]] = True
    return {
        "contact": contact,
        "pose_mask": pose_mask,
        "slip": np.asarray(data["slip_binary"], dtype=bool) & contact,
        "object_lost": object_lost,
        "onset": onset,
        "slip_regression_mask": contact,
    }


def _dropo_seed(dataset_dir: Path, demo_name: str) -> str | None:
    """Real demo whose recorded OpenVLA actions this DROPO episode replayed."""
    text = (dataset_dir / demo_name / "closed_loop_log.json").read_text()
    # The seed key sits near the top of the log; avoid json-parsing a multi-MB records list.
    marker = '"dropo_seed_demo": "'
    start = text.find(marker)
    if start < 0:
        return json.loads(text).get("dropo_seed_demo")
    start += len(marker)
    return text[start : text.index('"', start)]


def discover_cached_episodes(dataset_dir: Path) -> list[dict]:
    """Return metadata for every compatible real and DROPO cache."""
    dataset_dir = Path(dataset_dir)
    episodes: list[dict] = []
    candidates = sorted(dataset_dir.glob("demo_*")) + sorted(dataset_dir.glob("dropo_demo_*"))
    for demo_dir in candidates:
        cache_path = demo_dir / CACHE_FILENAME
        if not demo_dir.is_dir() or not cache_path.is_file():
            continue
        with np.load(cache_path) as cache:
            required = {
                "right_rgb",
                "left_rgb",
                "right_marker_flow",
                "left_marker_flow",
                "slip_binary",
            }
            if not required.issubset(cache.files):
                continue
            n = int(len(cache["slip_binary"]))
            episode = {
                "demo": demo_dir.name,
                "n_frames_cached": n,
                "outcome": str(cache["outcome"]),
                "data_source": str(cache["data_source"]),
            }
        if episode["data_source"] == "dropo_replay":
            episode["dropo_seed_demo"] = _dropo_seed(dataset_dir, demo_dir.name)
        episodes.append(episode)
    return episodes


def family_of(episode: dict) -> str:
    """The real demo an episode belongs with: itself, or the seed a DROPO replay replayed."""
    return episode.get("dropo_seed_demo") or episode["demo"]


def _split_by_family(episodes: list[dict], val_seeds: set[str], test_seeds: set[str]) -> None:
    """A DROPO episode replays the exact start state and action sequence of a real demo, so a
    real demo and its replays are near-duplicates and must never be split apart: every episode
    goes wherever its family's real seed goes."""
    for episode in episodes:
        family = family_of(episode)
        if family in val_seeds:
            episode["split"] = "val"
        elif family in test_seeds:
            episode["split"] = "test"
        else:
            episode["split"] = "train"


def _assign_splits(episodes: list[dict]) -> None:
    """Fresh leakage-free split (used only when no compatible manifest exists).

    Picks VAL_SIZE + TEST_SIZE real OpenVLA rollouts as held-out seeds, stratified by rollout
    outcome; each seed's DROPO replays follow it (see `_split_by_family`). Held-out families are
    then grown toward HELDOUT_FRACTION by replaying the sealed seeds only.
    """
    if len(episodes) < TEST_SIZE + VAL_SIZE + 1:
        raise ValueError(f"Need > {TEST_SIZE + VAL_SIZE} cached episodes, found {len(episodes)}")

    heldout_pool = [e for e in episodes if e["data_source"] != "dropo_replay"]
    if len(heldout_pool) < TEST_SIZE + VAL_SIZE:
        raise ValueError(
            f"Only {len(heldout_pool)} real episodes; need {TEST_SIZE + VAL_SIZE} for val+test seeds."
        )

    rng = np.random.default_rng(SPLIT_SEED)
    by_outcome: dict[str, list[dict]] = {}
    for episode in heldout_pool:
        by_outcome.setdefault(episode["outcome"], []).append(episode)

    test: list[dict] = []
    val: list[dict] = []
    for members in by_outcome.values():
        members = list(members)
        rng.shuffle(members)
        fraction = len(members) / len(heldout_pool)
        n_test = round(TEST_SIZE * fraction)
        n_val = round(VAL_SIZE * fraction)
        test.extend(members[:n_test])
        val.extend(members[n_test : n_test + n_val])

    # Rounding drift: top up / trim from the remaining real pool only, so exactly
    # VAL_SIZE / TEST_SIZE seeds are sealed.
    chosen = {e["demo"] for e in test + val}
    spare = [e for e in heldout_pool if e["demo"] not in chosen]
    rng.shuffle(spare)
    for pool, target in ((test, TEST_SIZE), (val, VAL_SIZE)):
        while len(pool) < target:
            pool.append(spare.pop())
        while len(pool) > target:
            spare.append(pool.pop())

    _split_by_family(episodes, {e["demo"] for e in val}, {e["demo"] for e in test})


def sealed_seeds(manifest: dict) -> dict[str, set[str]]:
    """The real demos that seed each held-out split -- fixed once the first manifest exists.
    v3 stores them explicitly, so a seed can be sealed before its cache is built."""
    if "sealed_seeds" in manifest:
        return {split: set(manifest["sealed_seeds"][split]) for split in ("val", "test")}
    return {
        split: {
            episode["demo"]
            for episode in manifest["episodes"]
            if episode["split"] == split and episode["data_source"] != "dropo_replay"
        }
        for split in ("val", "test")
    }


def _check_new_heldout_seeds(
    dataset_dir: Path, existing: dict, seeds: dict[str, set[str]], extra: dict[str, list[str]]
) -> None:
    """A real demo may join the held-out seeds only if nothing has ever trained or been selected
    on it or on a replay of it: absent from every split of the existing manifest."""
    in_manifest = {episode["demo"] for episode in existing["episodes"]}
    replayed_in_manifest = {episode.get("dropo_seed_demo") for episode in existing["episodes"]}
    for split, names in extra.items():
        if split not in ("val", "test"):
            raise ValueError(f"extra_heldout_seeds split must be 'val' or 'test', got {split!r}")
        other = "test" if split == "val" else "val"
        for name in names:
            demo_dir = dataset_dir / name
            if not (name.startswith("demo_") and (demo_dir / "closed_loop_log.json").is_file()):
                raise ValueError(f"{name}: not a real demo_* episode under {dataset_dir}")
            if name in seeds[other]:
                raise ValueError(f"{name} is already a sealed {other} seed")
            if name in seeds[split]:
                continue  # idempotent re-run
            if name in in_manifest or name in replayed_in_manifest:
                raise ValueError(f"{name} (or a replay of it) is already in the manifest; cannot hold it out")


def _label_stats(dataset_dir: Path, episodes: list[dict]) -> dict:
    """Frame counts, class weights, and pose-position normalization -- labels only, no images."""
    label_keys = (
        "holding_phase",
        "slip_binary",
        "right_contact_state",
        "left_contact_state",
        "relative_pos_mm",
    )
    stats = {
        split: {
            "episodes": 0,
            "frames": 0,
            "slip_positive": 0,
            "slip_events": 0,
            "episodes_with_slip": 0,
            "object_lost_positive": 0,
            "onset_positive": 0,
            "pose_frames": 0,
            "no_slip_episodes": 0,
        }
        for split in ("train", "val", "test")
    }
    train_positions: list[np.ndarray] = []
    for episode in episodes:
        with np.load(dataset_dir / episode["demo"] / CACHE_FILENAME) as cache:
            data = {key: cache[key] for key in label_keys}
        targets = derive_targets(data)
        slip = targets["slip"]
        bucket = stats[episode["split"]]
        bucket["episodes"] += 1
        bucket["frames"] += int(len(slip))
        bucket["slip_positive"] += int(slip.sum())
        bucket["slip_events"] += int((slip & ~np.r_[False, slip[:-1]]).sum())
        bucket["episodes_with_slip"] += int(slip.any())
        bucket["no_slip_episodes"] += int(not slip.any())
        bucket["object_lost_positive"] += int(targets["object_lost"].sum())
        bucket["onset_positive"] += int(targets["onset"].sum())
        bucket["pose_frames"] += int(targets["pose_mask"].sum())
        if episode["split"] == "train":
            train_positions.append(np.asarray(data["relative_pos_mm"])[targets["pose_mask"]])

    train = stats["train"]
    frames = train["frames"]
    train["slip_pos_weight"] = (frames - train["slip_positive"]) / max(train["slip_positive"], 1)
    train["object_lost_pos_weight"] = (frames - train["object_lost_positive"]) / max(
        train["object_lost_positive"], 1
    )
    train["onset_pos_weight"] = (frames - train["onset_positive"]) / max(train["onset_positive"], 1)
    positions = np.concatenate(train_positions, axis=0)
    train["pose_position_mean_mm"] = positions.mean(axis=0).tolist()
    train["pose_position_std_mm"] = np.maximum(positions.std(axis=0), 1.0).tolist()
    return stats


def build_or_update_manifest(
    dataset_dir: Path,
    force_resplit: bool = False,
    extra_heldout_seeds: dict[str, list[str]] | None = None,
) -> dict:
    """Create or extend the leakage-free split and refresh its statistics.

    A manifest from a label-incompatible version (v1) is re-split: the v1 split let 21 of 50
    test episodes have their DROPO near-duplicate in train/val.

    Once a label-compatible manifest exists, its real validation/test seeds are sealed. Every
    episode follows its family (see `_split_by_family`): newly cached real episodes and replays
    of train demos enter train; replays of sealed seeds join that seed's held-out split. That
    lets augmentation grow validation/test without ever moving an episode out of train. A v2
    manifest (replays of sealed seeds quarantined) is carried forward to v3 the same way.

    `extra_heldout_seeds` ({"val": [...], "test": [...]}) seals further real demos as held-out
    seeds; each must be absent from the existing manifest (never trained or selected on). Seeds
    are stored explicitly, so they may be sealed before their caches exist.
    """
    dataset_dir = Path(dataset_dir)
    path = dataset_dir / MANIFEST_FILENAME
    existing = json.loads(path.read_text()) if path.is_file() else None
    episodes = discover_cached_episodes(dataset_dir)
    if (
        existing
        and not force_resplit
        and existing.get("manifest_version") in LABEL_COMPATIBLE_MANIFEST_VERSIONS
    ):
        seeds = sealed_seeds(existing)
        if len(seeds["val"]) < VAL_SIZE or len(seeds["test"]) < TEST_SIZE:
            raise ValueError(
                "Existing manifest does not contain the expected sealed real validation/test "
                f"seeds ({len(seeds['val'])}/{len(seeds['test'])}; expected >= {VAL_SIZE}/{TEST_SIZE})."
            )
        if extra_heldout_seeds:
            _check_new_heldout_seeds(dataset_dir, existing, seeds, extra_heldout_seeds)
            for split, names in extra_heldout_seeds.items():
                seeds[split] |= set(names)
        if existing["manifest_version"] != MANIFEST_VERSION:
            print(
                f"Manifest v{existing['manifest_version']} -> v{MANIFEST_VERSION}: same sealed seeds "
                "and labels; DROPO replays of held-out seeds now join their seed's split."
            )
        _split_by_family(episodes, seeds["val"], seeds["test"])
        split_seed = existing.get("split_seed", SPLIT_SEED)
    else:
        if existing:
            print(
                f"Manifest version {existing.get('manifest_version', 1)} -> {MANIFEST_VERSION}: "
                "re-splitting (DROPO replays kept with their seed demo)."
            )
        if extra_heldout_seeds:
            raise ValueError("extra_heldout_seeds needs an existing label-compatible manifest")
        _assign_splits(episodes)
        seeds = {
            split: {e["demo"] for e in episodes if e["split"] == split and e["data_source"] != "dropo_replay"}
            for split in ("val", "test")
        }
        split_seed = SPLIT_SEED

    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "episodes": episodes,
        "heldout_policy": (
            "sealed real OpenVLA rollouts (sealed_seeds) seed val/test; each seed's DROPO "
            "replays join its split; train demos and their replays stay in train"
        ),
        "heldout_fraction_target": HELDOUT_FRACTION,
        "sealed_seeds": {split: sorted(seeds[split]) for split in ("val", "test")},
        "window_len": WINDOW_LEN,
        "window_stride": WINDOW_STRIDE,
        "split_seed": split_seed,
        "train_size": sum(e["split"] == "train" for e in episodes),
        "val_size": sum(e["split"] == "val" for e in episodes),
        "test_size": sum(e["split"] == "test" for e in episodes),
    }
    manifest["stats"] = _label_stats(dataset_dir, episodes)
    path.write_text(json.dumps(manifest, indent=2))
    return manifest


def load_manifest(dataset_dir: Path) -> dict:
    return json.loads((Path(dataset_dir) / MANIFEST_FILENAME).read_text())


class _LRUEpisodeLoader:
    """Small per-worker decompressed cache; deliberately bounded to protect host RAM."""

    def __init__(self, dataset_dir: Path, maxsize: int = 2):
        self.dataset_dir = Path(dataset_dir)
        self.maxsize = maxsize
        self._cache: OrderedDict[str, dict[str, np.ndarray]] = OrderedDict()

    def get(self, demo_name: str) -> dict[str, np.ndarray]:
        if demo_name in self._cache:
            self._cache.move_to_end(demo_name)
            return self._cache[demo_name]
        with np.load(self.dataset_dir / demo_name / CACHE_FILENAME) as archive:
            data = {key: archive[key] for key in archive.files}
        data.update({f"target_{k}": v for k, v in derive_targets(data).items()})
        self._cache[demo_name] = data
        if len(self._cache) > self.maxsize:
            self._cache.popitem(last=False)
        return data


class WorldModelWindowDataset(Dataset):
    """Both fingers, robot gripper state, and aligned multi-task targets for one causal window."""

    def __init__(
        self,
        dataset_dir: Path,
        manifest: dict,
        split: str,
        window_len: int | None = None,
        stride: int | None = None,
        cache_size: int = 2,
    ):
        if manifest.get("manifest_version") != MANIFEST_VERSION:
            raise ValueError(
                "Manifest is from an older label/split version -- rebuild it with "
                "build_or_update_manifest(dataset_dir) first."
            )
        self.dataset_dir = Path(dataset_dir)
        self.window_len = int(window_len or manifest["window_len"])
        self.stride = int(stride or manifest["window_stride"])
        self.episodes = [episode for episode in manifest["episodes"] if episode["split"] == split]
        if not self.episodes:
            raise ValueError(f"No episodes assigned to split={split!r}")
        self.loader = _LRUEpisodeLoader(self.dataset_dir, maxsize=cache_size)
        self.index: list[tuple[str, int]] = []
        for episode in self.episodes:
            n = int(episode["n_frames_cached"])
            if n < self.window_len:
                continue
            starts = list(range(0, n - self.window_len + 1, self.stride))
            last_start = n - self.window_len
            if starts[-1] != last_start:
                starts.append(last_start)
            self.index.extend((episode["demo"], start) for start in starts)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, index: int) -> dict:
        demo_name, start = self.index[index]
        data = self.loader.get(demo_name)
        end = start + self.window_len

        def rgb_window(key: str) -> torch.Tensor:
            array = np.ascontiguousarray(data[key][start:end])
            # Keep image payload uint8 through multiprocessing/pinned-memory transfer (4x less
            # host traffic than float32); ContactWorldModel normalizes after device transfer.
            return torch.from_numpy(array).permute(0, 3, 1, 2)

        def background(key: str) -> torch.Tensor:
            # Cache starts about one second before first contact, making frame 0 the best saved
            # approximation to Sparsh's sensor-specific no-contact calibration image.
            array = np.ascontiguousarray(data[key][0])
            return torch.from_numpy(array).permute(2, 0, 1)

        def window(key: str, dtype) -> torch.Tensor:
            return torch.from_numpy(np.ascontiguousarray(data[key][start:end])).to(dtype)

        return {
            "demo": demo_name,
            "right_rgb": rgb_window("right_rgb"),
            "left_rgb": rgb_window("left_rgb"),
            "right_marker_flow": rgb_window("right_marker_flow"),
            "left_marker_flow": rgb_window("left_marker_flow"),
            "right_background_rgb": background("right_rgb"),
            "left_background_rgb": background("left_rgb"),
            "gripper_opening_m": window("gripper_opening_m", torch.float32),
            "holding_phase": window("holding_phase", torch.bool),
            "pose_mask": window("target_pose_mask", torch.bool),
            "slip_regression_mask": window("target_slip_regression_mask", torch.bool),
            "contact_onset": window("target_onset", torch.float32),
            "object_lost": window("target_object_lost", torch.float32),
            "slip_binary": window("target_slip", torch.float32),
            "relative_pos_mm": window("relative_pos_mm", torch.float32),
            "relative_quat_wxyz": window("relative_quat_wxyz", torch.float32),
            "translation_delta_mm": window("translation_delta_mm", torch.float32),
            "rotation_delta_deg": window("rotation_delta_deg", torch.float32),
            "right_normal_force_n": window("right_normal_force_n", torch.float32),
            "left_normal_force_n": window("left_normal_force_n", torch.float32),
            "right_contact_state": window("right_contact_state", torch.bool),
            "left_contact_state": window("left_contact_state", torch.bool),
        }
