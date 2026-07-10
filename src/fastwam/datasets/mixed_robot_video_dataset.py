"""
Mixed-merge RobotVideoDataset that supports different camera key names across datasets.

Each sub-dataset group has its own camera key mapping, allowing LIBERO data
(keys: ``observation.images.image``, ``observation.images.wrist_image``) and custom
Franka data (keys: ``observation.images.side_1``, ``observation.images.wrist``) to
coexist in a single training set.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torchvision.transforms.functional as transforms_F
from hydra.utils import instantiate
from omegaconf import DictConfig, ListConfig, OmegaConf

from fastwam.datasets.lerobot.base_lerobot_dataset import BaseLerobotDataset
from fastwam.datasets.lerobot.processors.fastwam_processor import FastWAMProcessor
from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT, RobotVideoDataset
from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json, save_dataset_stats_to_json
from fastwam.datasets.dataset_utils import ResizeSmallestSideAspectPreserving, CenterCrop, Normalize
from fastwam.utils import misc, pytorch_utils
from fastwam.utils.logging_config import get_logger
from accelerate import PartialState

logger = get_logger(__name__)


class MixedRobotVideoDataset(torch.utils.data.Dataset):
    """A :class:`RobotVideoDataset`-compatible dataset that merges multiple data sources
    with *different* camera key names.

    Each entry in ``dataset_groups`` may specify an optional ``camera_mapping`` dict that
    translates the dataset's native camera LeRobot keys to the **canonical** image keys
    used in ``shape_meta``.  When ``camera_mapping`` is omitted the default LIBERO
    mapping (``image`` ↔ ``observation.images.image``, ``wrist_image`` ↔
    ``observation.images.wrist_image``) is used.

    Parameters
    ----------
    dataset_groups:
        A list of dicts.  Each dict contains:

        - ``dirs``: a list of LeRobot dataset root directories.
        - ``camera_mapping`` (optional): ``{canonical_key: lerobot_key}``.

    All other constructor arguments are forwarded identically to
    :class:`RobotVideoDataset`.
    """

    def __init__(
        self,
        dataset_groups: List[Dict],
        shape_meta,
        num_frames: int = 33,
        video_size: List[int] = [224, 448],
        camera_key=None,
        processor=None,
        text_embedding_cache_dir: Optional[str] = None,
        context_len: int = 128,
        pretrained_norm_stats=None,
        val_set_proportion: float = 0.05,
        is_training_set: bool = False,
        global_sample_stride: int = 1,
        action_video_freq_ratio: int = 1,
        skip_padding_as_possible: bool = False,
        max_padding_retry: int = 3,
        concat_multi_camera: str = "horizontal",
        override_instruction: Optional[str] = None,
    ):
        super().__init__()
        self.num_frames = num_frames
        self.action_video_freq_ratio = action_video_freq_ratio

        assert (num_frames - 1) % self.action_video_freq_ratio == 0
        assert ((num_frames - 1) // self.action_video_freq_ratio) % 4 == 0
        self.video_sample_indices = list(range(0, num_frames, self.action_video_freq_ratio))

        self.camera_key = camera_key
        self.video_size = video_size
        self.text_embedding_cache_dir = text_embedding_cache_dir
        self.context_len = context_len
        self.skip_padding_as_possible = skip_padding_as_possible
        self.max_padding_retry = max_padding_retry
        self.concat_multi_camera = concat_multi_camera
        self.override_instruction = override_instruction

        self.resize_transform = ResizeSmallestSideAspectPreserving(
            args={"img_w": self.video_size[1], "img_h": self.video_size[0]},
        )
        self.crop_transform = CenterCrop(
            args={"img_w": self.video_size[1], "img_h": self.video_size[0]},
        )
        self.normalize_transform = Normalize(args={"mean": 0.5, "std": 0.5})

        # --- build sub-datasets (one BaseLerobotDataset per group) ---
        resolved_shape_meta = OmegaConf.to_container(shape_meta, resolve=True)
        self.sub_datasets: List[BaseLerobotDataset] = []

        for group in dataset_groups:
            dirs = list(group.get("dirs", []))
            task_list_file = group.get("task_list_file", None)
            if task_list_file is not None:
                base_dir = group.get("base_dir", "")
                if isinstance(task_list_file, (list, ListConfig)):
                    for tlf in task_list_file:
                        dirs_from_txt = _resolve_dirs_from_txt(str(tlf), base_dir=str(base_dir))
                        dirs.extend(dirs_from_txt)
                else:
                    dirs_from_txt = _resolve_dirs_from_txt(str(task_list_file), base_dir=str(base_dir))
                    dirs.extend(dirs_from_txt)
            if not dirs:
                raise ValueError(
                    "Each dataset_group must contain at least one valid path. "
                    "Provide 'dirs' and/or 'task_list_file'."
                )
            cm = group.get("camera_mapping", None)
            if cm is None:
                # Default LIBERO mapping
                cm = {
                    "image": "observation.images.image",
                    "wrist_image": "observation.images.wrist_image",
                }

            dynamic_side_camera = group.get("dynamic_side_camera", False)
            if dynamic_side_camera:
                from collections import defaultdict
                cam_to_dirs = defaultdict(list)
                for d in dirs:
                    import os
                    info_path = os.path.join(d, "meta", "info.json")
                    if os.path.exists(info_path):
                        best_cam = _get_best_side_camera(info_path)
                    else:
                        best_cam = cm.get("image", "observation.images.side_1")
                    cam_to_dirs[best_cam].append(d)
                for cam_key, cam_dirs in cam_to_dirs.items():
                    cam_cm = dict(cm)
                    cam_cm["image"] = cam_key
                    ds = _create_base_lerobot_dataset(
                        dirs=cam_dirs,
                        resolved_shape_meta=resolved_shape_meta,
                        camera_mapping=cam_cm,
                        num_frames=num_frames,
                        val_set_proportion=val_set_proportion,
                        is_training_set=is_training_set,
                        global_sample_stride=global_sample_stride,
                    )
                    ds._set_return_images(True)
                    self.sub_datasets.append(ds)
            else:
                ds = _create_base_lerobot_dataset(
                    dirs=dirs,
                    resolved_shape_meta=resolved_shape_meta,
                    camera_mapping=cm,
                    num_frames=num_frames,
                    val_set_proportion=val_set_proportion,
                    is_training_set=is_training_set,
                    global_sample_stride=global_sample_stride,
                )
                ds._set_return_images(True)
                self.sub_datasets.append(ds)

        # --- processor & normalization ---
        self.concatenated = torch.utils.data.ConcatDataset(self.sub_datasets)
        # Expose lerobot_dataset for processor init / stats compatibility
        self.lerobot_dataset = self.sub_datasets[0]

        if processor is not None:
            if isinstance(processor, DictConfig):
                processor = instantiate(processor)
            if not pretrained_norm_stats:
                if not is_training_set:
                    raise ValueError(
                        "pretrained_norm_stats must be provided for validation/test sets."
                    )
                if PartialState().is_main_process:
                    logger.info("Calculating dataset stats for normalization...")
                    dataset_stats = _compute_concat_stats(self.sub_datasets, processor)
                    work_dir = misc.get_work_dir()
                    save_dataset_stats_to_json(dataset_stats, os.path.join(work_dir, "dataset_stats.json"))
                else:
                    dataset_stats = None
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    obj_list = [dataset_stats]
                    torch.distributed.broadcast_object_list(obj_list, src=0)
                    dataset_stats = obj_list[0]
            else:
                dataset_stats = load_dataset_stats_from_json(pretrained_norm_stats)
                logger.info(f"Using dataset stats: {pretrained_norm_stats}")
                if PartialState().is_main_process:
                    work_dir = misc.get_work_dir()
                    save_dataset_stats_to_json(dataset_stats, os.path.join(work_dir, "dataset_stats.json"))

            processor.set_normalizer_from_stats(dataset_stats)
            for ds in self.sub_datasets:
                ds.set_processor(processor)

    def __len__(self):
        return len(self.concatenated)

    def __getitem__(self, idx):
        # Delegate to the concatenated dataset but with video processing
        sample_idx = idx
        sample = None
        for attempt in range(self.max_padding_retry + 1):
            sample = self.concatenated[sample_idx]
            if not self.skip_padding_as_possible:
                break
            action_is_pad = sample["action_is_pad"]
            image_is_pad = sample["image_is_pad"]
            proprio_is_pad = sample["proprio_is_pad"]
            has_pad = False
            if bool(action_is_pad.any().item()):
                has_pad = True
            if bool(image_is_pad.any().item()):
                has_pad = True
            if bool(proprio_is_pad.any().item()):
                has_pad = True
            if not has_pad or attempt >= self.max_padding_retry:
                break
            sample_idx = np.random.randint(len(self.concatenated))

        return self._process_sample(sample)

    def _process_sample(self, sample):
        """Apply video post-processing identical to RobotVideoDataset._get()."""
        image_is_pad = sample["image_is_pad"]

        # Get images from raw sample (pre-processor format) or pixel_values (post-processor)
        if "pixel_values" in sample:
            video = sample["pixel_values"]  # [T, C, H, W] or [num_cameras, T, C, H, W]
        else:
            # Raw format: images dict with keys like "image", "wrist_image"
            images_dict = sample["images"]
            image_keys = sorted(images_dict.keys())
            video = torch.stack([images_dict[k] for k in image_keys], dim=0)  # [num_cam, T, C, H, W]
        num_cameras = 1
        if video.ndim == 5:
            video = video[:, self.video_sample_indices, :, :, :]
            num_cameras, T_video, C, H, W = video.shape
        else:
            assert video.ndim == 4
            video = video[self.video_sample_indices, :, :, :]
            T_video, C, H, W = video.shape
        image_is_pad = image_is_pad[self.video_sample_indices]

        video = video.view(num_cameras, T_video, C, H, W)
        if self.concat_multi_camera == "robotwin":
            if num_cameras != 3:
                raise ValueError(f"robotwin requires 3 cameras, got {num_cameras}")
            cam_top = transforms_F.resize(video[0], size=[256, 320], interpolation=transforms_F.InterpolationMode.BILINEAR, antialias=True)
            cam_left = transforms_F.resize(video[1], size=[128, 160], interpolation=transforms_F.InterpolationMode.BILINEAR, antialias=True)
            cam_right = transforms_F.resize(video[2], size=[128, 160], interpolation=transforms_F.InterpolationMode.BILINEAR, antialias=True)
            bottom = torch.cat([cam_left, cam_right], dim=-1)
            video = torch.cat([cam_top, bottom], dim=-2)
        elif num_cameras > 1:
            if self.concat_multi_camera == "horizontal":
                video = torch.cat([video[i] for i in range(num_cameras)], dim=-1)
            elif self.concat_multi_camera == "vertical":
                video = torch.cat([video[i] for i in range(num_cameras)], dim=-2)
            else:
                raise ValueError(f"Invalid concat_multi_camera: {self.concat_multi_camera}")
        else:
            video = video.squeeze(0)

        video = self.resize_transform(video)
        video = self.crop_transform(video)
        video = self.normalize_transform(video)
        video = video.permute(1, 0, 2, 3)  # [C, T_video, H, W]

        action = sample["action"]
        proprio = sample.get("proprio", sample.get("state", None))
        if proprio is None:
            raise KeyError("Sample must contain either 'proprio' or 'state' key")

        # Handle raw format where action/proprio are dicts
        if isinstance(action, dict):
            action = action[list(action.keys())[0]]
        if isinstance(proprio, dict):
            proprio = proprio[list(proprio.keys())[0]]
        proprio = proprio[:-1, :]  # align to action horizon (T-1)

        if video.shape[1] <= 1:
            raise ValueError("video must have at least 2 frames")
        if action.shape[0] % (video.shape[1] - 1) != 0:
            raise ValueError("action horizon must be divisible by video transitions")

        task = sample.get("instruction", sample.get("task", ""))
        if isinstance(task, (list, tuple)):
            task = str(task[0]) if len(task) > 0 else ""
        task = str(task)
        if self.override_instruction is not None:
            task = self.override_instruction
        instruction = DEFAULT_PROMPT.format(task=task)

        context, context_mask = self._get_cached_text_context(instruction)
        context[~context_mask] = 0.0
        context_mask = torch.ones_like(context_mask)

        return {
            "video": video,
            "action": action,
            "proprio": proprio,
            "prompt": instruction,
            "context": context,
            "context_mask": context_mask,
            "image_is_pad": image_is_pad,
            "action_is_pad": sample["action_is_pad"],
            "proprio_is_pad": sample.get("proprio_is_pad", sample.get("state_is_pad", sample["action_is_pad"])),
        }

    def _get_cached_text_context(self, prompt: str):
        if self.text_embedding_cache_dir is None:
            raise ValueError("text_embedding_cache_dir is not set.")
        import hashlib
        cache_dir = self.text_embedding_cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        cache_path = os.path.join(cache_dir, f"{hashed}.t5_len{self.context_len}.wan22ti2v5b.pt")
        if not os.path.exists(cache_path):
            raise FileNotFoundError(
                f"Missing text embedding cache: {cache_path}. "
                "Run scripts/precompute_text_embeds.py first."
            )
        payload = torch.load(cache_path, map_location="cpu")
        context = payload["context"]
        context_mask = payload["mask"].bool()
        return context, context_mask


def _get_best_side_camera(info_json_path):
    import json
    with open(info_json_path, "r") as f:
        info = json.load(f)
    ratios = {}
    for cam_num in [1, 2, 3]:
        key = f"side_cam_{cam_num}_occlusion_ratio"
        if key in info:
            ratios[cam_num] = info[key]
    if not ratios:
        return "observation.images.side_1"
    priority = {1: 0, 3: 1, 2: 2}
    best_cam = min(ratios.keys(), key=lambda c: (ratios[c], priority.get(c, 99)))
    return f"observation.images.side_{best_cam}"


def _resolve_dirs_from_txt(task_list_file: str, base_dir: str = "") -> List[str]:
    """Parse a task-list txt file and return valid LeRobot directory paths.

    Supports both tab-separated and pipe-separated formats.

    Tab-separated (header expected on first line):
        index\ttask\trobot_name\ttarget\tlerobot_path

    Pipe-separated:
        scene|variant|task|target|lerobot_path|episodes

    Only lines containing "/lerobot/" in a path-like field are parsed.
    The ``lerobot_path`` field may be absolute or relative to ``base_dir``
    (which defaults to the directory containing ``task_list_file``).

    Returns only paths whose ``meta/info.json`` actually exists.
    """
    task_list_path = Path(task_list_file).expanduser()
    if not task_list_path.exists():
        raise FileNotFoundError(f"Task list file not found: {task_list_path}")

    resolved_base = Path(base_dir).expanduser() if base_dir else task_list_path.parent
    valid_paths: List[str] = []
    seen: set[str] = set()

    def _fix_path(p: str) -> str:
        p = p.replace("/personal/danjiao/", "/mnt/auwomo-data/danjiao/")
        p = p.replace("_new_output/", "_output/")
        return p

    # Detect space-delimited summary_table format (no tabs/pipes, has "lerobot_path" header)
    with task_list_path.open("r", encoding="utf-8") as _f:
        _head = _f.read(2048)
    if "lerobot_path" in _head and "\t" not in _head and "|" not in _head:
        for line in _head.splitlines() + _f.read().splitlines() if False else []:
            pass  # read all
        # Re-read to process all lines
        with task_list_path.open("r", encoding="utf-8") as _f:
            _all = _f.read()
        for line in _all.splitlines():
            s = line.strip()
            if not s or s.startswith("=") or s.startswith("-") or "TOTAL" in s:
                continue
            if "lerobot_path" in s.lower() and not s.startswith("/"):
                continue
            parts = s.split()
            if not parts:
                continue
            cand = parts[-1]
            if not cand.startswith("/"):
                continue
            rel_path = _fix_path(cand)
            full = Path(rel_path).resolve()
            info_file = full / "meta" / "info.json"
            if not info_file.exists():
                logger.warning(f"Skipping non-existent lerobot path: {full}")
                continue
            # Check for missing video files
            video_missing = False
            try:
                import json
                with open(info_file, "r") as inf:
                    info = json.load(inf)
                video_keys = [k for k in info.get("features", {}) if k.startswith("observation.images")]
                total_eps = info.get("total_episodes", 0)
                chunks_size = info.get("chunks_size", 1000)
                for vid_key in video_keys:
                    for ep_idx in range(total_eps):
                        chunk = ep_idx // chunks_size
                        video_path = full / "videos" / f"chunk-{chunk:03d}" / vid_key / f"episode_{ep_idx:06d}.mp4"
                        if not video_path.exists():
                            logger.warning(f"Skipping dataset with missing video: {video_path}")
                            video_missing = True
                            break
                    if video_missing:
                        break
            except Exception:
                pass
            if video_missing:
                continue
            path_str = str(full)
            if path_str not in seen:
                seen.add(path_str)
                valid_paths.append(path_str)
        if not valid_paths:
            raise RuntimeError(f"No valid LeRobot directories found in {task_list_path}")
        logger.info("Resolved %d unique valid LeRobot paths from %s", len(valid_paths), task_list_path)
        return valid_paths

    # Auto-detect delimiter from first data line
    delimiter = None
    with task_list_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # Skip header line
            low = line.lower()
            if low.startswith("index") or low.startswith("scene"):
                if "\t" in line:
                    delimiter = "\t"
                elif "|" in line:
                    delimiter = "|"
                continue
            if delimiter is None:
                if "|" in line:
                    delimiter = "|"
                elif "\t" in line:
                    delimiter = "\t"
                else:
                    continue
            break

    if delimiter is None:
        delimiter = "\t"

    with task_list_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            low = line.lower()
            if low.startswith("index") or low.startswith("scene"):
                continue

            parts = line.split(delimiter)
            if len(parts) < 2:
                continue

            # Find the column containing /lerobot/
            rel_path = None
            for part in parts:
                part = part.strip()
                if "lerobot" in part.lower() and "/" in part:
                    rel_path = part
                    break

            if rel_path is None:
                continue

            # Apply path fixup
            rel_path = _fix_path(rel_path)
            # Handle both absolute and relative paths
            full = Path(rel_path)
            if not full.is_absolute():
                full = (resolved_base / rel_path).resolve()
            else:
                full = full.resolve()

            info_file = full / "meta" / "info.json"
            if not info_file.exists():
                logger.warning(f"Skipping non-existent lerobot path: {full}")
                continue
            
            # Check if video files actually exist (skip datasets with empty video dirs)
            video_missing = False
            try:
                import json
                with open(info_file, 'r') as inf:
                    info = json.load(inf)
                video_keys = [k for k in info.get("features", {}) if k.startswith("observation.images")]
                total_eps = info.get("total_episodes", 0)
                chunks_size = info.get("chunks_size", 1000)
                for vid_key in video_keys:
                    for ep_idx in range(total_eps):
                        chunk = ep_idx // chunks_size
                        video_path = full / "videos" / f"chunk-{chunk:03d}" / vid_key / f"episode_{ep_idx:06d}.mp4"
                        if not video_path.exists():
                            logger.warning(f"Skipping dataset with missing video: {video_path}")
                            video_missing = True
                            break
                    if video_missing:
                        break
            except Exception:
                pass  # If we can't check, include the dataset
            
            if video_missing:
                continue
            
            path_str = str(full)
            if path_str not in seen:
                seen.add(path_str)
                valid_paths.append(path_str)

    if not valid_paths:
        raise RuntimeError(f"No valid LeRobot directories found in {task_list_path}")
    logger.info(
        "Resolved %d unique valid LeRobot paths from %s", len(valid_paths), task_list_path
    )
    return valid_paths

def _create_base_lerobot_dataset(
    dirs: List[str],
    resolved_shape_meta: dict,
    camera_mapping: dict,
    num_frames: int,
    val_set_proportion: float,
    is_training_set: bool,
    global_sample_stride: int,
) -> BaseLerobotDataset:
    """Create a BaseLerobotDataset with camera-key remapping.

    Strategy:
    1. Temporarily rename canonical image keys in shape_meta to the actual
       LeRobot camera keys so that MultiLeRobotDataset can query the parquet/files.
    2. Create the dataset.
    3. Restore canonical keys in image_meta so the processor sees the expected names.
    """
    import copy

    # Build a shape_meta with actual camera keys for MultiLeRobotDataset
    actual_sm = copy.deepcopy(resolved_shape_meta)
    canonical_to_actual = {}
    for img in actual_sm["images"]:
        canonical = img["key"]
        actual_key = camera_mapping.get(canonical)
        if actual_key is not None:
            # Extract the short key after "observation.images."
            short_key = actual_key.split("observation.images.")[-1] if "observation.images." in actual_key else actual_key
            img["key"] = short_key
            canonical_to_actual[canonical] = actual_key

    ds = BaseLerobotDataset(
        dataset_dirs=dirs,
        shape_meta=actual_sm,
        obs_size=num_frames,
        action_size=num_frames - 1,
        val_set_proportion=val_set_proportion,
        is_training_set=is_training_set,
        global_sample_stride=global_sample_stride,
    )

    # Restore canonical keys in image_meta for downstream processor compatibility
    for img_meta in ds.image_meta:
        current_key = img_meta["key"]
        # Find which canonical this maps to
        for canonical, actual in canonical_to_actual.items():
            short_actual = actual.split("observation.images.")[-1] if "observation.images." in actual else actual
            if current_key == short_actual:
                img_meta["key"] = canonical
                # lerobot_key should stay as the actual key for getitem lookups
                break

    return ds


def _compute_concat_stats(sub_datasets: List[BaseLerobotDataset], processor) -> dict:
    """Compute dataset statistics across all sub-datasets."""
    from collections import defaultdict
    from tqdm import tqdm
    from concurrent.futures import ThreadPoolExecutor, as_completed

    state_min = defaultdict(list)
    state_max = defaultdict(list)
    state_mean = defaultdict(list)
    state_var = defaultdict(list)
    state_q01 = defaultdict(list)
    state_q99 = defaultdict(list)
    action_min = defaultdict(list)
    action_max = defaultdict(list)
    action_mean = defaultdict(list)
    action_var = defaultdict(list)
    action_q01 = defaultdict(list)
    action_q99 = defaultdict(list)

    total_episodes = 0
    total_transition = 0

    for ds in sub_datasets:
        episodes_num = ds.multi_dataset.num_episodes
        total_episodes += episodes_num
        total_transition += ds.multi_dataset.num_frames

        def process_episode(ep_idx):
            return ds._get_episode_data(ep_idx)

        with ThreadPoolExecutor() as executor:
            futures = [executor.submit(process_episode, n) for n in range(episodes_num)]
            for future in tqdm(as_completed(futures), total=episodes_num, desc="Computing stats"):
                batch = future.result()
                batch = processor.action_state_transform(batch)
                for meta in ds.state_meta:
                    key = meta["key"]
                    cur = batch["state"][key]
                    state_min[key].append(cur.amin(0))
                    state_max[key].append(cur.amax(0))
                    state_mean[key].append(cur.mean(0))
                    state_var[key].append(cur.var(0))
                    state_q01[key].append(torch.quantile(cur, 0.01, dim=0))
                    state_q99[key].append(torch.quantile(cur, 0.99, dim=0))
                for meta in ds.action_meta:
                    key = meta["key"]
                    cur = batch["action"][key]
                    action_min[key].append(cur.amin(0))
                    action_max[key].append(cur.amax(0))
                    action_mean[key].append(cur.mean(0))
                    action_var[key].append(cur.var(0))
                    action_q01[key].append(torch.quantile(cur, 0.01, dim=0))
                    action_q99[key].append(torch.quantile(cur, 0.99, dim=0))

    def _agg(means, vars_):
        means = torch.stack(means)
        vars_ = torch.stack(vars_)
        stepwise_mean = means.mean(0)
        stepwise_std = (vars_ + (means - stepwise_mean) ** 2).mean(0).sqrt()
        global_mean = means.mean((0, 1))
        global_std = (vars_ + (means - global_mean) ** 2).mean((0, 1)).sqrt()
        return stepwise_mean, stepwise_std, global_mean, global_std

    stats = {
        "state": defaultdict(dict),
        "action": defaultdict(dict),
        "num_episodes": total_episodes,
        "num_transition": total_transition,
    }

    for meta in sub_datasets[0].state_meta:
        key = meta["key"]
        stats["state"][key]["stepwise_min"] = torch.stack(state_min[key]).amin(0)
        stats["state"][key]["stepwise_max"] = torch.stack(state_max[key]).amax(0)
        stats["state"][key]["global_min"] = stats["state"][key]["stepwise_min"].amin(0)
        stats["state"][key]["global_max"] = stats["state"][key]["stepwise_max"].amax(0)
        stats["state"][key]["stepwise_q01"] = torch.stack(state_q01[key]).amin(0)
        stats["state"][key]["stepwise_q99"] = torch.stack(state_q99[key]).amax(0)
        stats["state"][key]["global_q01"] = stats["state"][key]["stepwise_q01"].amin(0)
        stats["state"][key]["global_q99"] = stats["state"][key]["stepwise_q99"].amax(0)
        sm, ss, gm, gs = _agg(state_mean[key], state_var[key])
        stats["state"][key]["stepwise_mean"] = sm
        stats["state"][key]["stepwise_std"] = ss
        stats["state"][key]["global_mean"] = gm
        stats["state"][key]["global_std"] = gs

    for meta in sub_datasets[0].action_meta:
        key = meta["key"]
        stats["action"][key]["stepwise_min"] = torch.stack(action_min[key]).amin(0)
        stats["action"][key]["stepwise_max"] = torch.stack(action_max[key]).amax(0)
        stats["action"][key]["global_min"] = stats["action"][key]["stepwise_min"].amin(0)
        stats["action"][key]["global_max"] = stats["action"][key]["stepwise_max"].amax(0)
        stats["action"][key]["stepwise_q01"] = torch.stack(action_q01[key]).amin(0)
        stats["action"][key]["stepwise_q99"] = torch.stack(action_q99[key]).amax(0)
        stats["action"][key]["global_q01"] = stats["action"][key]["stepwise_q01"].amin(0)
        stats["action"][key]["global_q99"] = stats["action"][key]["stepwise_q99"].amax(0)
        sm, ss, gm, gs = _agg(action_mean[key], action_var[key])
        stats["action"][key]["stepwise_mean"] = sm
        stats["action"][key]["stepwise_std"] = ss
        stats["action"][key]["global_mean"] = gm
        stats["action"][key]["global_std"] = gs

    return stats
