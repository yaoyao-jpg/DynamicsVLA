from pathlib import Path
from typing import Dict
import logging

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig
import numpy as np

from nuplan.planning.script.builders.logging_builder import build_logger

from navsim.common.dataloader import SceneLoader
from navsim.common.dataclasses import SensorConfig, SceneFilter
from navsim.agents.transfuser.transfuser_config import TransfuserConfig
from navsim.agents.transfuser.transfuser_features import TransfuserTargetBuilder

logger = logging.getLogger(__name__)

CONFIG_PATH = "config/pdm_scoring"
CONFIG_NAME = "default_run_pdm_score"


def _get_bev_output_dir(cfg: DictConfig) -> Path:
    """
    Resolve directory used to store BEV semantic maps.
    Priority:
      1) cfg.bev_output_dir (if provided via Hydra override)
      2) <cfg.output_dir>/bev_semantic_maps
    """
    bev_output_dir_cfg = getattr(cfg, "bev_output_dir", None)
    if bev_output_dir_cfg is not None:
        bev_output_dir = Path(bev_output_dir_cfg)
    else:
        bev_output_dir = Path(cfg.output_dir) / "bev_semantic_maps"

    bev_output_dir.mkdir(parents=True, exist_ok=True)
    return bev_output_dir


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base=None)
def main(cfg: DictConfig) -> None:
    """
    遍历所有符合 scene_filter 的 token，
    使用 TransfuserTargetBuilder 的 compute_targets 计算 BEV 语义图，
    并将每个 token 对应的 BEV map 保存为单独的 .npy 文件。
    """
    build_logger(cfg)

    # 构建场景加载器，只需要注释和地图信息即可，不加载任何传感器
    scene_filter: SceneFilter = instantiate(cfg.train_test_split.scene_filter)
    scene_loader = SceneLoader(
        data_path=Path(cfg.navsim_log_path),
        sensor_blobs_path=Path(cfg.sensor_blobs_path),
        scene_filter=scene_filter,
        sensor_config=SensorConfig.build_no_sensors(),
    )

    tokens = scene_loader.tokens
    logger.info("Number of scenarios to process: %d", len(tokens))

    bev_output_dir = _get_bev_output_dir(cfg)
    logger.info("Saving BEV semantic maps to: %s", str(bev_output_dir))

    # 只用 BEV label，不需要 metric score，避免加载 metric_score_dict
    transfuser_config = TransfuserConfig(use_metric_score=False)
    # transfuser_config.bev_pixel_width = transfuser_config.lidar_resolution_width
    # transfuser_config.bev_pixel_height = transfuser_config.lidar_resolution_height
    target_builder = TransfuserTargetBuilder(config=transfuser_config)

    for idx, token in enumerate(tokens):
        logger.info("Processing scenario %d / %d: token=%s", idx + 1, len(tokens), token)

        scene = scene_loader.get_scene_from_token(token)
        targets: Dict[str, "np.ndarray"] = target_builder.compute_targets(scene)
        bev_semantic_map = targets["bev_semantic_map"]

        # 转为 numpy，并尽量保持整数标签
        if hasattr(bev_semantic_map, "detach"):
            bev_semantic_map = bev_semantic_map.detach()
        if hasattr(bev_semantic_map, "cpu"):
            bev_array = bev_semantic_map.cpu().numpy()
        else:
            bev_array = np.array(bev_semantic_map)

        # 保存为 {token}.npy
        output_path = bev_output_dir / f"{token}.npy"
        np.save(output_path, bev_array.astype(np.int64))

    logger.info("Finished saving BEV semantic maps for %d scenarios.", len(tokens))


if __name__ == "__main__":
    main()
