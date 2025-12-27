import io
import os
import time
from typing import Any, List, Dict, Optional, Union, Tuple

import imageio
import matplotlib.pyplot as plt
import numpy as np
import pytorch_lightning as pl
import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from PIL import Image
from omegaconf import DictConfig, OmegaConf, open_dict
import math
from torch.optim.lr_scheduler import _LRScheduler
import torch.optim as optim

from navsim.agents.abstract_agent import AbstractAgent
from navsim.agents.transfuser.transfuser_callback import TransfuserCallback
from navsim.agents.transfuser.policy_transfuser_config import PolicyTransfuserConfig
from navsim.agents.transfuser.transfuser_features import TransfuserFeatureBuilder, TransfuserTargetBuilder
from navsim.agents.transfuser.transfuser_loss import transfuser_loss
from navsim.agents.transfuser.transfuser_model import TransfuserModel
from navsim.agents.transfuser.policy_transfuser_model import PolicyTransfuserModel
from navsim.common.dataclasses import AgentInput, Scene, SensorConfig, Trajectory, PDMResults
from navsim.planning.script.utils import save_runner_reports
from navsim.planning.training.abstract_feature_target_builder import AbstractFeatureBuilder, AbstractTargetBuilder
from navsim.planning.utils.Pose_convert import transform_rel_StateSE2_to_abs_StateSE2, se2_to_se3
from navsim.planning.utils.socket_send_recv import send_array, recv_array
from navsim.visualization.bev import add_configured_bev_on_ax, add_trajectory_to_bev_ax
from navsim.visualization.config import BEV_PLOT_CONFIG, TRAJECTORY_CONFIG
from navsim.visualization.plots import configure_ax, configure_bev_ax


def build_from_configs(obj, cfg: DictConfig, **kwargs):
    if cfg is None:
        return None
    cfg = cfg.copy()
    if isinstance(cfg, DictConfig):
        OmegaConf.set_struct(cfg, False)
    type = cfg.pop('type')
    return getattr(obj, type)(**cfg, **kwargs)

class TransfuserAgent(AbstractAgent):
    """Agent interface for TransFuser baseline."""

    def __init__(
            self,
            config: PolicyTransfuserConfig,
            lr: float,
            checkpoint_path: Optional[str] = None,
    ):
        """
        Initializes TransFuser agent.
        :param config: global config of TransFuser agent
        :param lr: learning rate during training
        :param checkpoint_path: optional path string to checkpoint, defaults to None
        """
        super().__init__()

        self._config = config
        self._lr = lr
        self.max_epochs = config.max_epochs if hasattr(config, 'max_epochs') else 100
        self.min_lr = config.min_lr if hasattr(config, 'min_lr') else 5e-5

        self._checkpoint_path = checkpoint_path
        self._transfuser_model = PolicyTransfuserModel(config)

        self.requires_scene = True

        self._output_dir = None

    @property
    def output_dir(self, ):
        return self._output_dir

    @output_dir.setter
    def output_dir(self, output_dir):
        self._output_dir = output_dir

    def name(self) -> str:
        """Inherited, see superclass."""
        return self.__class__.__name__

    def initialize(self) -> None:
        """Inherited, see superclass."""
        if torch.cuda.is_available():
            state_dict: Dict[str, Any] = torch.load(self._checkpoint_path)["state_dict"]
        else:
            state_dict: Dict[str, Any] = torch.load(self._checkpoint_path, map_location=torch.device("cpu"))[
                "state_dict"
            ]
        self.load_state_dict({k.replace("agent.", ""): v for k, v in state_dict.items()})

    def get_sensor_config(self) -> SensorConfig:
        """Inherited, see superclass."""
        return SensorConfig.build_all_sensors(include=[3])

    def get_target_builders(self) -> List[AbstractTargetBuilder]:
        """Inherited, see superclass."""
        return [TransfuserTargetBuilder(config=self._config)]

    def get_feature_builders(self) -> List[AbstractFeatureBuilder]:
        """Inherited, see superclass."""
        return [TransfuserFeatureBuilder(config=self._config)]

    def forward(self, features: Dict[str, torch.Tensor], targets=None) -> Dict[str, torch.Tensor]:
        """Inherited, see superclass."""
        return self._transfuser_model(features, targets)

    def compute_loss(
            self,
            features: Dict[str, torch.Tensor],
            targets: Dict[str, torch.Tensor],
            predictions: Dict[str, torch.Tensor],
            epoch: int = None,
    ) -> torch.Tensor:
        """Inherited, see superclass."""
        return transfuser_loss(targets, predictions, self._config, epoch = epoch)

    def compute_trajectory(self, agent_input: AgentInput, scene: Scene = None, sock=None) -> Trajectory:

        self.eval()
        features: Dict[str, torch.Tensor] = {}
        # build features
        for builder in self.get_feature_builders():
            features.update(builder.compute_features(agent_input))

        # add batch dimension
        features = {k: v.unsqueeze(0) if v is not None else torch.empty(0) for k, v in features.items()}

        if scene is None:
            predictions = self.forward(features, targets = None)
            cluster_centers = predictions["cluster_centers"]  # [num_trajs, 8, 3]
            policy_output = predictions["policy_output"]  # [batch_size, num_trajs]
            policy_output = torch.softmax(policy_output, dim=-1)  # [batch_size, num_trajs]

            best_trajectory_idx = torch.argmax(policy_output[0]).item()
            poses = cluster_centers[best_trajectory_idx]  # 直接获取最佳轨迹

            poses = poses.numpy()  # 直接使用，无需reshape
            assert poses.shape == (8, 3), f"poses.shape should be (8, 3), but got {poses.shape}"
            agent_trajectory = Trajectory(poses)
            return agent_trajectory

        human_trajectory = scene.get_future_trajectory(self._config.trajectory_sampling.num_poses)

        targets = {"trajectory": torch.from_numpy(human_trajectory.poses).unsqueeze(0)}

        res_info = {}

        # forward pass
        with torch.no_grad():
            test_best_im: bool = False
            test_best_pdms: bool = False
            test_best_hybrid: bool = False
            test_human_disturb: bool = False
            test_rule_disturb: bool = False
            test_hybird_disturb: bool = False

            if test_best_im:
                # 当test_best_im为True时，选择最接近人类轨迹的anchor轨迹
                cluster_centers = torch.tensor(np.load("/mnt/vdb1/shuyao.shang/data/navsim_workspace/dataset/cluster_centers_8192.npy")) # [num_trajs, 8, 3]
                
                # 获取人类轨迹和cluster_centers
                human_traj = targets["trajectory"].reshape(1, -1).float()  # [batch_size, 8*3]
                num_trajs = cluster_centers.shape[0]
                cluster_centers_reshaped = cluster_centers.reshape(num_trajs, -1).float()  # [num_trajs, 8*3]
                
                # 计算每个anchor轨迹与人类轨迹之间的L2距离
                l2_distances = torch.cdist(cluster_centers_reshaped.unsqueeze(0), human_traj, p=2)  # [1, num_trajs, 1]
                l2_distances = l2_distances.squeeze()  # [num_trajs]
                
                # 选择距离最小的轨迹索引
                best_trajectory_idx = torch.argmin(l2_distances).item()
                
                # 获取对应的轨迹
                poses = cluster_centers[best_trajectory_idx]  # 直接获取最佳轨迹
                poses = poses.numpy()
                assert poses.shape == (8, 3), f"poses.shape should be (8, 3), but got {poses.shape}"
            elif test_best_pdms:
                # 当test_best_im为True时，选择最接近人类轨迹的anchor轨迹
                cluster_centers = torch.tensor(np.load("/mnt/vdb1/shuyao.shang/data/navsim_workspace/dataset/cluster_centers_8192.npy"))  # [num_trajs, 8, 3]
                best_pdms_dict = np.load("/mnt/vdb1/shuyao.shang/data/navsim_workspace/dataset/best_pdms_token_dict.npy", allow_pickle=True).item()
                # 选择距离最小的轨迹索引
                best_trajectory_idx = best_pdms_dict[scene.scene_metadata.initial_token].item()
                # 获取对应的轨迹
                poses = cluster_centers[best_trajectory_idx]  # 直接获取最佳轨迹
                poses = poses.numpy()
                assert poses.shape == (8, 3), f"poses.shape should be (8, 3), but got {poses.shape}"
            elif test_human_disturb:
                add_gaussian_noise = False
                if add_gaussian_noise:
                    # 找到离人类轨迹最近的那条轨迹
                    cluster_centers = torch.tensor(np.load("/mnt/vdb1/shuyao.shang/data/navsim_workspace/dataset/cluster_centers_8192.npy"))  # [num_trajs, 8, 3]
                    
                    # 获取人类轨迹和cluster_centers
                    human_traj = targets["trajectory"].reshape(1, -1).float()  # [batch_size, 8*3]
                    num_trajs = cluster_centers.shape[0]
                    cluster_centers_reshaped = cluster_centers.reshape(num_trajs, -1).float()  # [num_trajs, 8*3]
                    
                    # 计算每个anchor轨迹与人类轨迹之间的L2距离
                    l2_distances = torch.cdist(cluster_centers_reshaped.unsqueeze(0), human_traj, p=2)  # [1, num_trajs, 1]
                    l2_distances = l2_distances.squeeze()  # [num_trajs]
                    
                    # 选择距离最小的轨迹索引
                    best_trajectory_idx = torch.argmin(l2_distances).item()
                    
                    # 获取最佳轨迹作为基础轨迹
                    best_trajectory = cluster_centers[best_trajectory_idx].numpy()  # [8, 3]
                    
                    # 创建10条带高斯噪声的轨迹变种
                    gaussian_trajectories = []
                    for i in range(10):
                        # 对每个维度添加高斯噪声：均值为0，标准差为0.1
                        noise = np.random.normal(0, 0.1, size=best_trajectory.shape)
                        noisy_trajectory = best_trajectory + noise
                        gaussian_trajectories.append(Trajectory(noisy_trajectory))
                    
                    # 返回10条带噪声的轨迹
                    return gaussian_trajectories
                else:
                    # 当test_human_disturb为True时，选择离人类轨迹最近的Top 10个轨迹，但不包括最近的轨迹本身
                    cluster_centers = torch.tensor(np.load("/mnt/vdb1/shuyao.shang/data/navsim_workspace/dataset/cluster_centers_8192.npy"))  # [num_trajs, 8, 3]
                    
                    # 获取人类轨迹和cluster_centers
                    human_traj = targets["trajectory"].reshape(1, -1).float()  # [batch_size, 8*3]
                    num_trajs = cluster_centers.shape[0]
                    cluster_centers_reshaped = cluster_centers.reshape(num_trajs, -1).float()  # [num_trajs, 8*3]
                    
                    # 计算每个anchor轨迹与人类轨迹之间的L2距离
                    l2_distances = torch.cdist(cluster_centers_reshaped.unsqueeze(0), human_traj, p=2)  # [1, num_trajs, 1]
                    l2_distances = l2_distances.squeeze()  # [num_trajs]
                    
                    # 找到最近的轨迹，将其距离设为无穷大，以排除它
                    best_trajectory_idx = torch.argmin(l2_distances).item()
                    l2_distances[best_trajectory_idx] = float('inf')
                    
                    # 选择剩余轨迹中距离最小的10个
                    top10_indices = torch.topk(l2_distances, k=10, largest=False).indices
                    
                    # 获取对应的轨迹
                    top10_trajectories = []
                    for idx in top10_indices:
                        trajectory = cluster_centers[idx].numpy()
                        top10_trajectories.append(Trajectory(trajectory))
                    
                    # 直接返回轨迹列表
                    return top10_trajectories
            elif test_rule_disturb:
                add_gaussian_noise = False
                if add_gaussian_noise:
                    # 获取先前计算的最佳轨迹作为基础轨迹
                    cluster_centers = torch.tensor(np.load("/mnt/vdb1/shuyao.shang/data/navsim_workspace/dataset/cluster_centers_8192.npy"))  # [num_trajs, 8, 3]
                    
                    # 加载预先计算的top 10 索引字典，取第一个作为最佳轨迹
                    best_pdms_top10_idx_dict = np.load("/mnt/vdb1/shuyao.shang/data/navsim_workspace/dataset/best_pdms_top10_idx_dict.npy", allow_pickle=True).item()
                    
                    # 获取当前场景token对应的top索引中的第一个
                    scene_token = scene.scene_metadata.initial_token
                    if scene_token in best_pdms_top10_idx_dict:
                        best_trajectory_idx = best_pdms_top10_idx_dict[scene_token][0]  # 取第一个作为最佳轨迹
                    else:
                        # 如果找不到该token的记录，选择距离人类轨迹最近的作为最佳轨迹
                        print(f"Warning: Token {scene_token} not found in best_pdms_top10_idx_dict. Using closest to human trajectory.")
                        human_traj = targets["trajectory"].reshape(1, -1).float()
                        num_trajs = cluster_centers.shape[0]
                        cluster_centers_reshaped = cluster_centers.reshape(num_trajs, -1).float()
                        l2_distances = torch.cdist(cluster_centers_reshaped.unsqueeze(0), human_traj, p=2).squeeze()
                        best_trajectory_idx = torch.argmin(l2_distances).item()
                    
                    # 获取最佳轨迹
                    best_trajectory = cluster_centers[best_trajectory_idx].numpy()  # [8, 3]
                    
                    # 创建10条带高斯噪声的轨迹变种
                    gaussian_trajectories = []
                    for i in range(10):
                        # 对每个维度添加高斯噪声：均值为0，标准差为0.1
                        noise = np.random.normal(0, 0.1, size=best_trajectory.shape)
                        noisy_trajectory = best_trajectory + noise
                        gaussian_trajectories.append(Trajectory(noisy_trajectory))
                    
                    # 返回10条带噪声的轨迹
                    return gaussian_trajectories
                else:
                    # 使用预先计算好的top 10 idx列表，选择最好的idx，然后找离它最近的10个轨迹，不包括自身
                    cluster_centers = torch.tensor(np.load("/mnt/vdb1/shuyao.shang/data/navsim_workspace/dataset/cluster_centers_8192.npy"))  # [num_trajs, 8, 3]
                    
                    # 加载预先计算的top 10 索引字典
                    best_pdms_top10_idx_dict = np.load("/mnt/vdb1/shuyao.shang/data/navsim_workspace/dataset/best_pdms_top10_idx_dict.npy", allow_pickle=True).item()
                    
                    # 获取当前场景token对应的top索引中的第一个（最佳索引）
                    scene_token = scene.scene_metadata.initial_token
                    if scene_token in best_pdms_top10_idx_dict:
                        best_idx = best_pdms_top10_idx_dict[scene_token][0]  # 取第一个作为最佳轨迹
                    else:
                        # 如果找不到该token的记录，选择距离人类轨迹最近的作为最佳轨迹
                        print(f"Warning: Token {scene_token} not found in best_pdms_top10_idx_dict. Using closest to human trajectory.")
                        human_traj = targets["trajectory"].reshape(1, -1).float()
                        num_trajs = cluster_centers.shape[0]
                        cluster_centers_reshaped = cluster_centers.reshape(num_trajs, -1).float()
                        l2_distances = torch.cdist(cluster_centers_reshaped.unsqueeze(0), human_traj, p=2).squeeze()
                        best_idx = torch.argmin(l2_distances).item()
                    
                    # 获取最佳轨迹
                    best_trajectory = cluster_centers[best_idx]  # [8, 3]
                    
                    # 计算所有轨迹与最佳轨迹之间的距离
                    num_trajs = cluster_centers.shape[0]
                    best_traj_reshaped = best_trajectory.reshape(1, -1)  # [1, 8*3]
                    all_trajs_reshaped = cluster_centers.reshape(num_trajs, -1)  # [num_trajs, 8*3]
                    
                    # 计算L2距离
                    distances = torch.cdist(all_trajs_reshaped, best_traj_reshaped, p=2).squeeze()  # [num_trajs]
                    
                    # 将最佳轨迹自身的距离设为无穷大，确保它不会被选中
                    distances[best_idx] = float('inf')
                    
                    # 获取距离最佳轨迹最近的10个轨迹的索引（不包括最佳轨迹自身）
                    closest_10_indices = torch.topk(distances, k=10, largest=False).indices
                    
                    # 获取对应的轨迹
                    top10_trajectories = []
                    for idx in closest_10_indices:
                        trajectory = cluster_centers[idx].numpy()
                        top10_trajectories.append(Trajectory(trajectory))
                    
                    # 直接返回轨迹列表
                    return top10_trajectories
            elif test_best_hybrid:
                # 混合使用基于距离计算的im_scores和预先计算的metric scores
                # 加载cluster centers
                cluster_centers = torch.tensor(np.load("/mnt/vdb1/shuyao.shang/data/navsim_workspace/dataset/cluster_centers_8192.npy"))  # [num_trajs, 8, 3]
                
                # 获取人类轨迹
                human_traj = targets["trajectory"].reshape(1, -1).float()  # [batch_size, 8*3]
                num_trajs = cluster_centers.shape[0]
                cluster_centers_reshaped = cluster_centers.reshape(num_trajs, -1).float()  # [num_trajs, 8*3]
                
                # 计算每个anchor轨迹与人类轨迹之间的L2距离
                l2_distances = torch.cdist(cluster_centers_reshaped.unsqueeze(0), human_traj, p=2)  # [1, num_trajs, 1]
                l2_distances = l2_distances.squeeze()  # [num_trajs]
                
                # 将距离转换为im_scores：使用softmax，距离越小分数越高
                im_scores = torch.softmax(-l2_distances, dim=-1).unsqueeze(0)  # [1, num_trajs]
                
                # 获取当前场景的token
                scene_token = scene.scene_metadata.initial_token
                
                # 加载预先计算的metric scores
                pdm_data = np.load("/mnt/vdb1/shuyao.shang/data/navsim_workspace/dataset/formatted_pdm_score_8192_test.npy", allow_pickle=True).item()
                
                # 使用assert检查token是否存在于pdm_data
                assert scene_token in pdm_data, f"Token {scene_token} not found in pdm_data."
                
                # 获取当前场景的metric scores
                trajectory_scores = pdm_data[scene_token]['trajectory_scores'][0]
                
                # 获取5个指标
                S_NC = torch.tensor(trajectory_scores['no_at_fault_collisions'], dtype=torch.float32)
                S_DAC = torch.tensor(trajectory_scores['drivable_area_compliance'], dtype=torch.float32)
                S_EP = torch.tensor(trajectory_scores['ego_progress'], dtype=torch.float32)
                S_TTC = torch.tensor(trajectory_scores['time_to_collision_within_bound'], dtype=torch.float32)
                S_COMFORT = torch.tensor(trajectory_scores['comfort'], dtype=torch.float32)
                
                # 确保没有零值（避免log计算出现-inf）
                epsilon = 1e-6
                S_NC = torch.clamp(S_NC, min=epsilon)
                S_DAC = torch.clamp(S_DAC, min=epsilon)
                S_EP = torch.clamp(S_EP, min=epsilon)
                S_TTC = torch.clamp(S_TTC, min=epsilon)
                S_COMFORT = torch.clamp(S_COMFORT, min=epsilon)
                
                # 使用assert检查维度匹配
                assert im_scores.size(1) == S_NC.size(0), f"im_scores size ({im_scores.size(1)}) doesn't match metric scores size ({S_NC.size(0)})"
                
                # 计算混合分数
                w = self._config.reward_weight  # 使用配置中的权重
                final_scores = (
                    w[0] * torch.log(im_scores[0]) +  # im_scores是[batch_size, num_trajs]
                    w[1] * torch.log(S_NC) +
                    w[2] * torch.log(S_DAC) +
                    w[3] * torch.log(5 * S_TTC + 2 * S_COMFORT + 5 * S_EP)
                )
                
                # 获取最大的分数对应的索引
                best_trajectory_idx = torch.argmax(final_scores).item()
                
                # 释放pdm_data内存
                del pdm_data
                
                # 获取对应的轨迹
                poses = cluster_centers[best_trajectory_idx]  # 直接获取最佳轨迹
                poses = poses.numpy()  # 转换为numpy数组
                assert poses.shape == (8, 3), f"poses.shape should be (8, 3), but got {poses.shape}"
            elif test_hybird_disturb:
                add_gaussian_noise = True  # 设置为True使用高斯噪声，False使用相似轨迹
                
                # 1. 计算最佳索引 - 类似test_best_hybrid
                # 加载cluster centers
                cluster_centers = torch.tensor(np.load("/mnt/vdb1/shuyao.shang/data/navsim_workspace/dataset/cluster_centers_8192.npy"))  # [num_trajs, 8, 3]
                
                # 获取人类轨迹
                human_traj = targets["trajectory"].reshape(1, -1).float()  # [batch_size, 8*3]
                num_trajs = cluster_centers.shape[0]
                cluster_centers_reshaped = cluster_centers.reshape(num_trajs, -1).float()  # [num_trajs, 8*3]
                
                # 计算每个anchor轨迹与人类轨迹之间的L2距离
                l2_distances = torch.cdist(cluster_centers_reshaped.unsqueeze(0), human_traj, p=2)  # [1, num_trajs, 1]
                l2_distances = l2_distances.squeeze()  # [num_trajs]
                
                # 将距离转换为im_scores：使用softmax，距离越小分数越高
                im_scores = torch.softmax(-l2_distances, dim=-1).unsqueeze(0)  # [1, num_trajs]
                
                # 获取当前场景的token
                scene_token = scene.scene_metadata.initial_token
                
                # 加载预先计算的metric scores
                pdm_data = np.load("/mnt/vdb1/shuyao.shang/data/navsim_workspace/dataset/formatted_pdm_score_8192_test.npy", allow_pickle=True).item()
                
                # 检查token是否存在于pdm_data
                assert scene_token in pdm_data, f"Token {scene_token} not found in pdm_data."
                
                # 获取当前场景的metric scores
                trajectory_scores = pdm_data[scene_token]['trajectory_scores'][0]
                
                # 获取5个指标
                S_NC = torch.tensor(trajectory_scores['no_at_fault_collisions'], dtype=torch.float32)
                S_DAC = torch.tensor(trajectory_scores['drivable_area_compliance'], dtype=torch.float32)
                S_EP = torch.tensor(trajectory_scores['ego_progress'], dtype=torch.float32)
                S_TTC = torch.tensor(trajectory_scores['time_to_collision_within_bound'], dtype=torch.float32)
                S_COMFORT = torch.tensor(trajectory_scores['comfort'], dtype=torch.float32)
                
                # 确保没有零值（避免log计算出现-inf）
                epsilon = 1e-6
                S_NC = torch.clamp(S_NC, min=epsilon)
                S_DAC = torch.clamp(S_DAC, min=epsilon)
                S_EP = torch.clamp(S_EP, min=epsilon)
                S_TTC = torch.clamp(S_TTC, min=epsilon)
                S_COMFORT = torch.clamp(S_COMFORT, min=epsilon)
                
                # 确保im_scores和metric scores的维度匹配
                assert im_scores.size(1) == S_NC.size(0), f"im_scores size ({im_scores.size(1)}) doesn't match metric scores size ({S_NC.size(0)})"
                
                # 计算混合分数
                w = self._config.reward_weight  # 使用配置中的权重
                final_scores = (
                    w[0] * torch.log(im_scores[0]) +  # im_scores是[batch_size, num_trajs]
                    w[1] * torch.log(S_NC) +
                    w[2] * torch.log(S_DAC) +
                    w[3] * torch.log(5 * S_TTC + 2 * S_COMFORT + 5 * S_EP)
                )
                
                # 获取最大的分数对应的索引
                best_trajectory_idx = torch.argmax(final_scores).item()
                
                # 释放pdm_data内存
                del pdm_data
                
                # 2. 获取最佳轨迹
                best_trajectory = cluster_centers[best_trajectory_idx]  # [8, 3]
                
                if add_gaussian_noise:
                    # 3a. 扰动方式1: 对最佳轨迹添加高斯噪声 (10个变种)
                    result_trajectories = []
                    for i in range(10):
                        # 对每个维度添加高斯噪声：均值为0，标准差为0.1
                        noise = np.random.normal(0, 0.1, size=best_trajectory.shape)
                        noisy_trajectory = best_trajectory.numpy() + noise
                        result_trajectories.append(Trajectory(noisy_trajectory))
                    # 检查轨迹数量
                    assert len(result_trajectories) == 10, f"Expected 10 trajectories, got {len(result_trajectories)}"
                else:
                    # 3b. 扰动方式2: 找出与最佳轨迹最相似的10个轨迹
                    # 计算所有轨迹与最佳轨迹之间的距离
                    best_traj_reshaped = best_trajectory.reshape(1, -1)  # [1, 8*3]
                    distances = torch.cdist(cluster_centers_reshaped, best_traj_reshaped, p=2).squeeze()  # [num_trajs]
                    
                    # 将最佳轨迹自身的距离设为无穷大，确保它不会被选中
                    distances[best_trajectory_idx] = float('inf')
                    
                    # 确保有足够的轨迹可供选择
                    assert num_trajs > 10, f"Not enough trajectories to select 10 nearest (got {num_trajs})"
                    
                    # 获取距离最佳轨迹最近的10个轨迹的索引（不包括最佳轨迹自身）
                    closest_10_indices = torch.topk(distances, k=10, largest=False).indices
                    
                    # 获取对应的轨迹
                    result_trajectories = []
                    for idx in closest_10_indices:
                        trajectory = cluster_centers[idx].numpy()
                        result_trajectories.append(Trajectory(trajectory))
                    # 检查轨迹数量
                    assert len(result_trajectories) == 10, f"Expected 10 trajectories, got {len(result_trajectories)}"
                
                # 返回轨迹列表
                return result_trajectories
            else:
                # 使用原始模型预测
                predictions = self.forward(features, targets)
                cluster_centers = predictions["cluster_centers"]  # [num_trajs, 8, 3]
                policy_output = predictions["policy_output"]  # [batch_size, num_trajs]
                policy_output = torch.softmax(policy_output, dim=-1)  # [batch_size, num_trajs]
                res_info["policy_output"] = policy_output  # 保存policy_output

                batch_size = policy_output.shape[0]
                assert batch_size == 1, "batch_size should be 1"

                
                # 检查是否有intention预测
                if self._config.use_intention_head:
                    # 是否使用GT的intention来选择轨迹
                    # 可以从配置中读取该选项，如果没有配置，默认为False
                    use_GT_intention = getattr(self._config, 'use_GT_intention', False)
                    
                    # 使用GT人类轨迹的方向确定intention
                    human_traj = targets["trajectory"][0]  # [num_steps, 3]
                    
                    # 提取yaw值并计算平均值
                    human_yaws = human_traj[:, 2]  # [num_steps]
                    avg_human_yaw = torch.mean(human_yaws)
                    
                    # 根据平均yaw值确定GT intention
                    if avg_human_yaw > 0.5:
                        gt_intention = 0  # sharp_left
                    elif avg_human_yaw > 0.1:
                        gt_intention = 1  # slight_left
                    elif avg_human_yaw >= -0.1:
                        gt_intention = 2  # straight
                    elif avg_human_yaw >= -0.5:
                        gt_intention = 3  # slight_right
                    else:
                        gt_intention = 4  # sharp_right
                    
                    res_info["gt_intention"] = gt_intention  # 保存GT intention
                    
                    if use_GT_intention:
                        predicted_intention = gt_intention
                    else:
                        # 使用模型预测的intention
                        intention_output = predictions["intention_output"]  # [batch_size, 5]
                        # 获取最可能的意图类型
                        predicted_intention = torch.argmax(intention_output, dim=1)[0].item()  # 获取类别索引
                        # 保存预测的intention
                        res_info["predicted_intention"] = predicted_intention
                    
                    # 使用提供的intention预测，直接选择对应intention类别中的最佳轨迹
                    # 计算每个anchor轨迹的平均yaw
                    traj_yaws = cluster_centers[:, :, 2]  # [num_trajs, 8]
                    avg_yaws = torch.mean(traj_yaws, dim=1)  # [num_trajs]
                    
                    # 根据预测的intention确定mask
                    if predicted_intention == 0:  # sharp_left
                        mask = avg_yaws > 0.5
                    elif predicted_intention == 1:  # slight_left
                        mask = (avg_yaws > 0.1) & (avg_yaws <= 0.5)
                    elif predicted_intention == 2:  # straight
                        mask = (avg_yaws >= -0.1) & (avg_yaws <= 0.1)
                    elif predicted_intention == 3:  # slight_right
                        mask = (avg_yaws >= -0.5) & (avg_yaws < -0.1)
                    else:  # sharp_right
                        mask = avg_yaws < -0.5
                    
                    # 检查是否有符合条件的轨迹
                    if torch.sum(mask) > 0:
                        # 在符合intention的轨迹中选择policy_output分数最高的
                        masked_policy_output = policy_output.clone()
                        masked_policy_output[0, ~mask] = -float('inf')
                        
                        # 在符合intention的轨迹中选择分数最高的
                        best_trajectory_idx = torch.argmax(masked_policy_output, dim=-1)[0].item()
                        res_info["selected_by"] = "intention_filter"
                        res_info["best_trajectory_idx"] = best_trajectory_idx  # 保存best_trajectory_idx
                    else:
                        # 如果没有符合条件的轨迹，直接选择最高分
                        best_trajectory_idx = torch.argmax(policy_output[0]).item()
                        res_info["selected_by"] = "intention_fallback"
                        res_info["best_trajectory_idx"] = best_trajectory_idx  # 保存best_trajectory_idx
                else:
                    use_metric_scores_filter = False  # 设置为True使用metric scores筛选，False使用argmax选择
                    # 不使用intention预测时，使用metric_scores进行筛选
                    if "metric_scores" in predictions and use_metric_scores_filter:
                        metric_scores = predictions["metric_scores"]  # [batch_size, 5, num_trajs]

                        S_NC, S_DAC, S_EP, S_TTC, S_COMFORT = metric_scores.split(1, dim=1)  # [batch_size, 1, num_trajs]
                        S_NC, S_DAC, S_EP, S_TTC, S_COMFORT = S_NC.squeeze(1), S_DAC.squeeze(1), S_EP.squeeze(1), S_TTC.squeeze(1), S_COMFORT.squeeze(1)  # [batch_size, num_trajs]

                        # score weights
                        w = self._config.reward_weight
                        final_scores = (
                                w[1] * torch.log(S_NC) +
                                w[2] * torch.log(S_DAC) +
                                w[3] * torch.log(5 * S_TTC + 2 * S_COMFORT + 5 * S_EP)
                        ) # [batch_size, num_trajs]
                        final_scores = torch.softmax(final_scores, dim=-1)  # [batch_size, num_trajs]

                        policy_output = policy_output + final_scores  # [batch_size, num_trajs]
                        best_trajectory_idx = torch.argmax(policy_output[0]).item()
                        res_info["selected_by"] = "argmax_only"
                        res_info["best_trajectory_idx"] = best_trajectory_idx  # 保存best_trajectory_idx
                    else:
                        # 如果没有metric_scores，直接选择得分最高的轨迹
                        best_trajectory_idx = torch.argmax(policy_output[0]).item()
                        res_info["selected_by"] = "argmax_only"
                        res_info["best_trajectory_idx"] = best_trajectory_idx  # 保存best_trajectory_idx

                poses = cluster_centers[best_trajectory_idx]  # 直接获取最佳轨迹
                poses = poses.numpy()  # 直接使用，无需reshape
                assert poses.shape == (8, 3), f"poses.shape should be (8, 3), but got {poses.shape}"

            agent_trajectory = Trajectory(poses)
            human_trajectory = scene.get_future_trajectory(self._config.trajectory_sampling.num_poses)

        # 可视化BEV和图片
        show_img = False
        show_bev = False

        if show_img or show_bev:
            frame_idx = scene.scene_metadata.num_history_frames - 1  # current frame
            scene_token = scene.scene_metadata.initial_token
            os.makedirs(f'{self._output_dir}/visualization', exist_ok=True)

        # 展示八张图片
        if show_img:
            cams_name = ["cam_l0", "cam_f0", "cam_r0", "cam_l1", "cam_r1", "cam_l2", "cam_b0", "cam_r2"]
            imgs_list = []
            for cam_name in cams_name:
                img = getattr(agent_input.cameras[frame_idx], cam_name).image
                imgs_list.append(img)
            fig = plt.figure(figsize=(3 * imgs_list[0].shape[1] / 100, 3 * imgs_list[0].shape[0] / 100))
            fig.patch.set_alpha(0)  # 完全透明背景
            gs = plt.GridSpec(3, 3, wspace=0, hspace=0, width_ratios=[1, 1, 1], height_ratios=[1, 1, 1])
            positions = [
                (0, 0), (0, 1), (0, 2),
                (1, 0), (1, 2),
                (2, 0), (2, 1), (2, 2)
            ]
            # 绘制图像
            for idx, (i, j) in enumerate(positions):
                ax = fig.add_subplot(gs[i, j])
                ax.imshow(imgs_list[idx], aspect='auto')
                ax.set_axis_off()
                ax.margins(0)

            # 彻底隐藏中间区域
            ax = fig.add_subplot(gs[1, 1])
            ax.set_axis_off()
            ax.patch.set_alpha(0)  # 移除背景
            # 保存图像
            # plt.savefig(f"{self._output_dir}/visualization/{scene_token}_{direct}_8cams.png", bbox_inches='tight', pad_inches=0, transparent=True)
            plt.show()

        # 展示bev图
        if show_bev:
            save_top_K = False

            fig, ax = plt.subplots(1, 1, figsize=BEV_PLOT_CONFIG['figure_size'])
            add_configured_bev_on_ax(ax, scene.map_api, scene.frames[frame_idx])
            add_trajectory_to_bev_ax(ax, human_trajectory, TRAJECTORY_CONFIG['human'])
            add_trajectory_to_bev_ax(ax, agent_trajectory, TRAJECTORY_CONFIG['agent'])
            configure_bev_ax(ax)
            configure_ax(ax)
            # show fig
            plt.show()
            # save fig
            direction = features["status_feature"][0, :4]
            if direction[0] == 1:
                direct = "left"
            elif direction[1] == 1:
                direct = "straight"
            elif direction[2] == 1:
                direct = "right"
            else:
                direct = "unknown"
            fig.savefig(f'{self._output_dir}/visualization/{scene_token}_{direct}.png')
            plt.close()

            # 额外保存 Top K 轨迹的 BEV 图 (当 use_anchor 和 use_metric_score 都为 True 时)
            if save_top_K:
                # 保存 Top K=10 轨迹的 BEV 图
                K = 10
                M = 100
                # 获取 Top K 得分轨迹的索引
                top_k_indices = torch.topk(final_scores[0], k=min(K, final_scores[0].size(0)), dim=0).indices

                # 绘制 Top K 轨迹的 BEV 图
                fig, ax = plt.subplots(1, 1, figsize=BEV_PLOT_CONFIG['figure_size'])
                add_configured_bev_on_ax(ax, scene.map_api, scene.frames[frame_idx])
                add_trajectory_to_bev_ax(ax, human_trajectory, TRAJECTORY_CONFIG['human'])

                # 绘制 Top K 轨迹
                for idx in top_k_indices:
                    trajectory_poses = cluster_centers[idx].numpy()  # 直接使用形状为[8, 3]的张量
                    top_k_trajectory = Trajectory(trajectory_poses)
                    ELLIS_5: Dict[int, str] = {
                        0: "#DE7061",  # red
                        1: "#B0E685",  # green
                        2: "#4AC4BD",  # cyan
                        3: "#E38C47",  # orange
                        4: "#699CDB",  # blue
                    }
                    trajectory_config = TRAJECTORY_CONFIG['agent'].copy()
                    trajectory_config['fill_color'] = ELLIS_5[3]
                    trajectory_config['line_color'] = ELLIS_5[3]
                    add_trajectory_to_bev_ax(ax, top_k_trajectory, trajectory_config)

                configure_bev_ax(ax)
                configure_ax(ax)
                fig.savefig(f'{self._output_dir}/visualization/{scene_token}_{direct}_top{K}.png')
                plt.close()

                # 额外保存 Top M=100 轨迹的可视化图 (不含 BEV)
                top_m_indices = torch.topk(final_scores[0], k=min(M, final_scores[0].size(0)), dim=0).indices

                # 创建轨迹可视化图
                fig, ax = plt.subplots(1, 1, figsize=(10, 10))
                ax.set_aspect('equal')

                # 设置原点为中心
                ax.set_xlim([-30, 30])
                ax.set_ylim([-30, 30])
                ax.set_xlabel('X (m)')
                ax.set_ylabel('Y (m)')
                ax.grid(True)

                # 绘制人类轨迹
                human_x = human_trajectory.poses[:, 0]
                human_y = human_trajectory.poses[:, 1]
                ax.plot(human_x, human_y, 'r-', linewidth=2, label='Human')

                # 绘制 Top M 轨迹
                max_score = torch.max(final_scores[0][top_m_indices])
                min_score = torch.min(final_scores[0][top_m_indices])
                score_range = max_score - min_score if max_score != min_score else 1.0

                for idx in top_m_indices:
                    trajectory_poses = cluster_centers[idx].numpy()
                    # 提取 x 和 y 坐标
                    x = trajectory_poses[:, 0]
                    y = trajectory_poses[:, 1]

                    # 根据分数计算颜色深度
                    score = final_scores[0][idx]
                    color_intensity = 0.2 + 0.8 * float((score - min_score) / score_range)
                    ax.plot(x, y, '-', color=(0, 0, color_intensity), linewidth=1, alpha=0.5)

                # 突出显示最佳轨迹
                best_trajectory_poses = cluster_centers[best_trajectory_idx].numpy()
                best_x = best_trajectory_poses[:, 0]
                best_y = best_trajectory_poses[:, 1]
                ax.plot(best_x, best_y, 'g-', linewidth=2, label='Best')

                ax.legend()
                ax.set_title(f'Top {M} Trajectories (Score-colored)')
                fig.savefig(f'{self._output_dir}/visualization/{scene_token}_{direct}_top{M}_trajectories.png')
                plt.close()

        agent_poses = poses
        human_poses = human_trajectory.poses
        L1_loss = np.abs(agent_poses - human_poses).sum() / 24
        res_info["L1_loss"] = L1_loss

        # extract trajectory
        return agent_trajectory, res_info

    def _select_trajectory_two_stage(self, policy_output, cluster_centers):
        """
        使用两阶段选择方法选择最佳轨迹:
        1. 将轨迹按intention分类
        2. 计算每个intention类别中top-10轨迹的平均概率
        3. 选择平均概率最高的intention类别
        4. 在该intention类别中选择概率最高的轨迹
        
        Args:
            policy_output: 轨迹概率分布 [batch_size, num_trajs]
            cluster_centers: 轨迹集合 [num_trajs, num_steps, 3]
            
        Returns:
            int: 最佳轨迹的索引
        """
        # 计算每个anchor轨迹的平均yaw
        traj_yaws = cluster_centers[:, :, 2]  # [num_trajs, 8]
        avg_yaws = torch.mean(traj_yaws, dim=1)  # [num_trajs]
        
        # 按照intention对所有轨迹进行分类
        intention_masks = {
            0: avg_yaws > 0.5,                       # sharp_left
            1: (avg_yaws > 0.1) & (avg_yaws <= 0.5),  # slight_left
            2: (avg_yaws >= -0.1) & (avg_yaws <= 0.1), # straight
            3: (avg_yaws >= -0.5) & (avg_yaws < -0.1), # slight_right
            4: avg_yaws < -0.5                       # sharp_right
        }
        
        # 计算每个intention类别中top-10轨迹的平均概率
        top_k = 10  # 每个intention类别选择的top-k数量
        intention_avg_probs = {}
        intention_max_indices = {}
        
        for intention_id, mask in intention_masks.items():
            # 检查该intention类别是否有足够的轨迹
            if torch.sum(mask) > 0:
                # 获取该intention类别下的所有轨迹的概率
                probs_for_intention = policy_output[0, mask]
                
                # 计算该intention下轨迹的数量
                num_trajs_in_intention = probs_for_intention.shape[0]
                
                # 选择top-k（如果不足k个，则全选）
                k = min(top_k, num_trajs_in_intention)
                top_k_probs, top_k_indices = torch.topk(probs_for_intention, k=k)
                
                # 计算top-k概率的平均值
                avg_prob = torch.mean(top_k_probs)
                intention_avg_probs[intention_id] = avg_prob
                
                # 获取该intention下概率最大的轨迹在原始索引中的位置
                # 先获取mask为True的索引
                original_indices = torch.where(mask)[0]
                # 然后获取probs_for_intention中最大概率对应的原始索引
                max_prob_idx = torch.argmax(probs_for_intention)
                max_idx_in_original = original_indices[max_prob_idx]
                intention_max_indices[intention_id] = max_idx_in_original
        
        # 如果有任何intention类别包含轨迹
        if intention_avg_probs:
            # 找出平均概率最高的intention
            best_intention_id = max(intention_avg_probs, key=intention_avg_probs.get)
            
            # 打印选择的intention及其平均概率，便于分析
            # intention_names = {
            #     0: "sharp_left",
            #     1: "slight_left",
            #     2: "straight",
            #     3: "slight_right",
            #     4: "sharp_right"
            # }
            # print(f"选择intention: {intention_names[best_intention_id]}, 平均概率: {intention_avg_probs[best_intention_id]:.4f}")
            
            # 选择该intention类别中概率最高的轨迹
            best_trajectory_idx = intention_max_indices[best_intention_id].item()
        else:
            # 回退方案：如果没有任何intention类别包含轨迹（极少数情况）
            best_trajectory_idx = torch.argmax(policy_output[0]).item()
            print("警告: 没有找到任何符合intention分类的轨迹，回退到直接选择最高概率轨迹")
        
        return best_trajectory_idx

    def get_training_callbacks(self) -> List[pl.Callback]:
        """Inherited, see superclass."""
        return [TransfuserCallback(self._config), pl.callbacks.ModelCheckpoint(every_n_epochs=5, save_top_k=-1, filename='{epoch}')]

    def batch_compute_trajectory(self, agent_inputs: List[AgentInput], scenes: List[Scene] = None) -> Tuple[List[Trajectory], List[Dict[str, Any]]]:
        """
        批量计算轨迹，专用于大规模评估。只使用原始模型预测。
        使用向量化操作高效处理整个批次。
        
        :param agent_inputs: 一批AgentInput对象列表
        :param scenes: 一批Scene对象列表（可选）
        :return: 轨迹列表和每个样本的结果信息字典列表
        """
        self.eval()
        batch_size = len(agent_inputs)
        
        # 获取模型所在的设备
        device = next(self.parameters()).device
        
        # 构建批量特征
        batch_features = {}
        for i, agent_input in enumerate(agent_inputs):
            # 为每个输入构建特征
            features = {}
            for builder in self.get_feature_builders():
                features.update(builder.compute_features(agent_input))
            
            # 第一个输入，初始化batch特征字典
            if i == 0:
                for k, v in features.items():
                    # 创建形状为[batch_size, ...]的空张量
                    if v is not None:
                        shape = [batch_size] + list(v.shape)
                        batch_features[k] = torch.zeros(shape, dtype=v.dtype, device=device)
                    else:
                        batch_features[k] = torch.empty(0, device=device)
            
            # 填充batch特征，并移动到正确的设备上
            for k, v in features.items():
                if v is not None:
                    batch_features[k][i] = v.to(device)
        
        # 计算人类轨迹(如果有scenes)
        if scenes:
            human_trajectories = []
            for scene in scenes:
                human_traj = scene.get_future_trajectory(self._config.trajectory_sampling.num_poses)
                human_trajectories.append(human_traj)
        
        # 进行模型前向传播 - 只进行一次前向传播处理整个批次
        with torch.no_grad():
            # 只使用原始模型预测
            predictions = self.forward(batch_features, None)
            cluster_centers = predictions["cluster_centers"]  # [num_trajs, 8, 3]
            policy_output = predictions["policy_output"]  # [batch_size, num_trajs]
            policy_output = torch.softmax(policy_output, dim=-1)  # [batch_size, num_trajs]

            best_indices = torch.argmax(policy_output, dim=1)  # [batch_size]
                
            # 初始化结果信息列表
            res_info_list = []
            for i in range(batch_size):
                res_info = {
                    "policy_output": policy_output[i].clone(),
                    "selected_by": "argmax_only"
                }
                res_info_list.append(res_info)
            
            # 保存best_trajectory_idx
            for i in range(batch_size):
                res_info_list[i]["best_trajectory_idx"] = best_indices[i].item()
            
            # 构建轨迹列表
            trajectories = []
            for i in range(batch_size):
                idx = best_indices[i].item()
                poses = cluster_centers[idx].cpu().numpy()  # [8, 3]
                assert poses.shape == (8, 3), f"poses.shape should be (8, 3), but got {poses.shape}"
                
                # 计算L1 loss (如果有scenes)
                if scenes:
                    human_poses = human_trajectories[i].poses
                    L1_loss = np.abs(poses - human_poses).sum() / 24
                    res_info_list[i]["L1_loss"] = L1_loss
                
                # 创建轨迹对象
                trajectories.append(Trajectory(poses))
        
        return trajectories, res_info_list

    # 优化器和学习率调度器
    def get_optimizers(self) -> Union[Optimizer, Dict[str, Union[Optimizer, LRScheduler]]]:
        """Inherited, see superclass."""
        return self.get_coslr_optimizers()

    def get_coslr_optimizers(self):

        optimizer_cfg = dict(type=self._config.optimizer_type,
                             lr=self._lr,
                             weight_decay=self._config.weight_decay,
                             paramwise_cfg=self._config.opt_paramwise_cfg
                             )
        scheduler_cfg = dict(type=self._config.scheduler_type,
                             milestones=self._config.lr_steps,
                             gamma=0.1,
                             )

        optimizer_cfg = DictConfig(optimizer_cfg)
        scheduler_cfg = DictConfig(scheduler_cfg)

        with open_dict(optimizer_cfg):
            paramwise_cfg = optimizer_cfg.pop('paramwise_cfg', None)

        if paramwise_cfg:
            params = []
            pgs = [[] for _ in paramwise_cfg['name']]
            for k, v in self._transfuser_model.named_parameters():
                in_param_group = True
                for i, (pattern, pg_cfg) in enumerate(paramwise_cfg['name'].items()):
                    if pattern in k:
                        pgs[i].append(v)
                        in_param_group = False
                if in_param_group:
                    params.append(v)
        else:
            params = self._transfuser_model.parameters()

        optimizer = build_from_configs(optim, optimizer_cfg, params=params)
        if paramwise_cfg:
            for pg, (_, pg_cfg) in zip(pgs, paramwise_cfg['name'].items()):
                cfg = {}
                if 'lr_mult' in pg_cfg:
                    cfg['lr'] = optimizer_cfg['lr'] * pg_cfg['lr_mult']
                optimizer.add_param_group({'params': pg, **cfg})

        scheduler = WarmupCosLR(
            optimizer=optimizer,
            lr=self._lr,
            min_lr=self.min_lr,
            epochs=self.max_epochs,
            warmup_epochs=3,
        )

        if 'interval' in scheduler_cfg:
            scheduler = {'scheduler': scheduler, 'interval': scheduler_cfg['interval']}

        return {'optimizer': optimizer, 'lr_scheduler': scheduler}


class WarmupCosLR(_LRScheduler):
    def __init__(
            self, optimizer, min_lr, lr, warmup_epochs, epochs, last_epoch=-1, verbose=False
    ) -> None:
        self.min_lr = min_lr
        self.lr = lr
        self.epochs = epochs
        self.warmup_epochs = warmup_epochs
        super(WarmupCosLR, self).__init__(optimizer, last_epoch, verbose)

    def state_dict(self):
        """Returns the state of the scheduler as a :class:`dict`.

        It contains an entry for every variable in self.__dict__ which
        is not the optimizer.
        """
        return {
            key: value for key, value in self.__dict__.items() if key != "optimizer"
        }

    def load_state_dict(self, state_dict):
        """Loads the schedulers state.

        Args:
            state_dict (dict): scheduler state. Should be an object returned
                from a call to :meth:`state_dict`.
        """
        self.__dict__.update(state_dict)

    def get_init_lr(self):
        lr = self.lr / self.warmup_epochs
        return lr

    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            lr = self.lr * (self.last_epoch + 1) / self.warmup_epochs
        else:
            lr = self.min_lr + 0.5 * (self.lr - self.min_lr) * (
                    1
                    + math.cos(
                math.pi
                * (self.last_epoch - self.warmup_epochs)
                / (self.epochs - self.warmup_epochs)
            )
            )
        if "lr_scale" in self.optimizer.param_groups[0]:
            return [lr * group["lr_scale"] for group in self.optimizer.param_groups]

        return [lr for _ in self.optimizer.param_groups]
