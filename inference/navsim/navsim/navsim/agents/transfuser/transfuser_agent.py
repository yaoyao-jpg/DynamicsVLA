import io
import os
import time
from typing import Any, List, Dict, Optional, Union

import imageio
import matplotlib.pyplot as plt
import numpy as np
import pytorch_lightning as pl
import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from PIL import Image

from navsim.agents.abstract_agent import AbstractAgent
from navsim.agents.transfuser.transfuser_callback import TransfuserCallback
from navsim.agents.transfuser.transfuser_config import TransfuserConfig
from navsim.agents.transfuser.transfuser_features import TransfuserFeatureBuilder, TransfuserTargetBuilder
from navsim.agents.transfuser.transfuser_loss import transfuser_loss
from navsim.agents.transfuser.transfuser_model import TransfuserModel
from navsim.agents.transfuser.anchor_transfuser_model import AnchorTransfuserModel
from navsim.common.dataclasses import AgentInput, Scene, SensorConfig, Trajectory, PDMResults
from navsim.planning.training.abstract_feature_target_builder import AbstractFeatureBuilder, AbstractTargetBuilder
from navsim.planning.utils.Pose_convert import transform_rel_StateSE2_to_abs_StateSE2, se2_to_se3
from navsim.planning.utils.socket_send_recv import send_array, recv_array
from navsim.visualization.bev import add_configured_bev_on_ax, add_trajectory_to_bev_ax
from navsim.visualization.config import BEV_PLOT_CONFIG, TRAJECTORY_CONFIG
from navsim.visualization.plots import configure_ax, configure_bev_ax


class TransfuserAgent(AbstractAgent):
    """Agent interface for TransFuser baseline."""

    def __init__(
            self,
            config: TransfuserConfig,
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

        self._checkpoint_path = checkpoint_path
        self._transfuser_model = AnchorTransfuserModel(config)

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
    ) -> torch.Tensor:
        """Inherited, see superclass."""
        return transfuser_loss(targets, predictions, self._config)

    def compute_trajectory(self, agent_input: AgentInput, scene: Scene, sock=None) -> Trajectory:
        """
        Computes the ego vehicle trajectory.
        :param current_input: Dataclass with agent inputs.
        :return: Trajectory representing the predicted ego's position in future
        """
        self.eval()
        features: Dict[str, torch.Tensor] = {}
        best_trajectory_idx =  None
        # build features
        for builder in self.get_feature_builders():
            features.update(builder.compute_features(agent_input))

        # add batch dimension
        features = {k: v.unsqueeze(0) if v is not None else torch.empty(0) for k, v in features.items()}
        human_trajectory = scene.get_future_trajectory(self._config.trajectory_sampling.num_poses)

        targets = {"trajectory": torch.from_numpy(human_trajectory.poses).unsqueeze(0)}

        # forward pass
        with torch.no_grad():
            use_anchor = True
            if use_anchor:
                if self._config.use_policy_score:
                    predictions = self.forward(features, targets)
                    cluster_centers = predictions["cluster_centers"]  # [num_trajs, 8, 3]
                    policy_output = predictions["policy_output"]  # [batch_size, num_trajs]
                    policy_output = torch.softmax(policy_output, dim=-1)  # [batch_size, num_trajs]

                    ##################################################################################################################################
                    # im_scores = predictions["im_scores"]  # [batch_size, num_trajs]
                    # metric_scores = predictions["metric_scores"]  # [batch_size, 5, num_trajs]
                    #
                    # batch_size = im_scores.shape[0]
                    # assert batch_size == 1, "batch_size should be 1"
                    #
                    # S_NC, S_DAC, S_EP, S_TTC, S_COMFORT = metric_scores.split(1, dim=1)  # [batch_size, 1, num_trajs]
                    # S_NC, S_DAC, S_EP, S_TTC, S_COMFORT = S_NC.squeeze(1), S_DAC.squeeze(1), S_EP.squeeze(1), S_TTC.squeeze(1), S_COMFORT.squeeze(1)  # [batch_size, num_trajs]
                    #
                    # # score weights
                    # w = self._config.reward_weight
                    # final_scores = (
                    #         w[0] * torch.log(im_scores) +
                    #         w[1] * torch.log(S_NC) +
                    #         w[2] * torch.log(S_DAC) +
                    #         w[3] * torch.log(5 * S_TTC + 2 * S_COMFORT + 5 * S_EP)
                    # ) # [batch_size, num_trajs]
                    # final_scores = torch.softmax(final_scores, dim=-1)  # [batch_size, num_trajs]
                    #
                    # policy_output = policy_output * final_scores  # [batch_size, num_trajs]
                    ##################################################################################################################################

                    batch_size = policy_output.shape[0]
                    assert batch_size == 1, "batch_size should be 1"

                    best_trajectory_idx = torch.argmax(policy_output, dim=-1)  # Shape: [batch_size]
                    best_trajectory_idx = best_trajectory_idx[0].item()    # 转为标量

                    poses = cluster_centers[best_trajectory_idx]  # 直接获取最佳轨迹
                    poses = poses.numpy()  # 直接使用，无需reshape
                    assert poses.shape == (8, 3), f"poses.shape should be (8, 3), but got {poses.shape}"

                elif self._config.use_metric_score:
                    predictions = self.forward(features, targets)

                    cluster_centers = predictions["cluster_centers"] # [num_trajs, 8, 3]
                    im_scores = predictions["im_scores"]  # [batch_size, num_trajs]
                    metric_scores = predictions["metric_scores"]  # [batch_size, 5, num_trajs]

                    batch_size = im_scores.shape[0]
                    assert batch_size == 1, "batch_size should be 1"

                    S_NC, S_DAC, S_EP, S_TTC, S_COMFORT = metric_scores.split(1, dim=1)  # [batch_size, 1, num_trajs]
                    S_NC, S_DAC, S_EP, S_TTC, S_COMFORT = S_NC.squeeze(1), S_DAC.squeeze(1), S_EP.squeeze(1), S_TTC.squeeze(1), S_COMFORT.squeeze(1)  # [batch_size, num_trajs]

                    # 从npz文件读取GT metric scores
                    # metric_scores_path = "/mnt/vdb1/shuyao.shang/data/navsim_workspace/dataset/metric_scores.npz"
                    # metric_scores_data = np.load(metric_scores_path, allow_pickle=True)
                    # scene_token = scene.scene_metadata.initial_token
                    # assert scene_token in metric_scores_data, f"scene_token {scene_token} not found in metric_scores.npz"
                    # # 获取PDMS_best_idx
                    # PDMS_best_idx = metric_scores_data[scene_token]

                    # score weights
                    w = self._config.reward_weight
                    final_scores = (
                            w[0] * torch.log(im_scores) +
                            w[1] * torch.log(S_NC) +
                            w[2] * torch.log(S_DAC) +
                            w[3] * torch.log(5 * S_TTC + 2 * S_COMFORT + 5 * S_EP)
                    ) # [batch_size, num_trajs]

                    best_trajectory_idx = torch.argmax(final_scores, dim=-1)  # Shape: [batch_size]
                    best_trajectory_idx = best_trajectory_idx[0].item()    # 转为标量

                    poses = cluster_centers[best_trajectory_idx]  # 直接获取最佳轨迹
                    poses = poses.numpy()  # 直接使用，无需reshape
                    assert poses.shape == (8, 3), f"poses.shape should be (8, 3), but got {poses.shape}"
                else:
                    predictions = self.forward(features, targets)
                    cluster_centers = predictions["cluster_centers"]  # [batch_size, num_trajs, 8, 3]
                    # 使用原来的模型预测
                    best_trajectory_idx = torch.argmax(predictions["im_scores"], dim=-1)  # [batch_size]

                    poses = cluster_centers[best_trajectory_idx]  # 直接获取最佳轨迹
                    batch_size = poses.shape[0]
                    poses = poses.numpy()  # 直接使用，无需reshape
            else:
                predictions = self.forward(features, targets)
                poses = predictions["trajectory"].squeeze(0).numpy()

        agent_trajectory = Trajectory(poses)
        human_trajectory = scene.get_future_trajectory(self._config.trajectory_sampling.num_poses)

        if sock is not None:
            # render agent_trajectory的图片
            history_len = len(agent_input.global_ego_poses)
            pred_len = human_trajectory.poses.shape[0]

            initial_pose = agent_input.global_ego_poses[-1]
            pred_absolute_states = transform_rel_StateSE2_to_abs_StateSE2(agent_trajectory, initial_pose)
            human_absolute_states = transform_rel_StateSE2_to_abs_StateSE2(human_trajectory, initial_pose)

            pred_absolute_states_4x4_list = [scene.frames[i].ego_status_4x4 for i in range(history_len)]
            for i in range(pred_len):
                gt_ego_state_4x4 = scene.frames[i + history_len].ego_status_4x4
                gt_pitch = scene.frames[i + history_len].pitch
                gt_roll = scene.frames[i + history_len].roll
                pred_absolute_states_4x4 = se2_to_se3(pred_absolute_states[i].x, pred_absolute_states[i].y,
                                                      pred_absolute_states[i].heading,
                                                      gt_ego_state_4x4, gt_pitch, gt_roll)
                pred_absolute_states_4x4_list.append(pred_absolute_states_4x4)
                human_absolute_states_4x4 = se2_to_se3(human_absolute_states[i].x, human_absolute_states[i].y,
                                                       human_absolute_states[i].heading,
                                                       gt_ego_state_4x4, gt_pitch, gt_roll)
            # send global_ego_poses_4x4 to server
            global_ego_poses_4x4 = np.stack(pred_absolute_states_4x4_list, axis=0)
            log_name = scene.scene_metadata.log_name
            while True:
                is_send = send_array(sock, global_ego_poses_4x4, log_name)
                if is_send:
                    print(f"send {log_name} global_ego_poses_4x4")
                    break
            # recv img_array from server
            while True:
                img_array = recv_array(sock)
                if img_array is not None:
                    print(f"recv {log_name} img_array")
                    break

            cam_img_dict_list = []
            assert global_ego_poses_4x4.shape[0] * 8 == img_array.shape[0], "img_array size is not correct"
            for frame_idx in range(global_ego_poses_4x4.shape[0]):
                cam_img_dict = {}
                cams_name = ["cam_l0", "cam_f0", "cam_r0", "cam_l1", "cam_r1", "cam_l2", "cam_b0", "cam_r2"]
                for cam_idx, camera_name in enumerate(cams_name):
                    cam_img_dict[camera_name] = img_array[frame_idx * 8 + cam_idx]
                cam_img_dict_list.append(cam_img_dict)

            for frame_i, cam_img_dict in enumerate(cam_img_dict_list):
                imgs_list = []
                for cam_name in cams_name:
                    img = cam_img_dict[cam_name]
                    imgs_list.append(img)
                fig = plt.figure(figsize=(16, 9), dpi=300, facecolor='none')
                fig.patch.set_alpha(0)  # 完全透明背景
                gs = plt.GridSpec(3, 3, wspace=0, hspace=0, width_ratios=[1, 1, 1], height_ratios=[1, 1, 1])
                positions = [
                    (0, 0), (0, 1), (0, 2),
                    (1, 0), (1, 2),
                    (2, 0), (2, 1), (2, 2)
                ]
                for idx, (i, j) in enumerate(positions):
                    ax = fig.add_subplot(gs[i, j])
                    ax.imshow(imgs_list[idx], aspect='auto')
                    ax.set_axis_off()
                    ax.margins(0)
                ax = fig.add_subplot(gs[1, 1])
                ax.set_axis_off()
                ax.patch.set_alpha(0)  # 移除背景
                # 直接保存为图片文件
                frame_path = f"/mnt/vdb1/shuyao.shang/{log_name}_GT_view/{frame_i}.png"
                os.makedirs(os.path.dirname(frame_path), exist_ok=True)
                plt.savefig(frame_path, format='png', bbox_inches='tight', pad_inches=0, transparent=True)
                print(f"图片已保存到: {frame_path}")
                plt.close(fig)

        # 可视化BEV和图片
        frame_idx = scene.scene_metadata.num_history_frames - 1  # current frame
        scene_token = scene.scene_metadata.initial_token
        os.makedirs(f'{self._output_dir}/visualization', exist_ok=True)

        show_img = False
        show_bev = False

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
            if use_anchor and self._config.use_metric_score:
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

                # 计算PDMS_best_idx在final_scores中的排名
                pdms_score = final_scores[0][PDMS_best_idx]
                pdms_rank = torch.sum(final_scores[0] > pdms_score).item() + 1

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

                # 绘制PDMS最佳轨迹
                pdms_trajectory_poses = cluster_centers[PDMS_best_idx].numpy()
                pdms_x = pdms_trajectory_poses[:, 0]
                pdms_y = pdms_trajectory_poses[:, 1]
                ax.plot(pdms_x, pdms_y, 'b-', linewidth=2, label='PDMS Best')

                ax.legend()
                ax.set_title(f'Top {M} Trajectories (Score-colored) - PDMS_best_idx is top{pdms_rank}')
                fig.savefig(f'{self._output_dir}/visualization/{scene_token}_{direct}_top{M}_trajectories.png')
                plt.close()

        agent_poses = poses
        human_poses = human_trajectory.poses
        L1_loss = np.abs(agent_poses - human_poses).sum() / 24
        # if self._config.condition_model_architecture == "transfuser":
        #     grid = self._visualize_model(features, predictions)  # ndarray
        #     # print(type(grid))
        #     plt.imsave(f'{self._output_dir}/visualization/{scene_token}_bevmap.png', grid)

        # extract trajectory
        return agent_trajectory, L1_loss

    def get_optimizers(self) -> Union[Optimizer, Dict[str, Union[Optimizer, LRScheduler]]]:
        """Inherited, see superclass."""
        return torch.optim.Adam(self._transfuser_model.parameters(), lr=self._lr)

    def get_training_callbacks(self) -> List[pl.Callback]:
        """Inherited, see superclass."""
        return [TransfuserCallback(self._config),
                pl.callbacks.ModelCheckpoint(every_n_epochs=5, save_top_k=-1, filename='epoch={epoch}')]
