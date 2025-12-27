from typing import Dict
import numpy as np
import torch
import torch.nn as nn
import os

from navsim.agents.transfuser.policy_transfuser_config import PolicyTransfuserConfig
from navsim.agents.transfuser.transfuser_backbone import TransfuserBackbone
from navsim.agents.transfuser.transfuser_backbone_v99 import V299Backbone
from navsim.agents.transfuser.transfuser_features import BoundingBox2DIndex
from navsim.common.enums import StateSE2Index


class PolicyTransfuserModel(nn.Module):
    """Torch module for Transfuser."""

    def __init__(self, config: PolicyTransfuserConfig):
        """
        Initializes TransFuser torch module.
        :param config: global config dataclass of TransFuser.
        """

        super().__init__()

        # 添加基于anchor的相关模块
        self.num_trajs = config.num_trajs
        cluster_centers_feature_dim = config.trajectory_sampling.num_poses * StateSE2Index.size()
        score_head_hidden_dim = 128

        # 从文件加载预先定义的anchor轨迹
        cluster_file = getattr(config, 'cluster_file_path', None)
        assert cluster_file and os.path.exists(cluster_file), f"cluster_file_path {cluster_file} does not exist"
        self.cluster_centers = torch.nn.Parameter(torch.tensor(np.load(cluster_file)), requires_grad=False)
        # 确保聚类中心数量与配置中的轨迹数量一致
        assert self.cluster_centers.shape[0] == self.num_trajs, f"聚类中心数量 {self.cluster_centers.shape[0]} 与配置中的轨迹数量 {self.num_trajs} 不一致"

        # 是否使用位置编码
        self.use_positional_encoding = getattr(config, 'use_positional_encoding', True)
        # 编码风格，'transformer'或'nerf'
        self.pos_encode_style = getattr(config, 'pos_encode_style', 'nerf')
        # 位置编码的最大频率 L - 根据编码风格硬编码
        if self.pos_encode_style == 'transformer':
            self.pos_encode_multires = 128  # transformer风格使用128
        else:
            self.pos_encode_multires = 10   # nerf风格使用10
            
        # 如果使用位置编码，输入维度会变大
        if self.use_positional_encoding:
            # 每个坐标值编码为2L维（L个sin和L个cos）
            # 3维(x,y,yaw) -> 3*2*L维
            pos_encode_dim_per_coord = 2 * self.pos_encode_multires
            # 总特征维度: 时间步数 * 维度数 * 每维编码后的大小
            cluster_centers_feature_dim = config.trajectory_sampling.num_poses * 3 * pos_encode_dim_per_coord

        self._query_splits = [config.num_bounding_boxes, self.num_trajs]

        self._config = config

        self._backbone = TransfuserBackbone(config)
        self._keyval_embedding = nn.Embedding(8 ** 2, config.tf_d_model)  # 8x8 feature grid
        # 将一个query_embedding拆分为两个独立的embedding
        self._traj_query_embedding = nn.Embedding(self.num_trajs, config.tf_d_model)
        self._agent_query_embedding = nn.Embedding(config.num_bounding_boxes, config.tf_d_model)

        # usually, the BEV features are variable in size.
        self._bev_downscale = nn.Conv2d(512, config.tf_d_model, kernel_size=1)
        self._status_encoding = nn.Linear(4 + 2 + 2, config.tf_d_model)

        self._bev_semantic_head = nn.Sequential(
            nn.Conv2d(
                config.bev_features_channels,
                config.bev_features_channels,
                kernel_size=(3, 3),
                stride=1,
                padding=(1, 1),
                bias=True,
            ),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                config.bev_features_channels,
                config.num_bev_classes,
                kernel_size=(1, 1),
                stride=1,
                padding=0,
                bias=True,
            ),
            nn.Upsample(
                size=(config.lidar_resolution_height // 2, config.lidar_resolution_width),
                mode="bilinear",
                align_corners=False,
            ),
        )

        tf_decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.tf_d_model,
            nhead=config.tf_num_head,
            dim_feedforward=config.tf_d_ffn,
            dropout=config.tf_dropout,
            batch_first=True,
        )

        self._tf_decoder = nn.TransformerDecoder(tf_decoder_layer, config.tf_num_layers)

        self._agent_head = AgentHead(
            num_agents=config.num_bounding_boxes,
            d_ffn=config.tf_d_ffn,
            d_model=config.tf_d_model,
        )

        if self._config.use_anchor_head:
            # anchor特征提取
            self.mlp_planning_vb = nn.Sequential(
                nn.Linear(cluster_centers_feature_dim, score_head_hidden_dim),
                nn.ReLU(),
                nn.Linear(score_head_hidden_dim, config.tf_d_model),
            )

            # Transformer编码器
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=config.tf_d_model,
                nhead=config.tf_num_head,
                dim_feedforward=config.tf_d_ffn,
                dropout=config.tf_dropout,
                batch_first=True
            )
            self.cluster_encoder = nn.TransformerEncoder(encoder_layer, num_layers=3)

            # 连接ego状态和anchor特征的MLP
            self.encode_ego_feat_mlp = nn.Sequential(
                nn.Linear(config.tf_d_model + config.tf_d_model, config.tf_d_model),
                nn.ReLU(),
                nn.Linear(config.tf_d_model, config.tf_d_model),
            )

            # 定义policy head
            self.policy_head = nn.Sequential(
                nn.Linear(config.tf_d_model, score_head_hidden_dim),
                nn.ReLU(),
                nn.Linear(score_head_hidden_dim, 1),
            )
        else:
            # 当不使用anchor头时，使用简单MLP
            self.traj_mlp = nn.Sequential(
                nn.Linear(config.tf_d_model, config.tf_d_ffn),
                nn.ReLU(),
                nn.Linear(config.tf_d_ffn, config.trajectory_sampling.num_poses * StateSE2Index.size()),
            )
            
        # 如果使用intention head，添加相关层
        if self._config.use_intention_head:
            # 修改intention head的输入维度，因为需要同时处理avg_trajectory和status_encoding
            self.intention_head = nn.Sequential(
                nn.Linear(config.tf_d_model * 2, score_head_hidden_dim),  # 输入维度翻倍，因为拼接了两个向量
                nn.ReLU(),
                nn.Linear(score_head_hidden_dim, 5),  # 5个方向："sharp_left", "slight_left", "forward", "slight_right", "sharp_right"
            )

        if self._config.use_metric_score:
            self.metric_score_heads = nn.ModuleList([
                    nn.Sequential(
                        nn.Linear(config.tf_d_model, score_head_hidden_dim),
                        nn.ReLU(),
                        nn.Linear(score_head_hidden_dim, 1),
                    ) for _ in range(5)
                ])

    def positional_encoding(self, x):
        """
        对输入的坐标应用Transformer风格或NeRF风格的位置编码
        
        :param x: 形状为[num_trajs, num_steps, 3]的张量
        :return: 编码后的张量，形状为[num_trajs, num_steps*3*2*L]，sin和cos交替排列
        """
        device = x.device
        dtype = x.dtype
        
        # 获取张量形状 - 注意x现在是[num_trajs, num_steps, 3]
        num_trajs, num_steps, channels = x.shape
        assert channels == 3, f"期望输入通道为3(x,y,yaw)，但得到{channels}"
        
        # 计算编码后的维度
        L = self.pos_encode_multires
        
        # 重塑为[num_trajs, num_steps*channels]以便于处理所有坐标
        x_flat = x.reshape(num_trajs, -1)  # [num_trajs, num_steps*channels]
        
        if self.pos_encode_style == 'transformer':
            # Transformer风格编码: 使用10000^(2πj/L)作为频率除数
            freqs = 2.0 * np.pi * torch.arange(L, device=device) / L
            inv_div_terms = 1.0 / (10000.0 ** freqs)  # [L]
            
            # 扩展维度以便广播
            x_flat = x_flat.unsqueeze(-1)  # [num_trajs, num_steps*channels, 1]
            inv_div_terms = inv_div_terms.reshape(1, 1, L)  # [1, 1, L]
            
            # 计算 pos/10000^(2πj/L)
            scaled_pos = x_flat * inv_div_terms  # [num_trajs, num_steps*channels, L]
            
        else:  # 'nerf'风格
            # NeRF风格编码: 使用2^j * π作为频率项
            freqs = 2.0 ** torch.arange(L, device=device, dtype=dtype) * np.pi  # [L]
            
            # 扩展维度以便广播
            x_flat = x_flat.unsqueeze(-1)  # [num_trajs, num_steps*channels, 1]
            freqs = freqs.reshape(1, 1, L)  # [1, 1, L]
            
            # 计算 pos * 2^j * π
            scaled_pos = x_flat * freqs  # [num_trajs, num_steps*channels, L]
        
        # 应用sin和cos函数
        sin_encodings = torch.sin(scaled_pos)  # [num_trajs, num_steps*channels, L]
        cos_encodings = torch.cos(scaled_pos)  # [num_trajs, num_steps*channels, L]
        
        # 创建交替排列的sin和cos编码
        # 先准备合并后的形状：[num_trajs, num_steps*channels, L, 2]
        encodings = torch.stack([sin_encodings, cos_encodings], dim=-1)
        
        # 重塑为[num_trajs, num_steps*channels, L*2]，使sin和cos交替排列
        encodings = encodings.reshape(num_trajs, num_steps * channels, L * 2)
        
        # 最终展平为 [num_trajs, num_steps*channels*2*L]
        result = encodings.reshape(num_trajs, -1)
        
        return result

    def _get_cluster_centers_feat(self, batch_size: int):
        """
        获取聚类中心的特征，并扩展到批量大小。
        """
        device = next(self.parameters()).device
        # 获取轨迹数据
        traj_data = self.cluster_centers.to(device)  # [num_traj, num_steps, 3]
        
        if self.use_positional_encoding:
            # 应用位置编码 - traj_data是[num_traj, num_steps, 3]
            encoded_traj = self.positional_encoding(traj_data)  # [num_traj, encoded_dim]
            # 扩展batch维度
            init_traj = encoded_traj.unsqueeze(0).repeat(batch_size, 1, 1)  # [batch_size, num_traj, encoded_dim]
        else:
            # 原来的处理方式：直接展平
            init_traj = traj_data.reshape(self.num_trajs, -1).to(device)  # [num_traj, D]
            init_traj = init_traj.unsqueeze(0).repeat(batch_size, 1, 1)  # [batch_size, num_traj, D]

        # 特征提取
        cluster_centers_feat = self.mlp_planning_vb(init_traj)  # [batch_size, num_traj, hidden_dim]
        # 用Transformer编码
        cluster_centers_feat = self.cluster_encoder(cluster_centers_feat)  # [batch_size, num_traj, hidden_dim]
        return cluster_centers_feat, self.num_trajs

    def forward(self, features: Dict[str, torch.Tensor], targets=None) -> Dict[str, torch.Tensor]:
        """Torch module forward pass."""

        camera_feature: torch.Tensor = features["camera_feature"]
        lidar_feature: torch.Tensor = features["lidar_feature"]
        status_feature: torch.Tensor = features["status_feature"]  # [batch_size, 8]

        batch_size = status_feature.shape[0]

        bev_feature_upscale, bev_feature, _ = self._backbone(camera_feature, lidar_feature)

        bev_feature = self._bev_downscale(bev_feature).flatten(-2, -1)  # [batch_size, hidden_dim, H*W]
        bev_feature = bev_feature.permute(0, 2, 1)  # [batch_size, H*W, hidden_dim]

        status_encoding = self._status_encoding(status_feature)  # [batch_size, hidden_dim]

        # 获取聚类中心特征
        cluster_centers_feat, num_traj = self._get_cluster_centers_feat(batch_size)  # [batch_size, num_traj, hidden_dim]
        # 重复状态编码以匹配轨迹数量
        status_expanded = status_encoding.unsqueeze(1).repeat(1, num_traj, 1)  # [batch_size, num_traj, hidden_dim]
        # 连接状态和轨迹特征
        combined_feat = torch.cat([status_expanded, cluster_centers_feat], dim=-1)  # [batch_size, num_traj, hidden_dim*2]
        combined_status_feat = self.encode_ego_feat_mlp(combined_feat)  # [batch_size, num_traj, hidden_dim]
        
        keyval = bev_feature  # [batch_size, H*W, hidden_dim]
        keyval += self._keyval_embedding.weight[None, ...]  # [batch_size, H*W, hidden_dim]

        # 使用两个独立的embedding
        traj_query = self._traj_query_embedding.weight[None, ...].repeat(batch_size, 1, 1)  # [batch_size, num_trajs, hidden_dim]
        traj_query = traj_query + combined_status_feat  # [batch_size, num_trajs, hidden_dim]

        agent_query = self._agent_query_embedding.weight[None, ...].repeat(batch_size, 1, 1)  # [batch_size, num_bounding_boxes, hidden_dim]

        # 合并轨迹和agent的query
        query = torch.cat([agent_query, traj_query], dim=1)  # [batch_size, num_traj+num_bounding_boxes, hidden_dim]
        query_out = self._tf_decoder(query, keyval)  # [batch_size, num_traj+num_bounding_boxes, hidden_dim]

        bev_semantic_map = self._bev_semantic_head(bev_feature_upscale)  # [batch_size, num_bev_classes, H//2, W]
        agents_query, trajectory_query = query_out.split(self._query_splits, dim=1)  # [batch_size, num_bounding_boxes, hidden_dim] , [batch_size, num_trajs, hidden_dim]

        output: Dict[str, torch.Tensor] = {"bev_semantic_map": bev_semantic_map}

        # 对轨迹query进行平均池化，无论哪种头都可能需要
        avg_trajectory = torch.mean(trajectory_query, dim=1)  # [batch_size, hidden_dim]
        
        # 如果使用intention头，添加intention预测，与anchor head独立
        if self._config.use_intention_head:
            # 将avg_trajectory和status_encoding拼接起来作为intention head的输入
            combined_features = torch.cat([avg_trajectory, status_encoding], dim=1)  # [batch_size, hidden_dim*2]
            intention_output = self.intention_head(combined_features)  # [batch_size, 5]
            output.update({
                "intention_output": intention_output,
            })

        if self._config.use_metric_score:
            metric_scores = [metric_score_head(trajectory_query) for metric_score_head in self.metric_score_heads] # [batch_size, num_traj, 1] x 5
            metric_scores = torch.cat(metric_scores, dim=-1).permute(0, 2, 1).sigmoid()  # [batch_size, 5, num_traj]
            output.update({"metric_scores": metric_scores})

        if self._config.use_anchor_head:
            # 使用anchor头计算基于anchor的分数
            policy_output = self.policy_head(trajectory_query)  # [batch_size, num_traj, 1]
            policy_output = policy_output.squeeze(-1)  # [batch_size, num_traj]
            
            # 将anchor相关信息添加到输出中
            output.update({
                "cluster_centers": self.cluster_centers,
                "policy_output": policy_output,
            })
        else:
            # 不使用anchor头，直接通过MLP预测轨迹
            trajectory_pred = self.traj_mlp(avg_trajectory)  # [batch_size, num_poses*3]
            
            # 将轨迹预测添加到输出
            output.update({
                "trajectory": trajectory_pred.reshape(batch_size, -1, StateSE2Index.size())
            })

        agents = self._agent_head(agents_query)
        output.update(agents)

        return output


class AgentHead(nn.Module):
    """Bounding box prediction head."""

    def __init__(
            self,
            num_agents: int,
            d_ffn: int,
            d_model: int,
    ):
        """
        Initializes prediction head.
        :param num_agents: maximum number of agents to predict
        :param d_ffn: dimensionality of feed-forward network
        :param d_model: input dimensionality
        """
        super(AgentHead, self).__init__()

        self._num_objects = num_agents
        self._d_model = d_model
        self._d_ffn = d_ffn

        self._mlp_states = nn.Sequential(
            nn.Linear(self._d_model, self._d_ffn),
            nn.ReLU(),
            nn.Linear(self._d_ffn, BoundingBox2DIndex.size()),
        )

        self._mlp_label = nn.Sequential(
            nn.Linear(self._d_model, 1),
        )

    def forward(self, agent_queries) -> Dict[str, torch.Tensor]:
        """Torch module forward pass."""

        agent_states = self._mlp_states(agent_queries)  # [batch_size, num_bounding_boxes, BoundingBox2DIndex.size()]
        agent_states[..., BoundingBox2DIndex.POINT] = agent_states[..., BoundingBox2DIndex.POINT].tanh() * 32
        agent_states[..., BoundingBox2DIndex.HEADING] = agent_states[..., BoundingBox2DIndex.HEADING].tanh() * np.pi

        agent_labels = self._mlp_label(agent_queries).squeeze(dim=-1)  # [batch_size, num_bounding_boxes]

        return {"agent_states": agent_states, "agent_labels": agent_labels}
