from typing import Dict, List

from scipy.optimize import linear_sum_assignment

import torch
import torch.nn.functional as F

from navsim.agents.transfuser.policy_transfuser_config import PolicyTransfuserConfig
from navsim.agents.transfuser.transfuser_features import BoundingBox2DIndex

import torch.nn as nn
import matplotlib.pyplot as plt
import os # Import os for directory check


def transfuser_loss(
        targets: Dict[str, torch.Tensor], predictions: Dict[str, torch.Tensor], config: PolicyTransfuserConfig,
        epoch=None, weight=None
):
    """
    Helper function calculating complete loss of Transfuser
    :param targets: dictionary of name tensor pairings
    :param predictions: dictionary of name tensor pairings
    :param config: global Transfuser config
    :return: combined loss value
    """

    agent_class_loss, agent_box_loss = _agent_loss(targets, predictions, config)
    bev_semantic_loss = F.cross_entropy(predictions["bev_semantic_map"], targets["bev_semantic_map"].long())

    if config.use_policy_score:
        # 使用policy模式
        policy_score_loss = compute_policy_score_loss(targets, predictions["policy_output"], predictions, config)

        if config.use_metric_score:
            metric_score_loss = compute_metric_score_loss(targets, predictions["metric_scores"])

        # 判断是否添加DPO loss
        if config.use_dpo and epoch >= config.use_dpo_epoch:
            # dpo_loss = compute_dpo_loss(targets, predictions["policy_output"], predictions, config)
            dpo_loss = compute_imitation_based_rejected_dpo_loss(targets, predictions["policy_output"], predictions, config)

            dpo_ref_model_loss = compute_dpo_ref_model_loss(targets, predictions["policy_output"], predictions, config)

            dpo_weight = config.dpo_weight
            dpo_ref_model_weight = config.dpo_ref_model_weight

            if epoch == config.use_dpo_epoch:
                dpo_weight *= 0.01
            elif epoch == config.use_dpo_epoch + 1:
                dpo_weight *= 0.1
            elif epoch == config.use_dpo_epoch + 2:
                dpo_weight *= 0.5

            loss_dict = {
                "policy_score_loss": policy_score_loss,
                "dpo_loss": dpo_loss,
                "dpo_ref_model_loss": dpo_ref_model_loss,
                "metric_score_loss": metric_score_loss,
                "agent_class_loss": agent_class_loss,
                "agent_box_loss": agent_box_loss,
                "bev_semantic_loss": bev_semantic_loss,
            }

            loss = (
                    config.dpo_trajectory_weight * policy_score_loss
                    + dpo_weight * dpo_loss
                    + dpo_ref_model_weight * dpo_ref_model_loss
                    + config.metric_score_weight * metric_score_loss
                    + config.agent_class_weight * agent_class_loss
                    + config.agent_box_weight * agent_box_loss
                    + config.bev_semantic_weight * bev_semantic_loss
            )

        else:
            if config.use_metric_score:
                # 原来的policy loss
                loss_dict = {
                    "policy_score_loss": policy_score_loss,
                    "metric_score_loss": metric_score_loss,
                    "agent_class_loss": agent_class_loss,
                    "agent_box_loss": agent_box_loss,
                    "bev_semantic_loss": bev_semantic_loss,
                }

                loss = (
                        config.trajectory_weight * policy_score_loss
                        + config.metric_score_weight * metric_score_loss
                        + config.agent_class_weight * agent_class_loss
                        + config.agent_box_weight * agent_box_loss
                        + config.bev_semantic_weight * bev_semantic_loss
                )
            else:
                # 原来的policy loss
                loss_dict = {
                    "policy_score_loss": policy_score_loss,
                    "agent_class_loss": agent_class_loss,
                    "agent_box_loss": agent_box_loss,
                    "bev_semantic_loss": bev_semantic_loss,
                }

                loss = (
                        config.trajectory_weight * policy_score_loss
                        + config.agent_class_weight * agent_class_loss
                        + config.agent_box_weight * agent_box_loss
                        + config.bev_semantic_weight * bev_semantic_loss
                )

    elif config.use_metric_score:
        # 使用原有的metric_score模式
        im_score_loss = compute_im_score_loss(targets, predictions["im_scores"], predictions["cluster_centers"])
        metric_score_loss = compute_metric_score_loss(targets, predictions["metric_scores"])

        # 计算intention损失
        intention_loss = compute_intention_loss(targets, predictions, config)

        loss_dict = {
            "im_score_loss": im_score_loss,
            "metric_score_loss": metric_score_loss,
            "agent_class_loss": agent_class_loss,
            "agent_box_loss": agent_box_loss,
            "bev_semantic_loss": bev_semantic_loss,
        }
        loss = (
                config.trajectory_weight * im_score_loss
                + config.metric_score_weight * metric_score_loss
                + config.agent_class_weight * agent_class_loss
                + config.agent_box_weight * agent_box_loss
                + config.bev_semantic_weight * bev_semantic_loss
        )
    else:
        if config.use_anchor_head:
            # 原有的基础模式
            im_score_loss = compute_im_score_loss(targets, predictions["im_scores"], predictions["cluster_centers"])

            loss_dict = {
                "im_score_loss": im_score_loss,
                "agent_class_loss": agent_class_loss,
                "agent_box_loss": agent_box_loss,
                "bev_semantic_loss": bev_semantic_loss,
            }
            loss = (
                    config.trajectory_weight * im_score_loss
                    + config.agent_class_weight * agent_class_loss
                    + config.agent_box_weight * agent_box_loss
                    + config.bev_semantic_weight * bev_semantic_loss
            )
        else:
            epsilon = 1e-6

            # 获取GT指标分数
            target_metrics = targets['metric_scores'][:, -1]  # 最后一帧，形状为[batch_size, 5, num_trajs]
            S_NC, S_DAC, S_EP, S_TTC, S_COMFORT = target_metrics.split(1, dim=1)  # [batch_size, 1, num_trajs]
            S_NC = S_NC.squeeze(1)  # [batch_size, num_trajs]
            S_DAC = S_DAC.squeeze(1)  # [batch_size, num_trajs]
            S_EP = S_EP.squeeze(1)  # [batch_size, num_trajs]
            S_TTC = S_TTC.squeeze(1)  # [batch_size, num_trajs]
            S_COMFORT = S_COMFORT.squeeze(1)  # [batch_size, num_trajs]

            # 计算trajectory的分数，与compute_im_score_loss中类似
            Bz = targets["trajectory"].shape[0]
            # 获取目标轨迹
            target_trajectory = targets["trajectory"]
            target_trajectory = target_trajectory.reshape(Bz, -1).unsqueeze(1).float()

            # 计算预定义轨迹与目标轨迹之间的L2距离
            cluster_centers = predictions["cluster_centers"]
            num_trajs = cluster_centers.shape[0]
            cluster_centers = cluster_centers.reshape(num_trajs, -1).unsqueeze(0).repeat(Bz, 1, 1).to(target_trajectory.device)
            l2_distances = torch.cdist(cluster_centers, target_trajectory, p=2)  # 形状: [batch_size, 256]
            l2_distances = l2_distances.squeeze(-1)

            # 对L2距离应用softmax得到评分目标
            score_targets = torch.softmax(-l2_distances, dim=-1)  # 形状: [batch_size, 256]

            # 计算目标分数，使用配置中的权重
            w = config.reward_weight

            # 我们需要确保分数在数值上稳定，所以添加一个小值
            S_NC = S_NC.clamp(epsilon, 1.0)
            S_DAC = S_DAC.clamp(epsilon, 1.0)
            S_EP = S_EP.clamp(epsilon, 1.0)
            S_TTC = S_TTC.clamp(epsilon, 1.0)
            S_COMFORT = S_COMFORT.clamp(epsilon, 1.0)

            # 计算与agent.py中类似的final_scores
            gt_final_scores = (
                    w[0] * torch.log(score_targets) +
                    w[1] * torch.log(S_NC) +
                    w[2] * torch.log(S_DAC) +
                    w[3] * torch.log(5 * S_TTC + 2 * S_COMFORT + 5 * S_EP)
            )  # [batch_size, num_trajs]

            softmax_temperature = config.softmax_temperature

            # 使用softmax将分数转换为概率分布（带有温度参数）
            gt_final_probs = torch.softmax(gt_final_scores / softmax_temperature, dim=-1)
            best_trajectory_idx = torch.argmax(gt_final_probs, dim=-1)  # [batch_size]
            best_trajectory = predictions["cluster_centers"][best_trajectory_idx]

            trajectory_loss = F.l1_loss(predictions["trajectory"], best_trajectory)

            # 计算intention损失
            intention_loss = compute_intention_loss(targets, predictions, config)

            agent_class_loss, agent_box_loss = _agent_loss(targets, predictions, config)
            bev_semantic_loss = F.cross_entropy(predictions["bev_semantic_map"], targets["bev_semantic_map"].long())
            loss_dict = {
                "trajectory_loss": trajectory_loss,
                "intention_loss": intention_loss,
                "agent_class_loss": agent_class_loss,
                "agent_box_loss": agent_box_loss,
                "bev_semantic_loss": bev_semantic_loss,
            }
            loss = (
                    config.trajectory_weight * trajectory_loss
                    + intention_loss
                    + config.agent_class_weight * agent_class_loss
                    + config.agent_box_weight * agent_box_loss
                    + config.bev_semantic_weight * bev_semantic_loss
            )
    return loss, loss_dict


def compute_im_score_loss(
        targets: Dict[str, torch.Tensor],
        prediction_scores,
        cluster_centers,
) -> torch.Tensor:
    Bz = targets["trajectory"].shape[0]
    # Get target trajectory
    target_trajectory = targets["trajectory"]
    target_trajectory = target_trajectory.reshape(Bz, -1).unsqueeze(1).float()

    # Calculate L2 distance between each of the 256 predefined trajectories and the target trajectory
    num_trajs = cluster_centers.shape[0]
    cluster_centers = cluster_centers.reshape(num_trajs, -1).unsqueeze(0).repeat(Bz, 1, 1).to(target_trajectory.device)
    l2_distances = torch.cdist(cluster_centers, target_trajectory, p=2)  # Shape: [batch_size, 256]
    l2_distances = l2_distances.squeeze(-1)

    # Apply softmax to L2 distances to get score targets
    score_targets = torch.softmax(-l2_distances, dim=-1)  # Shape: [batch_size, 256]

    # Compute loss using cross-entropy
    prediction_scores = prediction_scores.squeeze(-1).clamp(1e-6, 1 - 1e-6)
    im_score_loss = -torch.sum(score_targets * prediction_scores.log()) / Bz

    return im_score_loss


def compute_metric_score_loss(
        targets: Dict[str, torch.Tensor],
        predicted_scores: torch.Tensor,
) -> torch.Tensor:
    epsilon = 1e-6
    # Load precomputed target scores
    target_scores = targets['metric_scores'][:, -1]  # the last frame, shape: [batch_size, 5, 4096]

    # Compute loss using binary cross-entropy # 5 is the number of metrics
    metric_score_loss = -torch.mean(target_scores * (predicted_scores + epsilon).log() + (1 - target_scores) * (
                1 - predicted_scores + epsilon).log()) * 5

    return metric_score_loss


def compute_intention_loss(
        targets: Dict[str, torch.Tensor],
        predictions: Dict[str, torch.Tensor],
        config: PolicyTransfuserConfig,
) -> torch.Tensor:
    """
    计算方向意图预测的损失

    :param targets: 包含轨迹数据的字典
    :param predictions: 包含模型预测的字典
    :param config: 全局配置
    :return: 方向意图预测损失
    """
    # 如果没有intention_output预测，返回0损失
    if "intention_output" not in predictions:
        return torch.tensor(0.0, device=next(iter(predictions.values())).device)

    # 获取人类轨迹
    human_trajectory = targets["trajectory"]  # 形状: [batch_size, num_steps, 3]

    # 提取yaw值 (第3列)
    yaw_values = human_trajectory[:, :, 2]  # 形状: [batch_size, num_steps]

    # 计算平均yaw值
    avg_yaw = torch.mean(yaw_values, dim=1)  # 形状: [batch_size]

    # 直接根据平均yaw值确定类别索引
    # 0: "sharp_left", 1: "slight_left", 2: "straight", 3: "slight_right", 4: "sharp_right"
    intention_labels = torch.zeros_like(avg_yaw, dtype=torch.long)

    # 使用整数标量而非标量张量，PyTorch会自动处理广播
    intention_labels = torch.where(avg_yaw > 0.5, 0, intention_labels)  # sharp_left
    intention_labels = torch.where((avg_yaw > 0.1) & (avg_yaw <= 0.5), 1, intention_labels)  # slight_left
    intention_labels = torch.where((avg_yaw >= -0.1) & (avg_yaw <= 0.1), 2, intention_labels)  # straight
    intention_labels = torch.where((avg_yaw >= -0.5) & (avg_yaw < -0.1), 3, intention_labels)  # slight_right
    intention_labels = torch.where(avg_yaw < -0.5, 4, intention_labels)  # sharp_right

    # 计算交叉熵损失
    intention_output = predictions["intention_output"]
    intention_loss = F.cross_entropy(intention_output, intention_labels)

    # 如果配置中有intention_weight，使用它；否则使用默认值
    intention_weight = getattr(config, 'intention_weight', 1.0)
    return intention_weight * intention_loss


def compute_policy_score_loss(
        targets: Dict[str, torch.Tensor],
        policy_output: torch.Tensor,
        predictions: Dict[str, torch.Tensor],
        config: PolicyTransfuserConfig,
) -> torch.Tensor:
    """
    计算policy输出与目标之间的KL散度损失

    :param targets: 包含GT metrics的字典
    :param policy_output: 模型预测的policy输出，形状为[batch_size, num_trajs]
    :param predictions: 包含模型预测的字典
    :param config: 全局配置
    :return: KL散度损失
    """
    epsilon = 1e-6

    # 获取GT指标分数
    target_metrics = targets['metric_scores'][:, -1]  # 最后一帧，形状为[batch_size, 5, num_trajs]
    S_NC, S_DAC, S_EP, S_TTC, S_COMFORT = target_metrics.split(1, dim=1)  # [batch_size, 1, num_trajs]
    S_NC = S_NC.squeeze(1)  # [batch_size, num_trajs]
    S_DAC = S_DAC.squeeze(1)  # [batch_size, num_trajs]
    S_EP = S_EP.squeeze(1)  # [batch_size, num_trajs]
    S_TTC = S_TTC.squeeze(1)  # [batch_size, num_trajs]
    S_COMFORT = S_COMFORT.squeeze(1)  # [batch_size, num_trajs]

    # 计算trajectory的分数，与compute_im_score_loss中类似
    Bz = targets["trajectory"].shape[0]
    # 获取目标轨迹
    target_trajectory = targets["trajectory"]
    target_trajectory = target_trajectory.reshape(Bz, -1).unsqueeze(1).float()

    # 计算预定义轨迹与目标轨迹之间的L2距离
    cluster_centers = predictions["cluster_centers"]
    num_trajs = cluster_centers.shape[0]
    cluster_centers = cluster_centers.reshape(num_trajs, -1).unsqueeze(0).repeat(Bz, 1, 1).to(target_trajectory.device)
    l2_distances = torch.cdist(cluster_centers, target_trajectory, p=2)  # 形状: [batch_size, 256]
    l2_distances = l2_distances.squeeze(-1)

    # 对L2距离应用softmax得到评分目标
    score_targets = torch.softmax(-l2_distances, dim=-1)  # 形状: [batch_size, 256]

    # 计算目标分数，使用配置中的权重
    w = config.reward_weight

    # 我们需要确保分数在数值上稳定，所以添加一个小值
    S_NC = S_NC.clamp(epsilon, 1.0)
    S_DAC = S_DAC.clamp(epsilon, 1.0)
    S_EP = S_EP.clamp(epsilon, 1.0)
    S_TTC = S_TTC.clamp(epsilon, 1.0)
    S_COMFORT = S_COMFORT.clamp(epsilon, 1.0)

    # 计算与agent.py中类似的final_scores
    if w[0] == 0.0:
        gt_final_scores = (
                w[1] * torch.log(S_NC) +
                w[2] * torch.log(S_DAC) +
                w[3] * torch.log(5 * S_TTC + 2 * S_COMFORT + 5 * S_EP)
        )  # [batch_size, num_trajs]
    else:
        gt_final_scores = (
                w[0] * torch.log(score_targets) +
                w[1] * torch.log(S_NC) +
                w[2] * torch.log(S_DAC) +
                w[3] * torch.log(5 * S_TTC + 2 * S_COMFORT + 5 * S_EP)
        )  # [batch_size, num_trajs]

    use_KL = True

    if use_KL:
        softmax_temperature = config.softmax_temperature
        # 使用softmax将分数转换为概率分布（带有温度参数）
        gt_final_probs = torch.softmax(gt_final_scores / softmax_temperature, dim=-1)
        # 对预测的policy_output应用softmax
        pred_probs = torch.softmax(policy_output, dim=-1)
        # 计算KL散度
        use_both_KL = False
        use_forward_kl = True
        if use_both_KL:
            kl_loss_1 = torch.sum(gt_final_probs * (torch.log(gt_final_probs + epsilon) - torch.log(pred_probs + epsilon)), dim=-1)
            kl_loss_2 = torch.sum(pred_probs * (torch.log(pred_probs + epsilon) - torch.log(gt_final_probs + epsilon)),dim=-1)
            kl_loss = (kl_loss_1 + kl_loss_2)/2
        else:
            if use_forward_kl:
                # True 表示 forward KL (P∥Q)   KL(P∥Q) = Σ P * (log P - log Q)
                kl_loss = torch.sum(gt_final_probs * (torch.log(gt_final_probs + epsilon) - torch.log(pred_probs + epsilon)), dim=-1)
            else:
                # False 表示 reverse KL (Q∥P)  KL(Q∥P) = Σ Q * (log Q - log P)
                kl_loss = torch.sum(pred_probs * (torch.log(pred_probs + epsilon) - torch.log(gt_final_probs + epsilon)), dim=-1)
        # 返回平均损失
        return kl_loss.mean()
    else:
        softmax_temperature = config.softmax_temperature
        # 使用softmax将分数转换为概率分布（带有温度参数）
        gt_final_probs = torch.softmax(gt_final_scores / softmax_temperature, dim=-1)
        # 对预测的policy_output应用softmax
        pred_probs = torch.softmax(policy_output, dim=-1)
        # 计算MSE
        MSE_loss = F.mse_loss(gt_final_probs, pred_probs) * 1e7
        # 返回平均损失
        return MSE_loss


def compute_dpo_loss(
        targets: Dict[str, torch.Tensor],
        policy_output: torch.Tensor,
        predictions: Dict[str, torch.Tensor],
        config: PolicyTransfuserConfig,
) -> torch.Tensor:
    """
    计算iterative DPO (Direct Preference Optimization) 损失

    :param targets: 包含GT metrics的字典
    :param policy_output: 模型预测的policy输出，形状为[batch_size, num_trajs]
    :param predictions: 包含模型预测的字典
    :param config: 全局配置
    :return: DPO损失
    """
    batch_size = policy_output.shape[0]
    num_trajs = policy_output.shape[1]
    device = policy_output.device
    epsilon = 1e-6

    # 为每个样本获取metric scores
    target_metrics = targets['metric_scores'][:, -1]  # 最后一帧，形状为[batch_size, 5, num_trajs]
    S_NC, S_DAC, S_EP, S_TTC, S_COMFORT = target_metrics.split(1, dim=1)  # [batch_size, 1, num_trajs]
    S_NC = S_NC.squeeze(1).clamp(epsilon, 1.0)  # [batch_size, num_trajs]
    S_DAC = S_DAC.squeeze(1).clamp(epsilon, 1.0)  # [batch_size, num_trajs]
    S_EP = S_EP.squeeze(1).clamp(epsilon, 1.0)  # [batch_size, num_trajs]
    S_TTC = S_TTC.squeeze(1).clamp(epsilon, 1.0)  # [batch_size, num_trajs]
    S_COMFORT = S_COMFORT.squeeze(1).clamp(epsilon, 1.0)  # [batch_size, num_trajs]

    # 计算PDMS (Preference Discriminative Metric Score)
    combined_term_pdms = (5 * S_EP + 5 * S_TTC + 2 * S_COMFORT) / 12.0
    PDMS = S_NC * S_DAC * combined_term_pdms  # [batch_size, num_trajs]

    # 计算trajectory的分数，与compute_policy_score_loss中类似
    Bz = targets["trajectory"].shape[0]
    # 获取目标轨迹
    target_trajectory = targets["trajectory"]
    target_trajectory = target_trajectory.reshape(Bz, -1).unsqueeze(1).float()

    # 计算预定义轨迹与目标轨迹之间的L2距离
    cluster_centers = predictions["cluster_centers"]
    num_trajs = cluster_centers.shape[0]
    cluster_centers = cluster_centers.reshape(num_trajs, -1).unsqueeze(0).repeat(Bz, 1, 1).to(target_trajectory.device)
    l2_distances = torch.cdist(cluster_centers, target_trajectory, p=2)  # 形状: [batch_size, 256]
    l2_distances = l2_distances.squeeze(-1)

    # 对L2距离应用softmax得到评分目标 (IM score)
    score_targets = torch.softmax(-l2_distances, dim=-1)  # 形状: [batch_size, 256]

    # 计算目标分数，使用配置中的权重
    w = config.reward_weight

    # 计算gt_final_scores (Hybrid Score)
    combined_term = 5 * S_TTC + 2 * S_COMFORT + 5 * S_EP
    gt_final_scores = (
            w[0] * torch.log(score_targets.clamp(min=epsilon)) +
            w[1] * torch.log(S_NC) +
            w[2] * torch.log(S_DAC) +
            w[3] * torch.log(combined_term.clamp(min=epsilon))
    )  # [batch_size, num_trajs]

    # 对预测的policy_output进行softmax获取概率分布
    policy_probs = torch.softmax(policy_output, dim=-1)  # [batch_size, num_trajs]

    # 根据policy概率采样K个轨迹
    K = config.dpo_sample_k
    K = min(K, num_trajs)  # 确保K不超过可用轨迹数

    # 使用batched采样
    batch_indices = torch.arange(batch_size, device=device).view(-1, 1).expand(-1, K)  # [batch_size, K]
    sampled_indices = torch.multinomial(policy_probs, num_samples=K, replacement=False)  # [batch_size, K]

    # 获取采样轨迹的各种分数
    # 使用高级索引直接获取所有批次的采样轨迹分数
    sampled_pdms = PDMS[batch_indices, sampled_indices]  # [batch_size, K]
    sampled_im_scores = score_targets[batch_indices, sampled_indices]  # [batch_size, K]
    sampled_hybrid_scores = gt_final_scores[batch_indices, sampled_indices]  # [batch_size, K]

    # 正样本: 选择Hybrid Score最高的
    max_hybrid_vals, max_hybrid_indices = torch.max(sampled_hybrid_scores, dim=1)  # [batch_size]
    # 获取win轨迹在原始轨迹集中的索引
    win_idx = torch.gather(sampled_indices, 1, max_hybrid_indices.unsqueeze(1)).squeeze(1)  # [batch_size]

    # 负样本: 先筛选PDMS < 0.3的，然后选择IM score最高的
    unsafe_mask = sampled_pdms < 0.3  # [batch_size, K]

    # 将不符合条件的IM分数设为一个很小的值
    masked_im_scores = torch.where(unsafe_mask, sampled_im_scores, torch.tensor(-1e9, device=device))

    # 标记至少有一个不安全轨迹的批次样本
    valid_mask = unsafe_mask.any(dim=1)  # [batch_size]

    # 在不安全轨迹中找到IM score最高的
    max_unsafe_im_vals, max_unsafe_im_indices = torch.max(masked_im_scores, dim=1)  # [batch_size]

    # 获取lose轨迹在原始轨迹集中的索引
    lose_idx = torch.gather(sampled_indices, 1, max_unsafe_im_indices.unsqueeze(1)).squeeze(1)  # [batch_size]

    # 如果没有有效样本，直接返回0
    if valid_mask.sum() == 0:
        return torch.zeros(1, device=device)[0]

    # 检查是否使用参考模型进行DPO计算
    if config.use_ref_model:
        # 使用参考模型的DPO loss
        # 计算参考模型的输出概率（使用gt_final_scores的概率）
        softmax_temperature = 1.0 # config.softmax_temperature
        ref_model_probs = torch.softmax(gt_final_scores / softmax_temperature, dim=-1)
        
        # 计算参考模型对win和lose轨迹的log概率
        ref_log_probs = torch.log(ref_model_probs)  # [batch_size, num_trajs]
        ref_log_win = ref_log_probs.gather(1, win_idx.unsqueeze(1)).squeeze(1)  # [batch_size]
        ref_log_lose = ref_log_probs.gather(1, lose_idx.unsqueeze(1)).squeeze(1).clamp(-8, 0)   # [batch_size]
        
        # 计算模型输出的log概率
        log_pi = F.log_softmax(policy_output, dim=-1)  # [batch_size, num_trajs]
        log_win = log_pi.gather(1, win_idx.unsqueeze(1)).squeeze(1)  # [batch_size]
        log_lose = log_pi.gather(1, lose_idx.unsqueeze(1)).squeeze(1).clamp(-8, 0)   # [batch_size]
        
        # 计算DPO loss
        beta = config.dpo_beta
        gamma = config.dpo_gamma
        
        # 计算模型与参考模型之间的差异
        log_win_diff = log_win - ref_log_win
        log_lose_diff = log_lose - ref_log_lose
        
        # Δ = β [ (logπ(w) - logπref(w)) - (logπ(l) - logπref(l)) ] - γ
        delta = beta * (log_win_diff - log_lose_diff) - gamma  # [batch_size]
        dpo_loss = -F.logsigmoid(delta)  # [batch_size]
        
        # 只计算有效样本的损失
        dpo_loss = (dpo_loss * valid_mask).sum() / valid_mask.sum().clamp(min=1)
    else:
        # 使用原始的DPO loss
        # 直接使用 logπ (log_softmax)
        log_pi = F.log_softmax(policy_output, dim=-1)  # [batch_size, num_trajs]
        log_win = log_pi.gather(1, win_idx.unsqueeze(1)).squeeze(1) # [batch_size]
        log_lose = log_pi.gather(1, lose_idx.unsqueeze(1)).squeeze(1).clamp(-8, 0)   # [batch_size]
        
        # γ‑加权 DPO
        beta = config.dpo_beta
        gamma = config.dpo_gamma
        
        # Δ = β ( logπ⁺ − logπ⁻  - γ)
        delta = beta * (log_win - log_lose) - gamma  # [batch_size]
        dpo_loss = -F.logsigmoid(delta)  # [batch_size]
        
        # 只计算有效样本的损失
        dpo_loss = (dpo_loss * valid_mask).sum() / valid_mask.sum().clamp(min=1)
    
    # 打印样本信息
    if getattr(config, "print_dpo_samples", False):
        # 获取更多信息用于打印
        # 获取原始轨迹的yaw信息
        trajectories = targets["trajectory"]  # 形状: [batch_size, num_steps, 3]

        # 为win和lose轨迹计算agent分数（policy_output的原始分数）
        agent_scores = policy_output  # [batch_size, num_trajs]

        # 计算agent分数的排名
        agent_scores_sorted, agent_scores_indices = torch.sort(agent_scores, dim=1, descending=True)
        # 创建指定数据类型的tensor，确保与indices类型匹配
        agent_ranks = torch.zeros_like(agent_scores, dtype=torch.long)
        for b in range(batch_size):
            agent_ranks[b][agent_scores_indices[b]] = torch.arange(num_trajs, device=device)

        # IM分数的排名
        im_scores_sorted, im_scores_indices = torch.sort(score_targets, dim=1, descending=True)
        # 创建指定数据类型的tensor，确保与indices类型匹配
        im_ranks = torch.zeros_like(score_targets, dtype=torch.long)
        for b in range(batch_size):
            im_ranks[b][im_scores_indices[b]] = torch.arange(num_trajs, device=device)

        print("\n----- DPO样本信息 -----")
        for i, is_valid in enumerate(valid_mask):
            if is_valid:
                # 获取win轨迹信息
                win_traj_idx = win_idx[i].item()
                win_final_yaw = trajectories[i, -1, 2].item() # Note: Uses target trajectory yaw
                win_avg_yaw = trajectories[i, :, 2].mean().item() # Note: Uses target trajectory yaw
                win_pdms = PDMS[i, win_traj_idx].item()
                win_im_score = score_targets[i, win_traj_idx].item()
                win_im_rank = im_ranks[i, win_traj_idx].item() + 1
                win_agent_score = agent_scores[i, win_traj_idx].item()
                win_agent_rank = agent_ranks[i, win_traj_idx].item() + 1

                # 获取lose轨迹信息
                lose_traj_idx = lose_idx[i].item()
                lose_pdms = PDMS[i, lose_traj_idx].item()
                lose_im_score = score_targets[i, lose_traj_idx].item()
                lose_im_rank = im_ranks[i, lose_traj_idx].item() + 1
                lose_agent_score = agent_scores[i, lose_traj_idx].item()
                lose_agent_rank = agent_ranks[i, lose_traj_idx].item() + 1
                dpo_loss_per_sample_all = torch.zeros(batch_size, device=device)
                delta_all = torch.zeros(batch_size, device=device)
                ref_log_win_all = torch.zeros(batch_size, device=device) # Only used if use_ref_model is True
                ref_log_lose_all = torch.zeros(batch_size, device=device) # Only used if use_ref_model is True
                log_win_diff_all = torch.zeros(batch_size, device=device) # Only used if use_ref_model is True
                log_lose_diff_all = torch.zeros(batch_size, device=device) # Only used if use_ref_model is True

                if config.use_ref_model:
                    # 计算参考模型的输出概率
                    softmax_temperature = config.softmax_temperature
                    ref_model_probs = torch.softmax(gt_final_scores / softmax_temperature, dim=-1)
                    ref_log_probs = torch.log(ref_model_probs)
                    ref_log_win_all = ref_log_probs.gather(1, win_idx.unsqueeze(1)).squeeze(1)
                    ref_log_lose_all = ref_log_probs.gather(1, lose_idx.unsqueeze(1)).squeeze(1)

                    # 计算模型输出的log概率
                    log_pi = F.log_softmax(policy_output, dim=-1)
                    log_win_all_model = log_pi.gather(1, win_idx.unsqueeze(1)).squeeze(1)
                    log_lose_all_model = log_pi.gather(1, lose_idx.unsqueeze(1)).squeeze(1)

                    # 计算模型与参考模型之间的差异
                    log_win_diff_all = log_win_all_model - ref_log_win_all
                    log_lose_diff_all = log_lose_all_model - ref_log_lose_all

                    # Δ = β [ (logπ(w) - logπref(w)) - γ(logπ(l) - logπref(l)) ]
                    delta_all = beta * (log_win_diff_all - gamma * log_lose_diff_all)
                    dpo_loss_per_sample_all = -F.logsigmoid(delta_all)  # [batch_size]
                else:
                    # 使用原始的DPO loss
                    log_pi = F.log_softmax(policy_output, dim=-1)
                    log_win_all_model = log_pi.gather(1, win_idx.unsqueeze(1)).squeeze(1)
                    log_lose_all_model = log_pi.gather(1, lose_idx.unsqueeze(1)).squeeze(1)

                    # Δ = β ( logπ⁺ − γ·logπ⁻ )
                    delta_all = beta * (log_win_all_model - gamma * log_lose_all_model)
                    dpo_loss_per_sample_all = -F.logsigmoid(delta_all)  # [batch_size]

                # --- Calculate final average DPO loss ---
                # 只计算有效样本的损失
                dpo_loss = (dpo_loss_per_sample_all * valid_mask).sum() / valid_mask.sum().clamp(min=1)

                # 获取 DPO 计算相关值 (假设 delta_all, dpo_loss_per_sample_all 已在循环外计算)
                delta_val = delta_all[i].item()
                dpo_loss_val = dpo_loss_per_sample_all[i].item()

                print(f"样本{i + 1}:")
                print(f"  正样本: index={win_traj_idx}, "
                      f"PDMS={win_pdms:.6f}, IM分数={win_im_score:.6f}(第{win_im_rank}名), "
                      f"Agent分数={win_agent_score:.6f}(第{win_agent_rank}名)")
                print(f"  负样本: index={lose_traj_idx}, PDMS={lose_pdms:.6f}, "
                      f"IM分数={lose_im_score:.6f}(第{lose_im_rank}名), "
                      f"Agent分数={lose_agent_score:.6f}(第{lose_agent_rank}名)")

                if config.use_ref_model:
                    # 假设 ref_log_win_all, ref_log_lose_all 等已在循环外计算
                    ref_log_win_val = ref_log_win_all[i].item()
                    ref_log_lose_val = ref_log_lose_all[i].item()
                    log_win_model_val = log_win_all_model[i].item()
                    log_lose_model_val = log_lose_all_model[i].item()
                    log_win_diff_val = log_win_diff_all[i].item()
                    log_lose_diff_val = log_lose_diff_all[i].item()
                    print(f"  DPO(ref): ref_log_win={ref_log_win_val:.4f}, ref_log_lose={ref_log_lose_val:.4f}, "
                          f"log_win_model={log_win_model_val:.4f}, log_lose_model={log_lose_model_val:.4f}, "
                          f"log_win_diff={log_win_diff_val:.4f}, log_lose_diff={log_lose_diff_val:.4f}, "
                          f"delta={delta_val:.4f}, dpo_loss={dpo_loss_val:.4f}")
                else:
                    print(f"  DPO: delta={delta_val:.4f}, dpo_loss={dpo_loss_val:.4f}")
                print("-----")
        print("\n----- DPO样本信息结束 -----\n")

    return dpo_loss


def compute_dpo_ref_model_loss(
        targets: Dict[str, torch.Tensor],
        policy_output: torch.Tensor,
        predictions: Dict[str, torch.Tensor],
        config: PolicyTransfuserConfig,
) -> torch.Tensor:
    """
    计算policy输出与hybrid_score之间的reverse KL散度损失

    :param targets: 包含GT metrics的字典
    :param policy_output: 模型预测的policy输出，形状为[batch_size, num_trajs]
    :param predictions: 包含模型预测的字典
    :param config: 全局配置
    :return: reverse KL散度损失
    """
    epsilon = 1e-6

    # 获取GT指标分数
    target_metrics = targets['metric_scores'][:, -1]  # 最后一帧，形状为[batch_size, 5, num_trajs]
    S_NC, S_DAC, S_EP, S_TTC, S_COMFORT = target_metrics.split(1, dim=1)  # [batch_size, 1, num_trajs]
    S_NC = S_NC.squeeze(1).clamp(epsilon, 1.0)  # [batch_size, num_trajs]
    S_DAC = S_DAC.squeeze(1).clamp(epsilon, 1.0)  # [batch_size, num_trajs]
    S_EP = S_EP.squeeze(1).clamp(epsilon, 1.0)  # [batch_size, num_trajs]
    S_TTC = S_TTC.squeeze(1).clamp(epsilon, 1.0)  # [batch_size, num_trajs]
    S_COMFORT = S_COMFORT.squeeze(1).clamp(epsilon, 1.0)  # [batch_size, num_trajs]

    # 计算trajectory的分数，与compute_im_score_loss中类似
    Bz = targets["trajectory"].shape[0]
    # 获取目标轨迹
    target_trajectory = targets["trajectory"]
    target_trajectory = target_trajectory.reshape(Bz, -1).unsqueeze(1).float()

    # 计算预定义轨迹与目标轨迹之间的L2距离
    cluster_centers = predictions["cluster_centers"]
    num_trajs = cluster_centers.shape[0]
    cluster_centers = cluster_centers.reshape(num_trajs, -1).unsqueeze(0).repeat(Bz, 1, 1).to(target_trajectory.device)
    l2_distances = torch.cdist(cluster_centers, target_trajectory, p=2)  # 形状: [batch_size, 256]
    l2_distances = l2_distances.squeeze(-1)

    # 对L2距离应用softmax得到评分目标
    score_targets = torch.softmax(-l2_distances, dim=-1)  # 形状: [batch_size, 256]

    # 计算目标分数，使用配置中的权重
    w = config.reward_weight

    # 计算与agent.py中类似的final_scores (Hybrid Score)
    combined_term = 5 * S_TTC + 2 * S_COMFORT + 5 * S_EP
    gt_final_scores = (
            w[0] * torch.log(score_targets) +
            w[1] * torch.log(S_NC) +
            w[2] * torch.log(S_DAC) +
            w[3] * torch.log(combined_term)
    )  # [batch_size, num_trajs]

    softmax_temperature = config.softmax_temperature
    # 使用softmax将分数转换为概率分布（带有温度参数）
    gt_final_probs = torch.softmax(gt_final_scores / softmax_temperature, dim=-1)
    # 对预测的policy_output应用softmax
    pred_probs = torch.softmax(policy_output, dim=-1)

    # 计算reverse KL散度: KL(Q∥P) = Σ Q * (log Q - log P)
    # Q是模型的预测分布，P是目标分布
    kl_loss = torch.sum(pred_probs * (torch.log(pred_probs + epsilon) - torch.log(gt_final_probs + epsilon)), dim=-1)

    # 返回平均损失
    return kl_loss.mean()


def _agent_loss(
        targets: Dict[str, torch.Tensor], predictions: Dict[str, torch.Tensor], config: PolicyTransfuserConfig
):
    """
    Hungarian matching loss for agent detection
    :param targets: dictionary of name tensor pairings
    :param predictions: dictionary of name tensor pairings
    :param config: global Transfuser config
    :return: detection loss
    """

    gt_states, gt_valid = targets["agent_states"], targets["agent_labels"]
    pred_states, pred_logits = predictions["agent_states"], predictions["agent_labels"]

    if config.latent:
        rad_to_ego = torch.arctan2(
            gt_states[..., BoundingBox2DIndex.Y],
            gt_states[..., BoundingBox2DIndex.X],
        )

        in_latent_rad_thresh = torch.logical_and(
            -config.latent_rad_thresh <= rad_to_ego,
            rad_to_ego <= config.latent_rad_thresh,
        )
        gt_valid = torch.logical_and(in_latent_rad_thresh, gt_valid)

    # save constants
    batch_dim, num_instances = pred_states.shape[:2]
    num_gt_instances = gt_valid.sum()
    num_gt_instances = num_gt_instances if num_gt_instances > 0 else num_gt_instances + 1

    ce_cost = _get_ce_cost(gt_valid, pred_logits)
    l1_cost = _get_l1_cost(gt_states, pred_states, gt_valid)

    cost = config.agent_class_weight * ce_cost + config.agent_box_weight * l1_cost
    cost = cost.cpu()

    indices = [linear_sum_assignment(c) for i, c in enumerate(cost)]
    matching = [
        (torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64))
        for i, j in indices
    ]
    idx = _get_src_permutation_idx(matching)

    pred_states_idx = pred_states[idx]
    gt_states_idx = torch.cat([t[i] for t, (_, i) in zip(gt_states, indices)], dim=0)

    pred_valid_idx = pred_logits[idx]
    gt_valid_idx = torch.cat([t[i] for t, (_, i) in zip(gt_valid, indices)], dim=0).float()

    l1_loss = F.l1_loss(pred_states_idx, gt_states_idx, reduction="none")
    l1_loss = l1_loss.sum(-1) * gt_valid_idx
    l1_loss = l1_loss.view(batch_dim, -1).sum() / num_gt_instances

    ce_loss = F.binary_cross_entropy_with_logits(pred_valid_idx, gt_valid_idx, reduction="none")
    ce_loss = ce_loss.view(batch_dim, -1).mean()

    return ce_loss, l1_loss


@torch.no_grad()
def _get_ce_cost(gt_valid: torch.Tensor, pred_logits: torch.Tensor) -> torch.Tensor:
    """
    Function to calculate cross-entropy cost for cost matrix.
    :param gt_valid: tensor of binary ground-truth labels
    :param pred_logits: tensor of predicted logits of neural net
    :return: bce cost matrix as tensor
    """

    # NOTE: numerically stable BCE with logits
    # https://github.com/pytorch/pytorch/blob/c64e006fc399d528bb812ae589789d0365f3daf4/aten/src/ATen/native/Loss.cpp#L214
    gt_valid_expanded = gt_valid[:, :, None].detach().float()  # (b, n, 1)
    pred_logits_expanded = pred_logits[:, None, :].detach()  # (b, 1, n)

    max_val = torch.relu(-pred_logits_expanded)
    helper_term = max_val + torch.log(
        torch.exp(-max_val) + torch.exp(-pred_logits_expanded - max_val)
    )
    ce_cost = (1 - gt_valid_expanded) * pred_logits_expanded + helper_term  # (b, n, n)
    ce_cost = ce_cost.permute(0, 2, 1)

    return ce_cost


@torch.no_grad()
def _get_l1_cost(
        gt_states: torch.Tensor, pred_states: torch.Tensor, gt_valid: torch.Tensor
) -> torch.Tensor:
    """
    Function to calculate L1 cost for cost matrix.
    :param gt_states: tensor of ground-truth bounding boxes
    :param pred_states: tensor of predicted bounding boxes
    :param gt_valid: mask of binary ground-truth labels
    :return: l1 cost matrix as tensor
    """

    gt_states_expanded = gt_states[:, :, None, :2].detach()  # (b, n, 1, 2)
    pred_states_expanded = pred_states[:, None, :, :2].detach()  # (b, 1, n, 2)
    l1_cost = gt_valid[..., None].float() * (gt_states_expanded - pred_states_expanded).abs().sum(
        dim=-1
    )
    l1_cost = l1_cost.permute(0, 2, 1)
    return l1_cost


def _get_src_permutation_idx(indices):
    """
    Helper function to align indices after matching
    :param indices: matched indices
    :return: permuted indices
    """
    # permute predictions following indices
    batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
    src_idx = torch.cat([src for (src, _) in indices])
    return batch_idx, src_idx


def compute_heuristic_dpo_loss(
        targets: Dict[str, torch.Tensor],
        policy_output: torch.Tensor,
        predictions: Dict[str, torch.Tensor],
        config: PolicyTransfuserConfig,
) -> torch.Tensor:
    """
    计算基于启发式选择的 DPO (Direct Preference Optimization) 损失。
    启发式规则：在采样得到的K个轨迹中，找到一对轨迹(i, j)，使得 reward_i * reward_j / distance(i, j) 最大化。
    奖励较高者为正样本 (win)，奖励较低者为负样本 (lose)。

    :param targets: 包含GT metrics的字典
    :param policy_output: 模型预测的policy输出，形状为[batch_size, num_trajs]
    :param predictions: 包含模型预测的字典 (需要 "cluster_centers")
    :param config: 全局配置 (需要 dpo_sample_k, reward_weight, dpo_beta, dpo_gamma, use_ref_model 等)
    :return: DPO损失
    """
    batch_size = policy_output.shape[0]
    num_trajs = policy_output.shape[1]
    device = policy_output.device
    epsilon = 1e-6

    # --- 1. 计算所有轨迹的奖励 (Hybrid Score) ---
    target_metrics = targets['metric_scores'][:, -1]
    S_NC, S_DAC, S_EP, S_TTC, S_COMFORT = target_metrics.split(1, dim=1)
    S_NC = S_NC.squeeze(1).clamp(epsilon, 1.0)
    S_DAC = S_DAC.squeeze(1).clamp(epsilon, 1.0)
    S_EP = S_EP.squeeze(1).clamp(epsilon, 1.0)
    S_TTC = S_TTC.squeeze(1).clamp(epsilon, 1.0)
    S_COMFORT = S_COMFORT.squeeze(1).clamp(epsilon, 1.0)

    Bz = targets["trajectory"].shape[0] # Should be == batch_size
    target_trajectory = targets["trajectory"].reshape(Bz, -1).unsqueeze(1).float()
    cluster_centers = predictions["cluster_centers"] # Shape [num_trajs, num_steps, 3]

    if cluster_centers.shape[0] != num_trajs:
         raise ValueError(f"Mismatch between policy_output dim 1 ({num_trajs}) and cluster_centers dim 0 ({cluster_centers.shape[0]})")

    cluster_centers_flat = cluster_centers.reshape(num_trajs, -1).unsqueeze(0).repeat(Bz, 1, 1).to(target_trajectory.device) # Shape [Bz, num_trajs, steps*3]

    l2_distances_to_gt = torch.cdist(cluster_centers_flat, target_trajectory, p=2).squeeze(-1) # Shape: [batch_size, num_trajs]
    score_targets = torch.softmax(-l2_distances_to_gt, dim=-1) # IM score, Shape: [batch_size, num_trajs]

    w = config.reward_weight
    combined_term = 5 * S_TTC + 2 * S_COMFORT + 5 * S_EP
    # 使用 no_grad 计算奖励，因为它们被视为 DPO 的固定偏好标签
    with torch.no_grad():
        if w[0] == 0.0:
             gt_final_scores = (
                     w[1] * torch.log(S_NC) +
                     w[2] * torch.log(S_DAC) +
                     w[3] * torch.log(combined_term.clamp(min=epsilon))
             )
        else:
            gt_final_scores = (
                    w[0] * torch.log(score_targets.clamp(min=epsilon)) +
                    w[1] * torch.log(S_NC) +
                    w[2] * torch.log(S_DAC) +
                    w[3] * torch.log(combined_term.clamp(min=epsilon))
            ) # Shape: [batch_size, num_trajs]
        gt_final_scores = gt_final_scores.detach() # 确保奖励不参与梯度计算

    # --- 2. 根据 Policy 采样 K 个轨迹 ---
    policy_probs = torch.softmax(policy_output, dim=-1) # [batch_size, num_trajs]
    K = 256 # config.dpo_sample_k
    K = min(K, num_trajs)

    # 如果样本数小于2，无法形成配对，返回0损失
    if K < 2:
        return torch.tensor(0.0, device=device, requires_grad=policy_output.requires_grad)

    # Batched sampling
    sampled_indices = torch.multinomial(policy_probs, num_samples=K, replacement=False) # [batch_size, K]
    batch_indices = torch.arange(batch_size, device=device).view(-1, 1).expand(-1, K) # [batch_size, K]

    # --- 3. 获取采样轨迹的奖励和坐标数据 ---
    sampled_rewards = gt_final_scores[batch_indices, sampled_indices] # [batch_size, K]

    num_steps = cluster_centers.shape[1]
    # Need original cluster centers for pairwise distance calculation later if needed
    all_traj_data_flat = cluster_centers.reshape(num_trajs, -1) # Shape: [num_trajs, steps*3]
    sampled_traj_indices = sampled_indices.view(-1) # Flatten indices for easier gathering
    # Gather the trajectory data corresponding to the sampled indices
    # Shape: [batch_size * K, num_steps, 3] -> [batch_size, K, num_steps, 3]
    sampled_traj_data = cluster_centers[sampled_traj_indices].view(batch_size, K, num_steps, -1)
    sampled_traj_data_flat = sampled_traj_data.reshape(batch_size, K, -1) # Shape: [batch_size, K, num_steps * 3]

    # --- 4. 选择 Win 样本 (Highest gt_final_score among K samples) ---
    win_local_idx = torch.argmax(sampled_rewards, dim=1) # [batch_size]
    # Get reward and trajectory data for the winning sample
    win_rewards = torch.gather(sampled_rewards, 1, win_local_idx.unsqueeze(1)).squeeze(1) # [batch_size]
    # Use gather on dim=1 for sampled_traj_data_flat which is [B, K, D]
    win_traj_flat = torch.gather(sampled_traj_data_flat, 1, win_local_idx.view(-1, 1, 1).expand(-1, 1, sampled_traj_data_flat.shape[-1])).squeeze(1) # [batch_size, D]

    # --- 5. 计算 Win 样本与其他 K-1 样本的 Heuristic Score ---
    # Calculate distances from the win trajectory to all K sampled trajectories
    # win_traj_flat shape [B, D] -> unsqueeze to [B, 1, D] for cdist
    # sampled_traj_data_flat shape [B, K, D]
    distances_to_win = torch.cdist(win_traj_flat.unsqueeze(1), sampled_traj_data_flat, p=2).squeeze(1) + epsilon # Shape [B, K]
    # Calculate absolute difference in log-rewards (sampled_rewards are already log-rewards)
    reward_diff_abs_vs_win = torch.abs(win_rewards.unsqueeze(1) - sampled_rewards) # Shape [B, K]

    # Calculate heuristic score: |log(r_win) - log(r_j)| / distance(win, j)
    heuristic_scores_vs_win = reward_diff_abs_vs_win / distances_to_win # Shape [B, K]

    # --- 6. 选择 Lose 样本 (Highest heuristic score relative to Win, excluding Win itself) ---
    # Mask the score corresponding to the win sample itself
    mask_value = torch.tensor(-float('inf'), device=device, dtype=heuristic_scores_vs_win.dtype)
    # Create indices for scattering: [batch_size, 1]
    win_local_idx_expanded = win_local_idx.unsqueeze(1)
    # Create tensor of mask values with shape [batch_size, 1]
    mask_values_expanded = mask_value.expand(batch_size, 1)
    # Scatter the mask value into the scores at the win index position
    masked_heuristic_scores = heuristic_scores_vs_win.scatter(1, win_local_idx_expanded, mask_values_expanded)

    # Find the index with the highest heuristic score among the remaining K-1 options
    lose_local_idx = torch.argmax(masked_heuristic_scores, dim=1) # [batch_size]

    # Get the reward for the chosen lose sample
    lose_rewards = torch.gather(sampled_rewards, 1, lose_local_idx.unsqueeze(1)).squeeze(1) # [batch_size]

    # --- 7. Map local indices back to original trajectory indices ---
    # Map local indices (0..K-1) back to original trajectory indices (0..num_trajs-1)
    win_idx = torch.gather(sampled_indices, 1, win_local_idx.unsqueeze(1)).squeeze(1) # [batch_size]
    lose_idx = torch.gather(sampled_indices, 1, lose_local_idx.unsqueeze(1)).squeeze(1) # [batch_size]

    # --- 8. 计算 DPO Loss (复用 compute_dpo_loss 中的逻辑) ---
    beta = config.dpo_beta
    gamma = config.dpo_gamma # 使用 compute_dpo_loss 中的 gamma 因子

    if config.use_ref_model:
        # 参考模型使用 gt_final_scores (混合分数) 作为 logits
        softmax_temperature = 1.0 # 参考模型通常用 T=1
        ref_log_probs = F.log_softmax(gt_final_scores / softmax_temperature, dim=-1) # [batch_size, num_trajs]

        ref_log_win = ref_log_probs.gather(1, win_idx.unsqueeze(1)).squeeze(1) # [batch_size]
        ref_log_lose = ref_log_probs.gather(1, lose_idx.unsqueeze(1)).squeeze(1).clamp(-8, 0)   # [batch_size]

        log_pi = F.log_softmax(policy_output, dim=-1) # [batch_size, num_trajs]
        log_win = log_pi.gather(1, win_idx.unsqueeze(1)).squeeze(1) # [batch_size]
        log_lose = log_pi.gather(1, lose_idx.unsqueeze(1)).squeeze(1).clamp(-8, 0)   # [batch_size]

        log_win_diff = log_win - ref_log_win
        log_lose_diff = log_lose - ref_log_lose

        # Δ = β [ (logπ(w) - logπref(w)) - (logπ(l) - logπref(l)) ] - γ
        delta = beta * (log_win_diff - log_lose_diff) - gamma  # [batch_size]
        dpo_loss = -F.logsigmoid(delta) # [batch_size]

        # DPO 损失通常在整个批次上取平均值
        dpo_loss = dpo_loss.mean()

    else:
        # 不使用参考模型
        log_pi = F.log_softmax(policy_output, dim=-1) # [batch_size, num_trajs]
        log_win = log_pi.gather(1, win_idx.unsqueeze(1)).squeeze(1) # [batch_size]
        log_lose = log_pi.gather(1, lose_idx.unsqueeze(1)).squeeze(1).clamp(-8, 0)   # [batch_size]

        # Δ = β ( logπ⁺ − logπ⁻  - γ)
        delta = beta * (log_win - log_lose) - gamma  # [batch_size]
        dpo_loss = -F.logsigmoid(delta) # [batch_size]

        # DPO 损失通常在整个批次上取平均值
        dpo_loss = dpo_loss.mean()

    # --- 9. 打印样本信息 (如果配置启用) ---
    if getattr(config, "print_heuristic_dpo_samples", False):
        # 重新计算每个样本的 delta 和 loss 以便打印
        if config.use_ref_model:
            delta_all = beta * (log_win_diff - log_lose_diff) - gamma
        else:
            delta_all = beta * (log_win - log_lose) - gamma
        dpo_loss_per_sample_all = -F.logsigmoid(delta_all)

        # 获取导致选择 lose 样本的距离和启发式分数
        # distance between win and lose
        distance_win_lose = torch.gather(distances_to_win, 1, lose_local_idx.unsqueeze(1)).squeeze(1) # [batch_size]
        # heuristic score between win and lose (which was maximized to choose lose)
        heuristic_val_win_lose = torch.gather(heuristic_scores_vs_win, 1, lose_local_idx.unsqueeze(1)).squeeze(1) # [batch_size]

        # 获取 agent score rank (可选，但与原 DPO log 一致)
        agent_scores = policy_output # [batch_size, num_trajs]
        agent_scores_sorted, agent_scores_indices = torch.sort(agent_scores, dim=1, descending=True)
        agent_ranks = torch.zeros_like(agent_scores, dtype=torch.long)
        for b in range(batch_size):
            agent_ranks[b][agent_scores_indices[b]] = torch.arange(num_trajs, device=device)

        print("\n----- Heuristic DPO 样本信息 -----")
        for i in range(batch_size):
            win_original_idx = win_idx[i].item()
            lose_original_idx = lose_idx[i].item()
            # Use the win/lose rewards directly identified
            log_reward_win = win_rewards[i].item()
            log_reward_lose = lose_rewards[i].item()
            distance_ij = distance_win_lose[i].item()
            heuristic_val = heuristic_val_win_lose[i].item()
            delta_val = delta_all[i].item()
            dpo_loss_val = dpo_loss_per_sample_all[i].item()

            win_agent_score = agent_scores[i, win_original_idx].item()
            win_agent_rank = agent_ranks[i, win_original_idx].item() + 1
            lose_agent_score = agent_scores[i, lose_original_idx].item()
            lose_agent_rank = agent_ranks[i, lose_original_idx].item() + 1

            print(f"样本 {i+1}:")
            print(f"  选定 Pair (orig): win={win_original_idx}, lose={lose_original_idx}")
            print(f"  Win Selection: Max gt_final_score among K samples (local idx {win_local_idx[i].item()})")
            print(f"  Lose Selection: Max heuristic |log(r_win)-log(r_j)|/dist(win, j) among K-1 samples (local idx {lose_local_idx[i].item()})")
            print(f"  log(reward_win) = {log_reward_win:.6f} (Agent Score: {win_agent_score:.4f}, Rank: {win_agent_rank})")
            print(f"  log(reward_lose) = {log_reward_lose:.6f} (Agent Score: {lose_agent_score:.4f}, Rank: {lose_agent_rank})")
            print(f"  distance(win, lose) = {distance_ij:.6f}")
            print(f"  Heuristic Score (|log(rw)-log(rl)|/d) = {heuristic_val:.6f}")
            if config.use_ref_model:
                 # 为了与原 DPO log 保持一致，可以加入 ref model 的 log prob
                 ref_log_win_val = ref_log_win[i].item()
                 ref_log_lose_val = ref_log_lose[i].item()
                 log_win_model_val = log_win[i].item()
                 log_lose_model_val = log_lose[i].item()
                 log_win_diff_val = log_win_diff[i].item()
                 log_lose_diff_val = log_lose_diff[i].item()
                 print(f"  DPO(ref): ref_log_win={ref_log_win_val:.4f}, ref_log_lose={ref_log_lose_val:.4f}, "
                       f"log_win_model={log_win_model_val:.4f}, log_lose_model={log_lose_model_val:.4f}, "
                       f"log_win_diff={log_win_diff_val:.4f}, log_lose_diff={log_lose_diff_val:.4f}, "
                       f"delta={delta_val:.4f}, dpo_loss={dpo_loss_val:.4f}")
            else:
                print(f"  DPO: delta={delta_val:.4f}, dpo_loss={dpo_loss_val:.4f}")
            print("-----")
        print("\n----- Heuristic DPO 样本信息结束 -----\n")

    return dpo_loss


def compute_heuristic_dpo_loss_v2(
        targets: Dict[str, torch.Tensor],
        policy_output: torch.Tensor,
        predictions: Dict[str, torch.Tensor],
        config: PolicyTransfuserConfig,
) -> torch.Tensor:
    """
    计算基于启发式选择的 DPO (Direct Preference Optimization) 损失 (V2)。
    Win Sample: K个采样中 gt_final_scores 最高的。
    Lose Sample: 在 K 个采样中，首先筛选出 gt_final_scores < 0 的样本，
                 然后从中选择使得 r_i / distance(human_traj, anchor_i) 最小的样本。

    :param targets: 包含GT metrics 和 trajectory 的字典
    :param policy_output: 模型预测的policy输出，形状为[batch_size, num_trajs]
    :param predictions: 包含模型预测的字典 (需要 "cluster_centers")
    :param config: 全局配置
    :return: DPO损失 (只对能找到有效负样本的batch item计算)
    """
    batch_size = policy_output.shape[0]
    num_trajs = policy_output.shape[1]
    device = policy_output.device
    epsilon = 1e-9  # Use a smaller epsilon maybe

    # --- 1. 计算所有轨迹的奖励 (Hybrid Score) ---
    target_metrics = targets['metric_scores'][:, -1]
    S_NC, S_DAC, S_EP, S_TTC, S_COMFORT = target_metrics.split(1, dim=1)
    S_NC = S_NC.squeeze(1).clamp(epsilon, 1.0)
    S_DAC = S_DAC.squeeze(1).clamp(epsilon, 1.0)
    S_EP = S_EP.squeeze(1).clamp(epsilon, 1.0)
    S_TTC = S_TTC.squeeze(1).clamp(epsilon, 1.0)
    S_COMFORT = S_COMFORT.squeeze(1).clamp(epsilon, 1.0)

    Bz = targets["trajectory"].shape[0]
    target_trajectory_tensor = targets["trajectory"]  # Keep original shape [B, Steps, 3]
    target_trajectory_flat = target_trajectory_tensor.reshape(Bz, -1).unsqueeze(1).float()  # [B, 1, D]

    cluster_centers = predictions["cluster_centers"]
    if cluster_centers.shape[0] != num_trajs:
        raise ValueError(
            f"Mismatch between policy_output dim 1 ({num_trajs}) and cluster_centers dim 0 ({cluster_centers.shape[0]})")

    cluster_centers_flat = cluster_centers.reshape(num_trajs, -1).unsqueeze(0).repeat(Bz, 1, 1).to(
        target_trajectory_flat.device)

    # Calculate IM score part for hybrid score
    l2_distances_to_gt_for_im = torch.cdist(cluster_centers_flat, target_trajectory_flat, p=2).squeeze(-1)
    score_targets = torch.softmax(-l2_distances_to_gt_for_im, dim=-1)

    w = config.reward_weight
    combined_term = 5 * S_TTC + 2 * S_COMFORT + 5 * S_EP
    with torch.no_grad():
        if w[0] == 0.0:
            gt_final_scores = (
                    w[1] * torch.log(S_NC) +
                    w[2] * torch.log(S_DAC) +
                    w[3] * torch.log(combined_term.clamp(min=epsilon))
            )
        else:
            gt_final_scores = (
                    w[0] * torch.log(score_targets.clamp(min=epsilon)) +
                    w[1] * torch.log(S_NC) +
                    w[2] * torch.log(S_DAC) +
                    w[3] * torch.log(combined_term.clamp(min=epsilon))
            )
        gt_final_scores = gt_final_scores.detach()

    # --- 2. 根据 Policy 采样 K 个轨迹 ---
    policy_probs = torch.softmax(policy_output, dim=-1)
    K = config.dpo_sample_k  # Using fixed K based on previous user edit
    K = min(K, num_trajs)

    if K < 2:
        return torch.tensor(0.0, device=device, requires_grad=policy_output.requires_grad)

    sampled_indices = torch.multinomial(policy_probs, num_samples=K, replacement=False)  # [B, K]
    batch_indices = torch.arange(batch_size, device=device).view(-1, 1).expand(-1, K)  # [B, K]

    # --- 3. 获取采样轨迹的奖励和坐标数据 ---
    sampled_rewards = gt_final_scores[batch_indices, sampled_indices]  # [B, K]

    num_steps = cluster_centers.shape[1]
    sampled_traj_indices_flat = sampled_indices.view(-1)  # [B*K]
    # sampled_traj_data shape: [B*K, Steps, 3] -> [B, K, Steps, 3]
    sampled_traj_data = cluster_centers[sampled_traj_indices_flat].view(batch_size, K, num_steps, -1)
    sampled_traj_data_flat = sampled_traj_data.reshape(batch_size, K, -1)  # [B, K, D]

    # --- 4. 选择 Win 样本 (Highest gt_final_score among K samples) ---
    win_local_idx = torch.argmax(sampled_rewards, dim=1)  # [B]
    win_rewards = torch.gather(sampled_rewards, 1, win_local_idx.unsqueeze(1)).squeeze(1)  # [B]
    # win_traj_flat = torch.gather(sampled_traj_data_flat, 1, win_local_idx.view(-1, 1, 1).expand(-1, 1, sampled_traj_data_flat.shape[-1])).squeeze(1) # [B, D] # Not needed for lose selection

    # --- 5. 筛选负奖励样本并计算 Lose Selection Score ---
    negative_reward_mask = sampled_rewards < 0  # [B, K]
    # For each batch item, check if there is at least one valid negative sample
    has_negative_samples = negative_reward_mask.any(dim=1)  # [B]

    # Calculate distance from human trajectory to all K sampled anchors
    # target_trajectory_flat shape: [B, 1, D], sampled_traj_data_flat shape: [B, K, D]
    distances_to_human = torch.cdist(target_trajectory_flat, sampled_traj_data_flat).squeeze(1) + epsilon  # [B, K]

    # Calculate lose selection score: r_i / distance(human, i)
    # Score is only valid for negative rewards; make others +inf to ignore them in argmin
    # Note: r_i is negative, distance is positive -> score is negative. We want the *minimum* score (most negative).
    lose_selection_score = sampled_rewards / distances_to_human  # [B, K]
    masked_lose_score = torch.where(
        negative_reward_mask,
        lose_selection_score,
        torch.tensor(float('inf'), device=device, dtype=lose_selection_score.dtype)  # Use dtype from score
    )  # [B, K]

    # --- 6. 选择 Lose 样本 (Minimizes the score among negative reward samples) ---
    # Note: If a batch item has no negative samples, argmin will return index 0 (or some index).
    # We must use the `has_negative_samples` mask later to compute loss only for valid items.
    lose_local_idx = torch.argmin(masked_lose_score, dim=1)  # [B]

    # Get the reward and the score for the chosen lose sample (for logging/debugging)
    lose_rewards = torch.gather(sampled_rewards, 1, lose_local_idx.unsqueeze(1)).squeeze(1)  # [B]
    # Gather the score that led to the minimum selection
    min_lose_score = torch.gather(masked_lose_score, 1, lose_local_idx.unsqueeze(1)).squeeze(1)  # [B]
    # Gather the distance corresponding to the chosen lose sample
    dist_human_to_lose = torch.gather(distances_to_human, 1, lose_local_idx.unsqueeze(1)).squeeze(1)  # [B]

    # --- 7. Map local indices back to original trajectory indices ---
    # These indices are valid for all batch items, but only used for loss if has_negative_samples is True
    win_idx = torch.gather(sampled_indices, 1, win_local_idx.unsqueeze(1)).squeeze(1)  # [B]
    lose_idx = torch.gather(sampled_indices, 1, lose_local_idx.unsqueeze(1)).squeeze(1)  # [B]

    # --- 8. 计算 DPO Loss (只对有有效负样本的项) ---
    beta = config.dpo_beta
    gamma = config.dpo_gamma

    # Calculate log probabilities for all potential win/lose pairs
    if config.use_ref_model:
        softmax_temperature = 1.0
        ref_log_probs = F.log_softmax(gt_final_scores / softmax_temperature, dim=-1)  # [B, num_trajs]
        ref_log_win = ref_log_probs.gather(1, win_idx.unsqueeze(1)).squeeze(1)  # [B]
        ref_log_lose = ref_log_probs.gather(1, lose_idx.unsqueeze(1)).squeeze(1).clamp(-8, 0)  # [B]

        log_pi = F.log_softmax(policy_output, dim=-1)  # [B, num_trajs]
        log_win = log_pi.gather(1, win_idx.unsqueeze(1)).squeeze(1)  # [B]
        log_lose = log_pi.gather(1, lose_idx.unsqueeze(1)).squeeze(1).clamp(-8, 0)  # [B]

        log_win_diff = log_win - ref_log_win
        log_lose_diff = log_lose - ref_log_lose
        delta = beta * (log_win_diff - log_lose_diff) - gamma  # [B]
    else:
        log_pi = F.log_softmax(policy_output, dim=-1)  # [B, num_trajs]
        log_win = log_pi.gather(1, win_idx.unsqueeze(1)).squeeze(1)  # [B]
        log_lose = log_pi.gather(1, lose_idx.unsqueeze(1)).squeeze(1).clamp(-8, 0)  # [B]
        delta = beta * (log_win - log_lose) - gamma  # [B]

    dpo_loss_all = -F.logsigmoid(delta)  # [B]

    # Apply mask: only average over samples where a valid negative lose sample was found
    valid_mask = has_negative_samples  # [B]
    num_valid_samples = valid_mask.sum()

    if num_valid_samples > 0:
        # Calculate mean loss only over valid samples
        dpo_loss = (dpo_loss_all * valid_mask).sum() / num_valid_samples
    else:
        # If no valid pairs in the batch, return 0 loss but ensure it requires grad like policy_output
        dpo_loss = torch.tensor(0.0, device=device, requires_grad=policy_output.requires_grad)

    # --- 9. 打印样本信息 (如果配置启用) ---
    # Use a specific config flag, e.g., print_heuristic_dpo_v2_samples
    if getattr(config, "print_heuristic_dpo_v2_samples", False):  # Changed flag name
        # Need values calculated before masking for printing full info
        # delta_all_print = delta # Use the delta calculated for all samples [B]
        # dpo_loss_per_sample_all_print = dpo_loss_all # Use the loss calculated for all samples [B]

        # # --- 计算并记录批次平均 delta ---
        # # valid_mask 是在此函数前面计算 dpo_loss 时生成的
        # if valid_mask.any(): # 确保批次中至少有一个有效样本
        #     # delta_all_print (即 delta) 包含批次中所有样本的 delta 值
        #     # 我们只对 valid_mask 为 True 的样本计算平均值
        #     avg_delta_for_batch = delta_all_print[valid_mask].mean().item()

        #     log_file_path = "/mnt/vdb1/shuyao.shang/data/navsim_workspace/vis/delta.txt"
        #     # 确保目录存在
        #     os.makedirs(os.path.dirname(log_file_path), exist_ok=True)

        #     with open(log_file_path, 'a') as f:
        #         f.write(f"V2_Heuristic_Avg_Delta: {avg_delta_for_batch}\\n")
        # # --- 平均 delta 记录结束 ---

        # Calculate agent ranks for printing comparison
        # agent_scores = policy_output # [B, num_trajs]
        # agent_scores_sorted, agent_scores_indices = torch.sort(agent_scores, dim=1, descending=True)
        # agent_ranks = torch.zeros_like(agent_scores, dtype=torch.long)
        # for b in range(batch_size):
        #     agent_ranks[b][agent_scores_indices[b]] = torch.arange(num_trajs, device=device)

        # --- 计算批次统计信息 ---
        # 计算PDMS分数（需要先计算，如果还没有的话）
        combined_term_pdms = (5 * S_EP + 5 * S_TTC + 2 * S_COMFORT) / 12.0
        pdms_scores = S_NC * S_DAC * combined_term_pdms  # [B, num_trajs]

        # 计算与人类轨迹的L2距离（如果还没有的话）
        if 'l2_distances_to_gt' not in locals():
            l2_distances_to_gt = torch.cdist(cluster_centers_flat, target_trajectory_flat, p=2).squeeze(-1)  # [B, num_trajs]

        # 只对有效样本计算统计信息
        if valid_mask.any():
            valid_batch_indices_for_stats = torch.where(valid_mask)[0]

            # Chosen trajectories stats (只对有效样本)
            chosen_pdms = pdms_scores[
                valid_batch_indices_for_stats, win_idx[valid_batch_indices_for_stats]]  # [valid_B]
            chosen_human_dist = l2_distances_to_gt[
                valid_batch_indices_for_stats, win_idx[valid_batch_indices_for_stats]]  # [valid_B]
            avg_chosen_pdms = chosen_pdms.mean().item()
            avg_chosen_human_dist = chosen_human_dist.mean().item()

            # Rejected trajectories stats (只对有效样本)
            rejected_pdms = pdms_scores[
                valid_batch_indices_for_stats, lose_idx[valid_batch_indices_for_stats]]  # [valid_B]
            rejected_human_dist = l2_distances_to_gt[
                valid_batch_indices_for_stats, lose_idx[valid_batch_indices_for_stats]]  # [valid_B]
            avg_rejected_pdms = rejected_pdms.mean().item()
            avg_rejected_human_dist = rejected_human_dist.mean().item()

            # All anchor trajectories stats (在整个批次上计算)
            all_pdms = pdms_scores.mean().item()  # 所有轨迹、所有批次的PDMS平均值
            all_human_dist = l2_distances_to_gt.mean().item()  # 所有轨迹、所有批次的距离平均值

        print("\n----- Heuristic DPO V2 样本信息 -----")

        # 打印批次统计信息
        if valid_mask.any():
            print(f"批次统计信息 (基于 {valid_mask.sum().item()} 个有效样本):")
            print(
                f"  Chosen Trajectories - 平均PDMS: {avg_chosen_pdms:.6f}, 平均Human距离: {avg_chosen_human_dist:.6f}")
            print(
                f"  Rejected Trajectories - 平均PDMS: {avg_rejected_pdms:.6f}, 平均Human距离: {avg_rejected_human_dist:.6f}")
            print(f"  All Anchor Trajectories - 平均PDMS: {all_pdms:.6f}, 平均Human距离: {all_human_dist:.6f}")
            print("-----")
        else:
            print("批次统计信息: 无有效样本")
            print("-----")

        # for i in range(batch_size):
        #     is_valid_sample = valid_mask[i].item()
        #     win_original_idx = win_idx[i].item()
        #     lose_original_idx = lose_idx[i].item() # This index is based on argmin even if not valid

        #     log_reward_win = win_rewards[i].item()
        #     # These lose values are meaningful only if is_valid_sample is True
        #     log_reward_lose = lose_rewards[i].item()
        #     distance_human_lose = dist_human_to_lose[i].item()
        #     lose_score_val = min_lose_score[i].item() # This will be inf if not valid

        #     delta_val = delta_all_print[i].item()
        #     dpo_loss_val = dpo_loss_per_sample_all_print[i].item()

        #     win_agent_score = agent_scores[i, win_original_idx].item()
        #     win_agent_rank = agent_ranks[i, win_original_idx].item() + 1
        #     # Lose agent score is only meaningful if valid
        #     lose_agent_score = agent_scores[i, lose_original_idx].item()
        #     lose_agent_rank = agent_ranks[i, lose_original_idx].item() + 1

        #     print(f"样本 {i+1}: Valid Lose Found: {is_valid_sample}")
        #     print(f"  选定 Pair (orig): win={win_original_idx}, lose={lose_original_idx} " + ("(Valid)" if is_valid_sample else "(Invalid - Placeholder Index)"))
        #     print(f"  Win Selection: Max gt_final_score among K samples (local idx {win_local_idx[i].item()})")

        #     if is_valid_sample:
        #          print(f"  Lose Selection: Min r_j / dist(human, j) among K samples with r_j<0 (local idx {lose_local_idx[i].item()})")
        #          print(f"    -> Lose Score (r/d) = {lose_score_val:.6f}")
        #          print(f"    -> Dist(Human, Lose) = {distance_human_lose:.6f}")
        #     else:
        #          print(f"  Lose Selection: No samples with negative reward found.")

        #     print(f"  LogR(Win) = {log_reward_win:.6f} (Agent Score: {win_agent_score:.4f}, Rank: {win_agent_rank})")
        #     if is_valid_sample:
        #          print(f"  LogR(Lose) = {log_reward_lose:.6f} (Agent Score: {lose_agent_score:.4f}, Rank: {lose_agent_rank})")
        #     else:
        #          print(f"  LogR(Lose) = N/A")

        #     # Only print DPO details if the pair contributes to the loss
        #     if is_valid_sample:
        #         if config.use_ref_model:
        #              # Need ref log probs if printing this
        #              ref_log_win_val = ref_log_win[i].item()
        #              ref_log_lose_val = ref_log_lose[i].item()
        #              log_win_model_val = log_win[i].item()
        #              log_lose_model_val = log_lose[i].item()
        #              log_win_diff_val = log_win_diff[i].item()
        #              log_lose_diff_val = log_lose_diff[i].item()
        #              print(f"  DPO(ref): ref_log_win={ref_log_win_val:.4f}, ref_log_lose={ref_log_lose_val:.4f}, "
        #                    f"log_win_model={log_win_model_val:.4f}, log_lose_model={log_lose_model_val:.4f}, "
        #                    f"log_win_diff={log_win_diff_val:.4f}, log_lose_diff={log_lose_diff_val:.4f}, "
        #                    f"delta={delta_val:.4f}, dpo_loss={dpo_loss_val:.4f}")
        #         else:
        #             print(f"  DPO: delta={delta_val:.4f}, dpo_loss={dpo_loss_val:.4f}")
        #     else:
        #          print(f"  DPO: N/A (Loss contribution = 0)")
        #     print("-----\n")

        # --- 可视化 (only if valid lose sample found) ---
        # if is_valid_sample:
        #     save_dir = "/mnt/vdb1/shuyao.shang/data/navsim_workspace/extra_data/tmp"
        #     os.makedirs(save_dir, exist_ok=True)

        #     all_anchors = predictions["cluster_centers"] # [N, Steps, 3]
        #     win_trajectory = all_anchors[win_original_idx].cpu().numpy()
        #     lose_trajectory = all_anchors[lose_original_idx].cpu().numpy()
        #     human_trajectory = targets["trajectory"][i].cpu().numpy() # Get human traj for this sample [Steps, 3]

        #     win_x = win_trajectory[:, 0]
        #     win_y = win_trajectory[:, 1]
        #     lose_x = lose_trajectory[:, 0]
        #     lose_y = lose_trajectory[:, 1]
        #     human_x = human_trajectory[:, 0]
        #     human_y = human_trajectory[:, 1]

        #     plt.figure(figsize=(8, 8))
        #     plt.plot(win_x, win_y, 'g-o', label=f'Win (idx={win_original_idx}, logR={log_reward_win:.2f})')
        #     plt.plot(lose_x, lose_y, 'r-x', label=f'Lose (idx={lose_original_idx}, logR={log_reward_lose:.2f}, Score={lose_score_val:.2f})')
        #     plt.plot(human_x, human_y, 'b--', label='Human GT') # Plot human trajectory

        #     plt.plot(0, 0, 'ko', markersize=8, label='Ego Start')

        #     plt.title(f'Sample {i+1}: V2 - Win vs Lose Trajectory (Lose Score: {lose_score_val:.4f})')
        #     plt.xlabel('X (meters)')
        #     plt.ylabel('Y (meters)')
        #     plt.legend(fontsize='small') # Smaller font for legend
        #     plt.grid(True)
        #     plt.axis('equal')

        #     # Build caption
        #     caption_lines = [
        #         f"Sample {i+1}: Win={win_original_idx} (Best Reward), Lose={lose_original_idx} (Min r/d(H,L) for r<0)",
        #         f"LogR(Win)={log_reward_win:.4f} (AS={win_agent_score:.4f}, Rk={win_agent_rank}), LogR(Lose)={log_reward_lose:.4f} (AS={lose_agent_score:.4f}, Rk={lose_agent_rank})",
        #         f"Dist(Human,Lose)={distance_human_lose:.4f}, Lose Score (r/d)={lose_score_val:.4f}",
        #     ]
        #     if is_valid_sample: # Only add DPO info if it was calculated
        #         if config.use_ref_model:
        #             caption_lines.append(
        #                 f"DPO(ref): d_lw={log_win_diff_val:.4f}, d_ll={log_lose_diff_val:.4f}, delta={delta_val:.4f}, loss={dpo_loss_val:.4f}"
        #             )
        #         else:
        #             caption_lines.append(f"DPO: delta={delta_val:.4f}, loss={dpo_loss_val:.4f}")
        #     else:
        #          caption_lines.append("DPO: N/A")

        #     caption = "\n".join(caption_lines)
        #     plt.figtext(0.5, 0.01, caption, wrap=True, horizontalalignment='center', fontsize=8)
        #     plt.subplots_adjust(bottom=0.25) # Adjust layout to make space for caption

        #     # Save figure
        #     filename = f"heuristic_dpo_v2_sample_{i+1}.png" # Use different prefix
        #     filepath = os.path.join(save_dir, filename)
        #     plt.savefig(filepath)
        #     plt.close() # Close the figure to free memory
        # ------ 可视化结束 ------

        print("----- Heuristic DPO V2 样本信息结束 -----\n")

    return dpo_loss

def compute_heuristic_dpo_loss_v3(
        targets: Dict[str, torch.Tensor],
        policy_output: torch.Tensor,
        predictions: Dict[str, torch.Tensor],
        config: PolicyTransfuserConfig,
) -> torch.Tensor:
    """
    计算基于启发式选择的 DPO (Direct Preference Optimization) 损失 (V3)。
    Win Sample: K个采样中 gt_final_scores 最高的。
    Lose Sample: K个采样中 gt_final_scores 第二高的。

    :param targets: 包含GT metrics 和 trajectory 的字典
    :param policy_output: 模型预测的policy输出，形状为[batch_size, num_trajs]
    :param predictions: 包含模型预测的字典 (需要 "cluster_centers")
    :param config: 全局配置
    :return: DPO损失
    """
    batch_size = policy_output.shape[0]
    num_trajs = policy_output.shape[1]
    device = policy_output.device
    epsilon = 1e-9

    # --- 1. 计算所有轨迹的奖励 (Hybrid Score) ---
    target_metrics = targets['metric_scores'][:, -1]
    S_NC, S_DAC, S_EP, S_TTC, S_COMFORT = target_metrics.split(1, dim=1)
    S_NC = S_NC.squeeze(1).clamp(epsilon, 1.0)
    S_DAC = S_DAC.squeeze(1).clamp(epsilon, 1.0)
    S_EP = S_EP.squeeze(1).clamp(epsilon, 1.0)
    S_TTC = S_TTC.squeeze(1).clamp(epsilon, 1.0)
    S_COMFORT = S_COMFORT.squeeze(1).clamp(epsilon, 1.0)

    Bz = targets["trajectory"].shape[0]
    target_trajectory_tensor = targets["trajectory"]
    target_trajectory_flat = target_trajectory_tensor.reshape(Bz, -1).unsqueeze(1).float()

    cluster_centers = predictions["cluster_centers"]
    if cluster_centers.shape[0] != num_trajs:
         raise ValueError(f"Mismatch between policy_output dim 1 ({num_trajs}) and cluster_centers dim 0 ({cluster_centers.shape[0]})")

    cluster_centers_flat = cluster_centers.reshape(num_trajs, -1).unsqueeze(0).repeat(Bz, 1, 1).to(target_trajectory_flat.device)

    l2_distances_to_gt_for_im = torch.cdist(cluster_centers_flat, target_trajectory_flat, p=2).squeeze(-1)
    score_targets = torch.softmax(-l2_distances_to_gt_for_im, dim=-1)

    w = config.reward_weight
    combined_term = 5 * S_TTC + 2 * S_COMFORT + 5 * S_EP
    with torch.no_grad():
        if w[0] == 0.0:
             gt_final_scores = (
                     w[1] * torch.log(S_NC) +
                     w[2] * torch.log(S_DAC) +
                     w[3] * torch.log(combined_term.clamp(min=epsilon))
             )
        else:
            gt_final_scores = (
                    w[0] * torch.log(score_targets.clamp(min=epsilon)) +
                    w[1] * torch.log(S_NC) +
                    w[2] * torch.log(S_DAC) +
                    w[3] * torch.log(combined_term.clamp(min=epsilon))
            )
        gt_final_scores = gt_final_scores.detach()

    # --- 2. 根据 Policy 采样 K 个轨迹 ---
    policy_probs = torch.softmax(policy_output, dim=-1)
    K = config.dpo_sample_k # Use K from config
    K = min(K, num_trajs)

    # 如果K小于2，无法选出不同的win和lose，返回0损失
    if K < 2:
        return torch.tensor(0.0, device=device, requires_grad=policy_output.requires_grad)

    sampled_indices = torch.multinomial(policy_probs, num_samples=K, replacement=False) # [B, K]
    batch_indices = torch.arange(batch_size, device=device).view(-1, 1).expand(-1, K) # [B, K]

    # --- 3. 获取采样轨迹的奖励 ---
    sampled_rewards = gt_final_scores[batch_indices, sampled_indices] # [B, K]

    # --- 4. 选择 Win 和 Lose 样本 (Highest and Second Highest gt_final_score) ---
    # torch.topk需要K >= 2，我们已经在上面检查过了
    top_k_rewards, top_k_local_indices = torch.topk(sampled_rewards, 2, dim=1) # [B, 2], [B, 2]

    win_local_idx = top_k_local_indices[:, 0]  # [B]
    lose_local_idx = top_k_local_indices[:, 1] # [B]

    win_rewards = top_k_rewards[:, 0]    # [B]
    lose_rewards = top_k_rewards[:, 1]   # [B]

    # --- 5. Map local indices back to original trajectory indices ---
    win_idx = torch.gather(sampled_indices, 1, win_local_idx.unsqueeze(1)).squeeze(1) # [B]
    lose_idx = torch.gather(sampled_indices, 1, lose_local_idx.unsqueeze(1)).squeeze(1) # [B]

    # --- 6. 计算 DPO Loss ---
    beta = config.dpo_beta
    gamma = config.dpo_gamma

    if config.use_ref_model:
        softmax_temperature = 1.0
        ref_log_probs = F.log_softmax(gt_final_scores / softmax_temperature, dim=-1)
        ref_log_win = ref_log_probs.gather(1, win_idx.unsqueeze(1)).squeeze(1)
        ref_log_lose = ref_log_probs.gather(1, lose_idx.unsqueeze(1)).squeeze(1).clamp(-8, 0)

        log_pi = F.log_softmax(policy_output, dim=-1)
        log_win_model = log_pi.gather(1, win_idx.unsqueeze(1)).squeeze(1) # Renamed to avoid conflict
        log_lose_model = log_pi.gather(1, lose_idx.unsqueeze(1)).squeeze(1).clamp(-8, 0) # Renamed

        log_win_diff = log_win_model - ref_log_win
        log_lose_diff = log_lose_model - ref_log_lose
        delta = beta * (log_win_diff - log_lose_diff) - gamma
    else:
        log_pi = F.log_softmax(policy_output, dim=-1)
        log_win_model = log_pi.gather(1, win_idx.unsqueeze(1)).squeeze(1) # Renamed
        log_lose_model = log_pi.gather(1, lose_idx.unsqueeze(1)).squeeze(1).clamp(-8, 0) # Renamed
        delta = beta * (log_win_model - log_lose_model) - gamma

    dpo_loss = -F.logsigmoid(delta).mean() # Mean over batch

    # --- 7. 打印样本信息 (如果配置启用) ---
    if getattr(config, "print_heuristic_dpo_v3_samples", False): # New flag
        delta_all_print = delta # [B]
        dpo_loss_per_sample_all_print = -F.logsigmoid(delta) # [B]

        agent_scores = policy_output
        agent_scores_sorted, agent_scores_indices = torch.sort(agent_scores, dim=1, descending=True)
        agent_ranks = torch.zeros_like(agent_scores, dtype=torch.long)
        for b in range(batch_size):
            agent_ranks[b][agent_scores_indices[b]] = torch.arange(num_trajs, device=device)

        print("\n----- Heuristic DPO V3 样本信息 -----")
        for i in range(batch_size):
            win_original_idx = win_idx[i].item()
            lose_original_idx = lose_idx[i].item()

            log_reward_win_val = win_rewards[i].item() # Already named correctly
            log_reward_lose_val = lose_rewards[i].item() # Already named correctly

            delta_val_print = delta_all_print[i].item()
            dpo_loss_val_print = dpo_loss_per_sample_all_print[i].item()

            win_agent_score_val = agent_scores[i, win_original_idx].item()
            win_agent_rank_val = agent_ranks[i, win_original_idx].item() + 1
            lose_agent_score_val = agent_scores[i, lose_original_idx].item()
            lose_agent_rank_val = agent_ranks[i, lose_original_idx].item() + 1

            print(f"样本 {i+1}:")
            print(f"  选定 Pair (orig): win={win_original_idx}, lose={lose_original_idx}")
            print(f"  Win Selection: Max gt_final_score among K samples (local idx {win_local_idx[i].item()})")
            print(f"  Lose Selection: 2nd Max gt_final_score among K samples (local idx {lose_local_idx[i].item()})")

            print(f"  LogR(Win) = {log_reward_win_val:.6f} (Agent Score: {win_agent_score_val:.4f}, Rank: {win_agent_rank_val})")
            print(f"  LogR(Lose) = {log_reward_lose_val:.6f} (Agent Score: {lose_agent_score_val:.4f}, Rank: {lose_agent_rank_val})")

            if config.use_ref_model:
                 ref_log_win_val_print = ref_log_win[i].item() # From DPO calculation part
                 ref_log_lose_val_print = ref_log_lose[i].item()
                 log_win_model_val_print = log_win_model[i].item()
                 log_lose_model_val_print = log_lose_model[i].item()
                 log_win_diff_val_print = log_win_diff[i].item()
                 log_lose_diff_val_print = log_lose_diff[i].item()
                 print(f"  DPO(ref): ref_log_win={ref_log_win_val_print:.4f}, ref_log_lose={ref_log_lose_val_print:.4f}, "
                       f"log_win_model={log_win_model_val_print:.4f}, log_lose_model={log_lose_model_val_print:.4f}, "
                       f"log_win_diff={log_win_diff_val_print:.4f}, log_lose_diff={log_lose_diff_val_print:.4f}, "
                       f"delta={delta_val_print:.4f}, dpo_loss={dpo_loss_val_print:.4f}")
            else:
                print(f"  DPO: delta={delta_val_print:.4f}, dpo_loss={dpo_loss_val_print:.4f}")
            print("-----\n")

            # --- 可视化 ---
            save_dir = "/mnt/vdb1/shuyao.shang/data/navsim_workspace/extra_data/tmp"
            os.makedirs(save_dir, exist_ok=True)

            # Get trajectory data for plotting
            num_steps = cluster_centers.shape[1] # Used for reshaping if not already done
            # Get cluster_centers in [N_traj, Steps, 3] for easy indexing
            all_anchor_trajs = predictions["cluster_centers"] # Should be [num_trajs, num_steps, 3]

            win_trajectory_np = all_anchor_trajs[win_original_idx].cpu().numpy()
            lose_trajectory_np = all_anchor_trajs[lose_original_idx].cpu().numpy()
            human_trajectory_np = targets["trajectory"][i].cpu().numpy()

            win_x, win_y = win_trajectory_np[:, 0], win_trajectory_np[:, 1]
            lose_x, lose_y = lose_trajectory_np[:, 0], lose_trajectory_np[:, 1]
            human_x, human_y = human_trajectory_np[:, 0], human_trajectory_np[:, 1]

            plt.figure(figsize=(8, 8))
            plt.plot(win_x, win_y, 'g-o', label=f'Win (idx={win_original_idx}, logR={log_reward_win_val:.2f})')
            plt.plot(lose_x, lose_y, 'r-x', label=f'Lose (idx={lose_original_idx}, logR={log_reward_lose_val:.2f})')
            plt.plot(human_x, human_y, 'b--', label='Human GT')

            plt.plot(0, 0, 'ko', markersize=8, label='Ego Start')
            plt.title(f'Sample {i+1}: V3 - Win (Top1) vs Lose (Top2) Reward Trajectories')
            plt.xlabel('X (meters)')
            plt.ylabel('Y (meters)')
            plt.legend(fontsize='small')
            plt.grid(True)
            plt.axis('equal')

            caption_lines = [
                f"Sample {i+1}: Win={win_original_idx} (Top1 Reward), Lose={lose_original_idx} (Top2 Reward)",
                f"LogR(Win)={log_reward_win_val:.4f} (AS={win_agent_score_val:.4f}, Rk={win_agent_rank_val}), LogR(Lose)={log_reward_lose_val:.4f} (AS={lose_agent_score_val:.4f}, Rk={lose_agent_rank_val})",
            ]
            if config.use_ref_model:
                caption_lines.append(
                    f"DPO(ref): d_lw={log_win_diff_val_print:.4f}, d_ll={log_lose_diff_val_print:.4f}, delta={delta_val_print:.4f}, loss={dpo_loss_val_print:.4f}"
                )
            else:
                caption_lines.append(f"DPO: delta={delta_val_print:.4f}, loss={dpo_loss_val_print:.4f}")

            caption = "\n".join(caption_lines)
            plt.figtext(0.5, 0.01, caption, wrap=True, horizontalalignment='center', fontsize=8)
            plt.subplots_adjust(bottom=0.20) # Adjusted for caption

            filename = f"heuristic_dpo_v3_sample_{i+1}.png" # New prefix
            filepath = os.path.join(save_dir, filename)
            plt.savefig(filepath)
            plt.close()
        print("----- Heuristic DPO V3 样本信息结束 -----\n")
    return dpo_loss

def compute_imitation_based_rejected_dpo_loss(
        targets: Dict[str, torch.Tensor],
        policy_output: torch.Tensor,
        predictions: Dict[str, torch.Tensor],
        config: PolicyTransfuserConfig,
) -> torch.Tensor:
    """
    Imitation-Based Rejected Trajectory Selection DPO Loss
    
    选择策略:
    - 正样本: 选择PDMS分数最高的轨迹
    - 负样本: 选择最接近人类轨迹但PDMS分数低于0.3的轨迹
    
    Args:
        targets: 包含groundtruth轨迹和指标得分的字典
        policy_output: 模型预测的政策输出 [B, num_trajs]
        predictions: 包含预测轨迹和聚类中心的字典
        config: 配置对象
        
    Returns:
        DPO损失
    """
    import os
    import matplotlib.pyplot as plt
    import torch.nn.functional as F
    
    batch_size = policy_output.shape[0]
    num_trajs = policy_output.shape[1]
    device = policy_output.device
    epsilon = 1e-6
    
    # PDMS阈值 (负样本筛选标准)
    pdms_threshold = 0.3

    # --- 1. 计算所有轨迹的奖励 (Hybrid Score) ---
    target_metrics = targets['metric_scores'][:, -1]
    S_NC, S_DAC, S_EP, S_TTC, S_COMFORT = target_metrics.split(1, dim=1)
    S_NC = S_NC.squeeze(1).clamp(epsilon, 1.0)
    S_DAC = S_DAC.squeeze(1).clamp(epsilon, 1.0)
    S_EP = S_EP.squeeze(1).clamp(epsilon, 1.0)
    S_TTC = S_TTC.squeeze(1).clamp(epsilon, 1.0)
    S_COMFORT = S_COMFORT.squeeze(1).clamp(epsilon, 1.0)

    Bz = targets["trajectory"].shape[0]
    target_trajectory_tensor = targets["trajectory"]
    target_trajectory_flat = target_trajectory_tensor.reshape(Bz, -1).unsqueeze(1).float()

    cluster_centers = predictions["cluster_centers"]
    if cluster_centers.shape[0] != num_trajs:
        raise ValueError(f"Mismatch between policy_output dim 1 ({num_trajs}) and cluster_centers dim 0 ({cluster_centers.shape[0]})")

    cluster_centers_flat = cluster_centers.reshape(num_trajs, -1).unsqueeze(0).repeat(Bz, 1, 1).to(target_trajectory_flat.device)

    # 计算每个轨迹与人类GT轨迹的L2距离
    l2_distances_to_gt = torch.cdist(cluster_centers_flat, target_trajectory_flat, p=2).squeeze(-1)  # [B, num_trajs]
    
    score_targets = torch.softmax(-l2_distances_to_gt, dim=-1)

    w = config.reward_weight
    combined_term = 5 * S_TTC + 2 * S_COMFORT + 5 * S_EP
    with torch.no_grad():
        if w[0] == 0.0:
            gt_final_scores = (
                w[1] * torch.log(S_NC) +
                w[2] * torch.log(S_DAC) +
                w[3] * torch.log(combined_term.clamp(min=epsilon))
            )
        else:
            gt_final_scores = (
                w[0] * torch.log(score_targets.clamp(min=epsilon)) +
                w[1] * torch.log(S_NC) +
                w[2] * torch.log(S_DAC) +
                w[3] * torch.log(combined_term.clamp(min=epsilon))
            )
        gt_final_scores = gt_final_scores.detach()
    
    # 将奖励值转换为PDMS得分 (0-1之间)，用于筛选符合PDMS阈值的轨迹
    # 假设gt_final_scores经过归一化后可以近似表示PDMS得分
    pdms_scores = S_NC * S_DAC * combined_term / 12.0  # [B, num_trajs]
    
    # --- 2. 为每个批次选择正样本和负样本 ---
    best_rewards, best_indices = torch.max(gt_final_scores, dim=1)  # [B], [B]
    
    # 为每个批次创建掩码，标记满足条件的负样本: PDMS < threshold
    valid_negative_mask = pdms_scores < pdms_threshold  # [B, num_trajs]
    
    # 为每个样本创建一个结果存储
    win_idx = best_indices  # 正样本索引 [B]
    lose_idx = torch.zeros_like(win_idx)  # 负样本索引 [B]
    
    valid_batch_mask = torch.ones(batch_size, dtype=torch.bool, device=device)  # 记录有效样本
    
    for b in range(batch_size):
        # 获取当前批次满足条件的负样本
        valid_neg_indices = torch.where(valid_negative_mask[b])[0]
        
        # 如果没有满足条件的负样本，标记该批次为无效
        if len(valid_neg_indices) == 0:
            valid_batch_mask[b] = False
            continue
            
        # 从满足条件的轨迹中，选择与人类轨迹最接近的作为负样本
        distances_for_valid = l2_distances_to_gt[b, valid_neg_indices]
        closest_neg_local_idx = torch.argmin(distances_for_valid)
        lose_idx[b] = valid_neg_indices[closest_neg_local_idx]
    
    # 检查是否有足够的有效样本对
    valid_samples_count = valid_batch_mask.sum().item()
    if valid_samples_count == 0:
        # 如果没有有效样本，返回零损失
        return torch.tensor(0.0, device=device, requires_grad=policy_output.requires_grad)
    
    # 应用掩码，仅保留有效样本
    win_idx = win_idx[valid_batch_mask]  # [valid_B]
    lose_idx = lose_idx[valid_batch_mask]  # [valid_B]
    
    # 获取有效样本对应的奖励
    valid_batch_indices = torch.where(valid_batch_mask)[0]
    win_rewards = gt_final_scores[valid_batch_indices, win_idx]  # [valid_B]
    lose_rewards = gt_final_scores[valid_batch_indices, lose_idx]  # [valid_B]
    
    # --- 3. 计算 DPO Loss ---
    beta = config.dpo_beta
    gamma = config.dpo_gamma
    
    if config.use_ref_model:
        softmax_temperature = 1.0
        ref_log_probs = F.log_softmax(gt_final_scores / softmax_temperature, dim=-1)
        ref_log_win = ref_log_probs[valid_batch_indices, win_idx]
        ref_log_lose = ref_log_probs[valid_batch_indices, lose_idx].clamp(-8, 0)
        
        log_pi = F.log_softmax(policy_output, dim=-1)
        log_win_model = log_pi[valid_batch_indices, win_idx]
        log_lose_model = log_pi[valid_batch_indices, lose_idx].clamp(-8, 0)
        
        log_win_diff = log_win_model - ref_log_win
        log_lose_diff = log_lose_model - ref_log_lose
        delta = beta * (log_win_diff - log_lose_diff) - gamma
    else:
        log_pi = F.log_softmax(policy_output, dim=-1)
        log_win_model = log_pi[valid_batch_indices, win_idx]
        log_lose_model = log_pi[valid_batch_indices, lose_idx].clamp(-8, 0)
        delta = beta * (log_win_model - log_lose_model) - gamma
    
    # 计算并返回损失
    dpo_loss = -F.logsigmoid(delta).mean()
    
    # --- 4. 打印样本信息 (如果配置启用) ---
    if getattr(config, "print_imitation_based_dpo_samples", False):
        # 为打印准备完整批次的值
        
        print("\n----- Imitation-Based Rejected DPO 样本信息 -----")
        combined_term_pdms = (1 * S_EP + 5 * S_TTC + 2 * S_COMFORT) / 8.0
        pdms_scores = S_NC * S_DAC * combined_term_pdms  # [B, num_trajs]

        # 计算与人类轨迹的L2距离（如果还没有的话）
        if 'l2_distances_to_gt' not in locals():
            l2_distances_to_gt = torch.cdist(cluster_centers_flat, target_trajectory_flat, p=2).squeeze(-1)  # [B, num_trajs]

        # 只对有效样本计算统计信息
        if valid_batch_mask.any():
            valid_batch_indices_for_stats = torch.where(valid_batch_mask)[0]

            # Chosen trajectories stats (只对有效样本)
            chosen_pdms = pdms_scores[
                valid_batch_indices_for_stats, win_idx[valid_batch_indices_for_stats]]  # [valid_B]
            chosen_human_dist = l2_distances_to_gt[
                valid_batch_indices_for_stats, win_idx[valid_batch_indices_for_stats]]  # [valid_B]
            avg_chosen_pdms = chosen_pdms.mean().item()
            avg_chosen_human_dist = chosen_human_dist.mean().item()

            # Rejected trajectories stats (只对有效样本)
            rejected_pdms = pdms_scores[
                valid_batch_indices_for_stats, lose_idx[valid_batch_indices_for_stats]]  # [valid_B]
            rejected_human_dist = l2_distances_to_gt[
                valid_batch_indices_for_stats, lose_idx[valid_batch_indices_for_stats]]  # [valid_B]
            avg_rejected_pdms = rejected_pdms.mean().item()
            avg_rejected_human_dist = rejected_human_dist.mean().item()

            # All anchor trajectories stats (在整个批次上计算)
            all_pdms = pdms_scores.mean().item()  # 所有轨迹、所有批次的PDMS平均值
            all_human_dist = l2_distances_to_gt.mean().item()  # 所有轨迹、所有批次的距离平均值

        print("\n----- Heuristic DPO V2 样本信息 -----")

        # 打印批次统计信息
        if valid_batch_mask.any():
            print(f"批次统计信息 (基于 {valid_batch_mask.sum().item()} 个有效样本):")
            print(
                f"  Chosen Trajectories - 平均PDMS: {avg_chosen_pdms:.6f}, 平均Human距离: {avg_chosen_human_dist:.6f}")
            print(
                f"  Rejected Trajectories - 平均PDMS: {avg_rejected_pdms:.6f}, 平均Human距离: {avg_rejected_human_dist:.6f}")
            print(f"  All Anchor Trajectories - 平均PDMS: {all_pdms:.6f}, 平均Human距离: {all_human_dist:.6f}")
            print("-----")
        else:
            print("批次统计信息: 无有效样本")
            print("-----")

        print("----- Imitation-Based Rejected DPO 样本信息结束 -----\n")
    
    return dpo_loss

def compute_distance_based_rejected_dpo_loss(
        targets: Dict[str, torch.Tensor],
        policy_output: torch.Tensor,
        predictions: Dict[str, torch.Tensor],
        config: PolicyTransfuserConfig,
) -> torch.Tensor:
    """
    Distance-Based Rejected Trajectory Selection DPO Loss
    
    选择策略:
    - 正样本: 选择PDMS分数最高的轨迹
    - 负样本: 选择最接近正样本但PDMS分数低于0.3的轨迹
    
    Args:
        targets: 包含groundtruth轨迹和指标得分的字典
        policy_output: 模型预测的政策输出 [B, num_trajs]
        predictions: 包含预测轨迹和聚类中心的字典
        config: 配置对象
        
    Returns:
        DPO损失
    """
    import os
    import matplotlib.pyplot as plt
    import torch.nn.functional as F
    
    batch_size = policy_output.shape[0]
    num_trajs = policy_output.shape[1]
    device = policy_output.device
    epsilon = 1e-6
    
    # PDMS阈值 (负样本筛选标准)
    pdms_threshold = 0.3

    # --- 1. 计算所有轨迹的奖励 (Hybrid Score) 和 PDMS 分数 ---
    target_metrics = targets['metric_scores'][:, -1]
    S_NC, S_DAC, S_EP, S_TTC, S_COMFORT = target_metrics.split(1, dim=1)
    S_NC = S_NC.squeeze(1).clamp(epsilon, 1.0)
    S_DAC = S_DAC.squeeze(1).clamp(epsilon, 1.0)
    S_EP = S_EP.squeeze(1).clamp(epsilon, 1.0)
    S_TTC = S_TTC.squeeze(1).clamp(epsilon, 1.0)
    S_COMFORT = S_COMFORT.squeeze(1).clamp(epsilon, 1.0)

    Bz = targets["trajectory"].shape[0]
    target_trajectory_tensor = targets["trajectory"]
    target_trajectory_flat = target_trajectory_tensor.reshape(Bz, -1).unsqueeze(1).float()

    cluster_centers = predictions["cluster_centers"]
    if cluster_centers.shape[0] != num_trajs:
        raise ValueError(f"Mismatch between policy_output dim 1 ({num_trajs}) and cluster_centers dim 0 ({cluster_centers.shape[0]})")

    cluster_centers_flat = cluster_centers.reshape(num_trajs, -1).unsqueeze(0).repeat(Bz, 1, 1).to(target_trajectory_flat.device)

    # 计算每个轨迹与人类GT轨迹的L2距离
    l2_distances_to_gt = torch.cdist(cluster_centers_flat, target_trajectory_flat, p=2).squeeze(-1)  # [B, num_trajs]
    
    score_targets = torch.softmax(-l2_distances_to_gt, dim=-1)

    w = config.reward_weight
    combined_term = 5 * S_TTC + 2 * S_COMFORT + 5 * S_EP
    with torch.no_grad():
        if w[0] == 0.0:
            gt_final_scores = (
                w[1] * torch.log(S_NC) +
                w[2] * torch.log(S_DAC) +
                w[3] * torch.log(combined_term.clamp(min=epsilon))
            )
        else:
            gt_final_scores = (
                w[0] * torch.log(score_targets.clamp(min=epsilon)) +
                w[1] * torch.log(S_NC) +
                w[2] * torch.log(S_DAC) +
                w[3] * torch.log(combined_term.clamp(min=epsilon))
            )
        gt_final_scores = gt_final_scores.detach()
    
    # 计算 PDMS 得分 (NC × DAC × (5×EP+5×TTC+2×C) / 12)
    combined_term_pdms = (5 * S_EP + 5 * S_TTC + 2 * S_COMFORT) / 12.0
    pdms_scores = S_NC * S_DAC * combined_term_pdms  # [B, num_trajs]
    
    # --- 2. 为每个批次选择正样本和负样本 ---
    # 选择正样本：最高分的轨迹
    best_rewards, win_idx = torch.max(gt_final_scores, dim=1)  # [B], [B]
    
    # 准备用于存储结果的变量
    lose_idx = torch.zeros_like(win_idx)  # 负样本索引 [B]
    valid_batch_mask = torch.ones(batch_size, dtype=torch.bool, device=device)  # 记录有效样本
    
    # 计算所有轨迹相互之间的距离，用于找最接近正样本的轨迹
    # reshape cluster_centers方便计算轨迹间距离
    traj_data_orig = cluster_centers.reshape(num_trajs, -1)  # [num_trajs, D]
    
    for b in range(batch_size):
        # 获取当前批次的正样本索引
        win_traj_idx = win_idx[b].item()
        
        # 创建掩码，标记满足PDMS分数阈值的负样本
        pdms_mask = pdms_scores[b] < pdms_threshold  # [num_trajs]
        
        # 如果正样本的PDMS分数低于阈值，将其从负样本候选中排除
        pdms_mask[win_traj_idx] = False
        
        # 获取符合PDMS阈值的负样本索引
        valid_neg_indices = torch.where(pdms_mask)[0]
        
        # 如果没有满足条件的负样本，标记该批次为无效
        if len(valid_neg_indices) == 0:
            valid_batch_mask[b] = False
            continue
        
        # 获取正样本轨迹坐标
        win_traj_data = traj_data_orig[win_traj_idx].unsqueeze(0)  # [1, D]
        
        # 获取所有候选负样本轨迹的坐标
        candidate_neg_traj_data = traj_data_orig[valid_neg_indices]  # [num_valid_neg, D]
        
        # 计算所有候选负样本与正样本之间的距离
        distances_to_win = torch.cdist(win_traj_data, candidate_neg_traj_data, p=2).squeeze(0)  # [num_valid_neg]
        
        # 找出最接近正样本的负样本
        closest_neg_local_idx = torch.argmin(distances_to_win)
        lose_idx[b] = valid_neg_indices[closest_neg_local_idx]
    
    # 检查是否有足够的有效样本对
    valid_samples_count = valid_batch_mask.sum().item()
    if valid_samples_count == 0:
        # 如果没有有效样本，返回零损失
        return torch.tensor(0.0, device=device, requires_grad=policy_output.requires_grad)
    
    # 应用掩码，仅保留有效样本
    valid_batch_indices = torch.where(valid_batch_mask)[0]
    valid_win_idx = win_idx[valid_batch_mask]  # [valid_B]
    valid_lose_idx = lose_idx[valid_batch_mask]  # [valid_B]
    
    # 获取有效样本对应的奖励
    win_rewards = gt_final_scores[valid_batch_indices, valid_win_idx]  # [valid_B]
    lose_rewards = gt_final_scores[valid_batch_indices, valid_lose_idx]  # [valid_B]
    
    # --- 3. 计算 DPO Loss ---
    beta = config.dpo_beta
    gamma = config.dpo_gamma
    
    if config.use_ref_model:
        softmax_temperature = 1.0
        ref_log_probs = F.log_softmax(gt_final_scores / softmax_temperature, dim=-1)
        ref_log_win = ref_log_probs[valid_batch_indices, valid_win_idx]
        ref_log_lose = ref_log_probs[valid_batch_indices, valid_lose_idx].clamp(-8, 0)
        
        log_pi = F.log_softmax(policy_output, dim=-1)
        log_win_model = log_pi[valid_batch_indices, valid_win_idx]
        log_lose_model = log_pi[valid_batch_indices, valid_lose_idx].clamp(-8, 0)
        
        log_win_diff = log_win_model - ref_log_win
        log_lose_diff = log_lose_model - ref_log_lose
        delta = beta * (log_win_diff - log_lose_diff) - gamma
    else:
        log_pi = F.log_softmax(policy_output, dim=-1)
        log_win_model = log_pi[valid_batch_indices, valid_win_idx]
        log_lose_model = log_pi[valid_batch_indices, valid_lose_idx].clamp(-8, 0)
        delta = beta * (log_win_model - log_lose_model) - gamma
    
    # 计算并返回损失
    dpo_loss = -F.logsigmoid(delta).mean()
    
    # --- 4. 打印样本信息 (如果配置启用) ---
    if getattr(config, "print_distance_based_dpo_samples", False):
        # 为打印准备完整批次的值
        delta_all = torch.zeros(batch_size, device=device)
        delta_all[valid_batch_indices] = delta
        
        dpo_loss_per_sample_all = torch.zeros(batch_size, device=device)
        dpo_loss_per_sample_all[valid_batch_indices] = -F.logsigmoid(delta)
        
        # 计算模型对每个轨迹的评分和排名
        agent_scores = policy_output
        agent_scores_sorted, agent_scores_indices = torch.sort(agent_scores, dim=1, descending=True)
        agent_ranks = torch.zeros_like(agent_scores, dtype=torch.long)
        for b in range(batch_size):
            agent_ranks[b][agent_scores_indices[b]] = torch.arange(num_trajs, device=device)
        
        # 收集有效样本的delta值，用于记录到文件
        delta_mean = delta.mean().item()
        
        # 将平均delta值追加到文件
        delta_file_path = "/mnt/vdb1/shuyao.shang/data/navsim_workspace/vis/delta.txt"
        os.makedirs(os.path.dirname(delta_file_path), exist_ok=True)
        with open(delta_file_path, "a") as f:
            f.write(f"distance_based_dpo_loss: {delta_mean}\n")
        
        print("\n----- Distance-Based Rejected DPO 样本信息 -----")
        print(f"批次大小: {batch_size}, 有效样本数: {valid_samples_count}, 平均delta: {delta_mean:.4f}")
        
        for i, orig_idx in enumerate(valid_batch_indices.tolist()):
            win_original_idx = valid_win_idx[i].item()
            lose_original_idx = valid_lose_idx[i].item()
            
            log_reward_win_val = win_rewards[i].item()
            log_reward_lose_val = lose_rewards[i].item()
            
            delta_val = delta[i].item()
            dpo_loss_val = -F.logsigmoid(torch.tensor(delta_val)).item()
            
            win_agent_score_val = agent_scores[orig_idx, win_original_idx].item()
            win_agent_rank_val = agent_ranks[orig_idx, win_original_idx].item() + 1
            lose_agent_score_val = agent_scores[orig_idx, lose_original_idx].item()
            lose_agent_rank_val = agent_ranks[orig_idx, lose_original_idx].item() + 1
            
            # 计算各种指标用于打印
            win_pdms = pdms_scores[orig_idx, win_original_idx].item()
            lose_pdms = pdms_scores[orig_idx, lose_original_idx].item()
            
            # 计算轨迹间距离
            win_traj = traj_data_orig[win_original_idx].unsqueeze(0)  # [1, D]
            lose_traj = traj_data_orig[lose_original_idx].unsqueeze(0)  # [1, D]
            distance_win_to_lose = torch.cdist(win_traj, lose_traj, p=2).item()
            
            # 计算与人类轨迹的距离
            human_to_win_distance = l2_distances_to_gt[orig_idx, win_original_idx].item()
            human_to_lose_distance = l2_distances_to_gt[orig_idx, lose_original_idx].item()
            
            print(f"样本 {orig_idx+1}:")
            print(f"  选定 Pair: win={win_original_idx}, lose={lose_original_idx}")
            print(f"  Win Selection: 最高得分轨迹")
            print(f"  Lose Selection: 最接近正样本且PDMS < {pdms_threshold} 的轨迹")
            
            print(f"  LogR(Win) = {log_reward_win_val:.6f} (PDMS: {win_pdms:.4f}, "
                  f"距人类: {human_to_win_distance:.4f}, Agent评分: {win_agent_score_val:.4f}, 排名: {win_agent_rank_val})")
            print(f"  LogR(Lose) = {log_reward_lose_val:.6f} (PDMS: {lose_pdms:.4f}, "
                  f"距人类: {human_to_lose_distance:.4f}, 距Win: {distance_win_to_lose:.4f}, "
                  f"Agent评分: {lose_agent_score_val:.4f}, 排名: {lose_agent_rank_val})")
            
            if config.use_ref_model:
                ref_log_win_val = ref_log_win[i].item()
                ref_log_lose_val = ref_log_lose[i].item()
                log_win_model_val = log_win_model[i].item()
                log_lose_model_val = log_lose_model[i].item()
                log_win_diff_val = log_win_diff[i].item()
                log_lose_diff_val = log_lose_diff[i].item()
                print(f"  DPO(ref): ref_log_win={ref_log_win_val:.4f}, ref_log_lose={ref_log_lose_val:.4f}, "
                      f"log_win_model={log_win_model_val:.4f}, log_lose_model={log_lose_model_val:.4f}, "
                      f"log_win_diff={log_win_diff_val:.4f}, log_lose_diff={log_lose_diff_val:.4f}, "
                      f"delta={delta_val:.4f}, dpo_loss={dpo_loss_val:.4f}")
            else:
                print(f"  DPO: delta={delta_val:.4f}, dpo_loss={dpo_loss_val:.4f}")
            print("-----")
            
            # --- 可视化 ---
            save_dir = "/mnt/vdb1/shuyao.shang/data/navsim_workspace/extra_data/tmp"
            os.makedirs(save_dir, exist_ok=True)
            
            # 获取轨迹数据用于绘图
            all_anchor_trajs = predictions["cluster_centers"]
            
            win_trajectory_np = all_anchor_trajs[win_original_idx].cpu().numpy()
            lose_trajectory_np = all_anchor_trajs[lose_original_idx].cpu().numpy()
            human_trajectory_np = targets["trajectory"][orig_idx].cpu().numpy()
            
            win_x, win_y = win_trajectory_np[:, 0], win_trajectory_np[:, 1]
            lose_x, lose_y = lose_trajectory_np[:, 0], lose_trajectory_np[:, 1]
            human_x, human_y = human_trajectory_np[:, 0], human_trajectory_np[:, 1]
            
            plt.figure(figsize=(8, 8))
            plt.plot(win_x, win_y, 'g-o', label=f'Win (idx={win_original_idx}, PDMS={win_pdms:.2f})')
            plt.plot(lose_x, lose_y, 'r-x', label=f'Lose (idx={lose_original_idx}, PDMS={lose_pdms:.2f})')
            plt.plot(human_x, human_y, 'b--', label='Human GT')
            
            plt.plot(0, 0, 'ko', markersize=8, label='Ego Start')
            plt.title(f'Sample {orig_idx+1}: Distance-Based Rejected DPO Trajectories')
            plt.xlabel('X (meters)')
            plt.ylabel('Y (meters)')
            plt.legend(fontsize='small')
            plt.grid(True)
            plt.axis('equal')
            
            caption_lines = [
                f"Sample {orig_idx+1}: Win={win_original_idx} (最高得分), Lose={lose_original_idx} (最接近Win且PDMS<{pdms_threshold})",
                f"LogR(Win)={log_reward_win_val:.4f} (PDMS={win_pdms:.4f}), LogR(Lose)={log_reward_lose_val:.4f} (PDMS={lose_pdms:.4f})",
                f"Dist(Win,Lose)={distance_win_to_lose:.2f}, Dist(Human,Win)={human_to_win_distance:.2f}, Dist(Human,Lose)={human_to_lose_distance:.2f}",
            ]
            if config.use_ref_model:
                caption_lines.append(
                    f"DPO(ref): d_lw={log_win_diff_val:.4f}, d_ll={log_lose_diff_val:.4f}, delta={delta_val:.4f}, loss={dpo_loss_val:.4f}"
                )
            else:
                caption_lines.append(f"DPO: delta={delta_val:.4f}, loss={dpo_loss_val:.4f}")
            
            caption = "\n".join(caption_lines)
            plt.figtext(0.5, 0.01, caption, wrap=True, horizontalalignment='center', fontsize=8)
            plt.subplots_adjust(bottom=0.25)
            
            filename = f"distance_based_dpo_sample_{orig_idx+1}.png"
            filepath = os.path.join(save_dir, filename)
            plt.savefig(filepath)
            plt.close()
        
        print(f"有效样本率: {valid_samples_count/batch_size:.2%}")
        print("----- Distance-Based Rejected DPO 样本信息结束 -----\n")
    
    return dpo_loss