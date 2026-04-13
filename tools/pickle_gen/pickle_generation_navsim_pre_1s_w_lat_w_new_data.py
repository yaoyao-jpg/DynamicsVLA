import os
import pickle
import numpy as np

# ========= 路径 =========
nuplan_sg_pkl = "/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/data/nuplan/processed_data/meta/nuplan_processed_data_w_lat_singapore.pkl"
out_pkl = "/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/data/navsim/processed_data/meta/navsim_emu_vla_256_144_trainval_pre_1s_lat_4s_new_singapore.pkl"

# ========= nuplan 归一化参数（旧）: 用于反归一化 =========
q01_old = np.array(
    [-0.015737286419245877,
     -0.13853771457343456,
     -0.1341007161638244],
    dtype=np.float32,
)
q99_old = np.array(
    [6.729303607290677,
     0.16240628856753858,
     0.1347760371865045],
    dtype=np.float32,
)
scale_old = q99_old - q01_old

# ========= navsim 归一化参数（新）: 用于重新归一化 =========
q01_new = np.array(
    [-0.01789146974507183,
     -0.19088272509455573,
     -0.1892357842470911],
    dtype=np.float32,
)
q99_new = np.array(
    [6.199554522088146,
     0.24262804072441968,
     0.1804889553518122],
    dtype=np.float32,
)
scale_new = q99_new - q01_new


def denorm_from_old(norm_arr: np.ndarray) -> np.ndarray:
    """
    nuplan 风格归一化:
        norm = 2 * (x - q01_old) / (q99_old - q01_old) - 1
    反归一化为真实 (x, y, yaw):
        x = ((norm + 1) / 2) * (q99_old - q01_old) + q01_old
    """
    return ((norm_arr + 1.0) / 2.0) * scale_old + q01_old


def renorm_to_new(real_arr: np.ndarray) -> np.ndarray:
    """
    navsim 风格归一化:
        norm_new = 2 * (x - q01_new) / (q99_new - q01_new) - 1
    """
    return 2.0 * (real_arr - q01_new) / scale_new - 1.0


print("loading:", nuplan_sg_pkl)
with open(nuplan_sg_pkl, "rb") as f:
    data = pickle.load(f)

print(f"原始新加坡样本数: {len(data)}")

new_data = []

for idx, item in enumerate(data):
    images = item["image"]          # list, 长度 T
    texts = item["text"]           # list, 长度 T
    action_all = item["action"]    # ndarray, (T, 8, 3)，目前是 nuplan 归一化后的 [-1,1]
    dynamic = item["dynamic"]      # ndarray, (T, 8)

    T = len(images)

    # 严格检查长度和形状一致性
    if len(texts) != T:
        raise ValueError(f"样本 {idx}: text 长度 {len(texts)} != image 长度 {T}")
    if action_all.shape[0] != T or action_all.shape[2] != 3:
        raise ValueError(f"样本 {idx}: action 形状 {action_all.shape} 不符合 (T, 8, 3)")
    if dynamic.shape[0] != T or dynamic.shape[1] != 8:
        raise ValueError(f"样本 {idx}: dynamic 形状 {dynamic.shape} 不符合 (T, 8)")

    # 取 ego 的 action：第 0 条轨迹 => (T, 3)
    action_ego = action_all[:, 0, :]  # (T, 3)

    total_windows_this_traj = 0

    # ===== 对 5 个 phase: 0,1,2,3,4 都构造 2Hz 子序列 =====
    for phase in range(5):
        # 10Hz -> 2Hz，下采样索引: phase, phase+5, phase+10, ...
        idx_2hz = list(range(phase, T, 5))
        N2 = len(idx_2hz)

        # 至少要 N2 >= 14 才能在该 phase 下生成一个合法 window（长度 12，且 s>=2 且有 pre_1s）
        if N2 < 14:
            continue  # 这个 phase 不够长，直接跳过

        images_2hz = [images[i] for i in idx_2hz]
        texts_2hz = [texts[i] for i in idx_2hz]
        action_2hz = action_ego[idx_2hz]   # (N2, 3)，nuplan 归一化
        dynamic_2hz = dynamic[idx_2hz]     # (N2, 8)

        # 合法窗口起点：s ∈ [2, N2-12]
        window_len = 12
        first_start = 2
        last_start = N2 - window_len  # inclusive
        if last_start < first_start:
            continue  # 理论上不会触发，因为 N2>=14 已保证 N2-12>=2

        for s in range(first_start, last_start + 1):
            e = s + window_len  # 不含 e，下标 s..e-1

            # 当前窗口的 main 序列（nuplan 归一化）
            cur_text = texts_2hz[s:e]      # 12
            cur_image = images_2hz[s:e]    # 12
            cur_action_nu = action_2hz[s:e]   # (12, 3)
            cur_dynamic = dynamic_2hz[s:e]    # (12, 8)

            if len(cur_text) != window_len or len(cur_image) != window_len \
               or cur_action_nu.shape[0] != window_len or cur_dynamic.shape[0] != window_len:
                raise ValueError(
                    f"样本 {idx}, phase {phase}, window start {s}: window 长度不对，"
                    f"text={len(cur_text)}, image={len(cur_image)}, "
                    f"action={cur_action_nu.shape}, dynamic={cur_dynamic.shape}"
                )

            # pre_1s_*：i -> i-2，对窗口 [s, s+11] 来说 pre 在 [s-2, s+9]
            pre_s = s - 2
            pre_e = e - 2
            if pre_s < 0:
                raise ValueError(f"样本 {idx}, phase {phase}: pre_1s 起点 {pre_s} < 0")

            pre_text = texts_2hz[pre_s:pre_e]          # 12
            pre_image = images_2hz[pre_s:pre_e]        # 12
            pre_action_nu = action_2hz[pre_s:pre_e]    # (12, 3)

            if len(pre_text) != window_len or len(pre_image) != window_len \
               or pre_action_nu.shape[0] != window_len:
                raise ValueError(
                    f"样本 {idx}, phase {phase}, window start {s}: pre_1s 长度不对，"
                    f"pre_text={len(pre_text)}, pre_image={len(pre_image)}, "
                    f"pre_action={pre_action_nu.shape}"
                )

            # dyn_lat：对「这个 window 内」的 dynamic，取 index 3,5,7,9
            dyn_indices_in_win = [3, 5, 7, 9]  # 0-based
            dyn_segments = [cur_dynamic[i] for i in dyn_indices_in_win]  # 4 * (8,)
            dyn_lat = np.concatenate(dyn_segments, axis=0).astype(np.int32)  # (32,)

            # 反归一化 + 重新归一化：nuplan -> real -> navsim
            real_action = denorm_from_old(cur_action_nu.astype(np.float32))
            real_pre_action = denorm_from_old(pre_action_nu.astype(np.float32))

            cur_action_nav = renorm_to_new(real_action).astype(np.float32)
            pre_action_nav = renorm_to_new(real_pre_action).astype(np.float32)

            nav_item = {
                "text": cur_text,
                "image": cur_image,

                "action": cur_action_nav,           # (12, 3) navsim 归一化
                "pre_1s_text": pre_text,
                "pre_1s_image": pre_image,
                "pre_1s_action": pre_action_nav,    # (12, 3) navsim 归一化

                "dyn_lat": dyn_lat,                 # (32,)
            }

            new_data.append(nav_item)
            total_windows_this_traj += 1

    if total_windows_this_traj == 0:
        raise ValueError(
            f"样本 {idx}: 在所有 5 个 phase 下都没能产生任何合法 window，"
            f"请检查该轨迹长度或时间戳是否异常。"
        )

print("转换完成。")
print("  生成的 navsim 风格样本总数:", len(new_data))

os.makedirs(os.path.dirname(out_pkl), exist_ok=True)
with open(out_pkl, "wb") as f:
    pickle.dump(new_data, f, protocol=pickle.HIGHEST_PROTOCOL)

print("已保存到:", out_pkl)
