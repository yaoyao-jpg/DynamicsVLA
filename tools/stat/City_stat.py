import os
import pickle
from collections import Counter, defaultdict

from tqdm import tqdm
import yaml
import csv

# 根目录
LOG_DIR = "/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/data/navsim/navsim_logs"
YAML_DIR = "/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/data/navsim/processed_data/scene_files/scene_filter"

# 每个 split 对应的 yaml 文件名
split2yaml = {
    "trainval": "navtrain.yaml",
    "test": "navtest.yaml",
}

# 用来记录 test split 下：token -> city(map_location)
token2city_test = {}

for split in ["test"]:
    split_dir = os.path.join(LOG_DIR, split)
    if not os.path.isdir(split_dir):
        raise ValueError(f"split dir {split_dir} not found")

    # === 读 yaml，拿到允许的 log_names 和 tokens ===
    yaml_path = os.path.join(YAML_DIR, split2yaml[split])
    with open(yaml_path, "r") as f:
        cfg = yaml.safe_load(f)

    allowed_log_names = set(cfg.get("log_names", []))
    allowed_tokens = set(cfg.get("tokens", []))

    print(f"\n========== processing split: {split} ==========")
    print(f"#allowed log_names: {len(allowed_log_names)}, #allowed tokens: {len(allowed_tokens)}")

    # 每个 split 单独一个 counter
    counter = Counter()

    # 遍历 pkl 文件
    for fname in tqdm(sorted(os.listdir(split_dir))):
        if not fname.endswith(".pkl"):
            continue

        fpath = os.path.join(split_dir, fname)
        with open(fpath, "rb") as f:
            data = pickle.load(f)

        # data: list[dict]
        for i, item in enumerate(data):
            if not isinstance(item, dict):
                continue

            log_name = item.get("log_name", None)
            token = item.get("token", None)

            # 只保留 log_name & token 都在 yaml 列表里的样本
            if (log_name not in allowed_log_names) or (token not in allowed_tokens):
                continue

            loc = item.get("map_location", None)
            if loc is None:
                # print(f"[WARN] {fname}[{i}] missing 'map_location'")
                continue

            counter[loc] += 1

            # 对于 test 额外记录 token -> city
            if split == "test":
                prev = token2city_test.get(token)
                if prev is not None and prev != loc:
                    # 理论上不会出现一个 token 属于两个城市，如果有就提示一下
                    print(f"[WARN] token {token} has multiple cities: {prev} vs {loc}")
                token2city_test[token] = loc

    # 打印当前 split 的统计结果
    print("\n===== 统计结果（按出现次数从高到低）=====")
    for loc, cnt in counter.most_common():
        print(f"{loc:30s} : {cnt}")
    print("=========================================")

# ============================================================
# 现在处理 CSV，计算 test 中每个 city 的 score 均值
# ============================================================

csv_path = "/mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei/exp/train_navsim_base_2dyna_1s_size_128_num_8_add_data_aug/2025.12.11.16.08.18/2025.12.11.16.09.29.csv"

city_score_sum = defaultdict(float)
city_score_cnt = defaultdict(int)

with open(csv_path, "r") as f:
    reader = csv.DictReader(f)
    for row in reader:
        token = row["token"].strip()

        # 只考虑在 test split 中出现过、且在 yaml tokens 里的那些 token
        city = token2city_test.get(token, None)
        if city is None:
            continue

        # 按需选择是否只保留 valid == True 的样本
        valid_str = row.get("valid", "True").strip()
        if valid_str.lower() == "false":
            continue

        score = float(row["score"])
        city_score_sum[city] += score
        city_score_cnt[city] += 1

print("\n===== test split：各 city 的 score 均值（只统计 valid=True 且在过滤列表中的 token）=====")
for city in sorted(city_score_sum.keys()):
    n = city_score_cnt[city]
    mean_score = city_score_sum[city] / n if n > 0 else float("nan")
    print(f"{city:30s} : n={n:4d}, mean_score={mean_score:.6f}")
print("=========================================")
