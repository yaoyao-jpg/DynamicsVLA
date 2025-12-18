import pickle

# 定义文件路径
data_path = '/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/data/navsim/processed_data/meta/navsim_emu_vla_256_144_test_pre_1s_w_navsim_lat_4s_size_128_num_8_w_bev_reg.pkl'
token_path = '/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/data/navsim/processed_data/meta/navsim_emu_vla_256_144_test_pre_1s_w_token.pkl'

# 加载数据
print("Loading data...")
with open(data_path, 'rb') as f:
    data = pickle.load(f)

print("Loading data with tokens...")
with open(token_path, 'rb') as f:
    data_w_token = pickle.load(f)

# 验证数据长度是否一致
assert len(data) == len(data_w_token), f"数据长度不一致: data({len(data)}) vs data_w_token({len(data_w_token)})"

# 将token添加到data中
print("Adding tokens to data...")
for i in range(len(data)):
    # 从data_w_token中获取token并添加到对应的data项中
    token_value = data_w_token[i].get("token")
    if token_value is not None:
        data[i]["token"] = token_value
    else:
        print(f"警告: data_w_token[{i}] 中没有找到 'token' 键")

# 保存回原始路径
print(f"Saving updated data to {data_path}...")
with open(data_path, 'wb') as f:
    pickle.dump(data, f)

print("完成！数据已保存到原始路径")