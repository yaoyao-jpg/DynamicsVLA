import h5py

# 打开 HDF5 文件（只读模式）
file_path = "/share/project/yuqi.wang/datasets/robotics/Dataset/fold_the_adult_shorts_neatly/train/episode_0.hdf5"  # 替换为你的 HDF5 文件路径
with h5py.File(file_path, "r") as f:
    # 列出文件中的所有数据集（键值）
    print("Keys in the HDF5 file:", list(f.keys()))
    
    # 读取某个数据集
    dataset_name = list(f.keys())[0]  # 获取第一个数据集名称
    dataset_name2 = list(f.keys())[1]  # 获取第二个数据集名称
    data = f[dataset_name2][:]  # 读取数据
    print(f"Dataset '{dataset_name}' content:\n", data)
    import pdb; pdb.set_trace()  # 进入调试模式