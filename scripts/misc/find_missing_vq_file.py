import os
import json

def collect_npy_files(root, strip_suffix=""):
    result = set()
    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            if fname.endswith(".npy"):
                name = fname.replace(strip_suffix, "") if strip_suffix else fname
                rel_dir = os.path.relpath(dirpath, root)
                rel_path = os.path.join(rel_dir, name)
                result.add(rel_path)
    return result

if __name__ == "__main__":
    original_dir = "/mnt/nvme0n1p1/yingyan.li/repo/OmniSim/data/navsim/processed_data/trainval_vq_codes"
    flipped_dir = "/mnt/nvme0n1p1/yingyan.li/repo/OmniSim/data/navsim/processed_data/trainval_vq_codes_flip"

    # 假设flipped文件名是加了"_flip"，就把它去掉再比对
    original_files = collect_npy_files(original_dir)
    flipped_files = collect_npy_files(flipped_dir, strip_suffix="_flip")

    missing_files = sorted(original_files - flipped_files)

    print(f"Missing {len(missing_files)} flipped files.")

    # 保存为 JSON
    json_path = "missing_flipped_files_2.json"
    with open(json_path, "w") as f:
        json.dump(missing_files, f, indent=2)

    print(f"Saved to {json_path}")
