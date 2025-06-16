import pdb
import pickle

pickle_root = "/share/project/yuqi.wang/datasets/processed_data/meta"


# pickle_list = ['calvin_abc.pkl', 'calvin_abc1.pkl','calvin_abc2.pkl','calvin_abc3.pkl']
pickle_list = ['libero_all_norm.pkl', 'libero_all_norm_augshift.pkl']
result = []

for pickle_file in pickle_list:
    with open(f"{pickle_root}/{pickle_file}", "rb") as f:
        data = pickle.load(f)
    result.extend(data)
print(f"Total number of scenes: {len(result)}")
with open(f"{pickle_root}/libero_all_norm_aug.pkl", "wb") as f:
    pickle.dump(result, f)