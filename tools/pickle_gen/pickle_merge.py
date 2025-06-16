import pdb
import pickle

pickle_root = "/share/project/yuqi.wang/datasets/processed_data/meta"

# pickle_list = ['1x_2hz_192.pkl', 'droid_3views_2hz.pkl', 'rt1_all.pkl', 'bridgev2.pkl']

# pickle_prefix = ['1x views.','droid views.', 'rt1 views.', 'bridgev2 views.']

pickle_list = ['rt1_action.pkl', 'bridgev2_action.pkl']
pickle_prefix = ['rt1 views.', 'bridgev2 views.']
result = []

for pickle_file,name in zip(pickle_list,pickle_prefix):
    with open(f"{pickle_root}/{pickle_file}", "rb") as f:
        data = pickle.load(f)
    for scene in data:
        scene['text'] = name+scene['text']
    result.extend(data)
print(f"Total number of scenes: {len(result)}")
with open(f"{pickle_root}/robot_pretrain90k_v0.pkl", "wb") as f:
    pickle.dump(result, f)