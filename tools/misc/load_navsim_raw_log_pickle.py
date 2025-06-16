import os, pickle
pickle_path = '/mnt/nvme0n1p1/yingyan.li/repo/OmniSim/data/navsim/trainval_navsim_logs/trainval/2021.05.12.19.36.12_veh-35_00568_01168.pkl'
data = pickle.load(open(pickle_path, "rb"))
print("Done.")

