TRAIN_TEST_SPLIT=navtrain
CACHE_PATH=/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/data/navsim/metric_cache/trainval

python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_metric_caching.py \
train_test_split=$TRAIN_TEST_SPLIT \
cache.cache_path=$CACHE_PATH