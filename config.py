import os

# -----------------
# DATASET ROOTS
# -----------------
DATASET_DIR = '/home/dell/ltl/Data/dataset'
cifar_10_root = os.path.join(DATASET_DIR, 'cifar10')
cifar_100_root = os.path.join(DATASET_DIR, 'cifar100')
cub_root = os.path.join(DATASET_DIR, 'CUB')
aircraft_root = os.path.join(DATASET_DIR, 'fgvc-aircraft-2013b')
car_root = os.path.join(DATASET_DIR, 'cars')
herbarium_dataroot = os.path.join(DATASET_DIR, 'herbarium_19')
imagenet_root = os.path.join(DATASET_DIR, 'imagenet100')

# OSR Split dir
osr_split_dir = '/home/dell/ltl/SimGCD/data/ssb_splits'

# -----------------
# OTHER PATHS
# -----------------
exp_root = '/home/dell/ltl/SimGCD/dev_outputs' # All logs and checkpoints will be saved here