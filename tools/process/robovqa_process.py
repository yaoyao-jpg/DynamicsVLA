import os
import tensorflow as tf
from tqdm import tqdm

# Disable GPU usage
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

# Dataset paths
dataset_dir = "/share/project/yuqi.wang/datasets/robotics/RoboVQA"
output_dir = "/share/project/yuqi.wang/datasets/processed_data/robovqa" 

# Create the output directory if it doesn't exist
os.makedirs(output_dir, exist_ok=True)

# Get filepaths for training and validation TFRecord files
train_filepaths = tf.io.gfile.glob(os.path.join(dataset_dir, "tfrecord", "train", "*.tfrecord-*"))
val_filepaths = tf.io.gfile.glob(os.path.join(dataset_dir, "tfrecord", "val", "*.tfrecord-*"))

# Combine filepaths
all_filepaths = train_filepaths + val_filepaths

# Create the dataset
dataset = tf.data.TFRecordDataset(all_filepaths)

# Process each record in the dataset
for i, raw_record in enumerate(tqdm(dataset, desc="Processing TFRecords", unit="record")):
    # Parse the record as a SequenceExample
    example = tf.train.SequenceExample()
    example.ParseFromString(raw_record.numpy())

    # Extract images
    images = []
    for bl in example.feature_lists.feature_list.get('images').feature:
        code = bl.bytes_list.value[0]
        image = tf.image.decode_jpeg(code).numpy()
        images.append(image)

    # Extract the text
    text = example.feature_lists.feature_list.get("texts").feature[0].bytes_list.value[0].decode('utf-8')

    # Create a subdirectory for the video
    video_dir = os.path.join(output_dir, f"video_{i:05d}", 'images')  # Subfolder named as video_00000, video_00001, etc.
    os.makedirs(video_dir, exist_ok=True)

    # Save images in the subdirectory
    for j, image in enumerate(images):
        image_path = os.path.join(video_dir, f"frame_{j:04d}.jpg")  # Save images as frame_0000.jpg, frame_0001.jpg, etc.
        tf.keras.preprocessing.image.save_img(image_path, image)

    # Save the text as a file in the subdirectory
    text_path = os.path.join(output_dir, f"video_{i:05d}", "instructions.txt")
    with open(text_path, "w") as text_file:
        text_file.write(text)
