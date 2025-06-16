import os
import tarfile

# Path containing subdirectories with .tar files (e.g., 123, 345, 677)
SOURCE_DIR = "/home/airs-dataset/baai_datasets/98837ab50da227b916da82749e699729/observations"

# Destination path for extracted files
OUTPUT_DIR = "/share/project/yuqi.wang/datasets/robotics/agibot/observations"

def extract_tar_files(source_folder, target_folder):
    """
    Extracts all .tar files from source_folder into target_folder.
    """
    if not os.path.exists(target_folder):
        os.makedirs(target_folder)

    for file_name in os.listdir(source_folder):
        file_path = os.path.join(source_folder, file_name)
        
        if file_name.endswith(".tar") and os.path.isfile(file_path):
            print(f"Extracting {file_name} to {target_folder}")

            try:
                with tarfile.open(file_path, "r") as tar:
                    tar.extractall(path=target_folder)
                print(f"{file_name} extracted successfully")
            except Exception as e:
                print(f"Failed to extract {file_name}: {e}")

def batch_extract(source_dir, output_dir):
    """
    Iterates through all subdirectories in source_dir and extracts .tar files into corresponding subdirectories in output_dir.
    """
    for folder_name in os.listdir(source_dir):
        source_folder = os.path.join(source_dir, folder_name)
        target_folder = os.path.join(output_dir, folder_name)

        if os.path.isdir(source_folder):
            print(f"Processing folder: {folder_name}")
            extract_tar_files(source_folder, target_folder)

if __name__ == "__main__":
    batch_extract(SOURCE_DIR, OUTPUT_DIR)
    print("Extraction completed!")
