import pandas as pd
import random
import numpy as np
import re
import torch
from augmentations import augment_rotate, augment_shear, augment_arm_joint_rotate, augment_rotate_hands_around_wrist
from normalization.body_normalization import BODY_IDENTIFIERS
from normalization.hand_normalization import HAND_IDENTIFIERS
from normalization.body_normalization import normalize_single_dict as normalize_single_body_dict
from normalization.hand_normalization import normalize_single_dict as normalize_single_hand_dict

# Define HAND_IDENTIFIERS for both hands
HAND_IDENTIFIERS = [id + "_0" for id in HAND_IDENTIFIERS] + [id + "_1" for id in HAND_IDENTIFIERS]

def safe_parse_list_fast(s):
    """Dùng Regex để bóc tách số liệu siêu tốc (Sửa lỗi số 3)"""
    if pd.isna(s) or s == "": return []
    s = re.sub(r'[^0-9,.\-eE]', '', str(s))
    if not s: return []
    return [float(x) for x in s.split(',') if x]

def load_dataset(file_location: str):
    """
    Read a CSV file and convert it into depth maps for augmentation.
    """
    df = pd.read_csv(file_location, encoding="utf-8")
    df.columns = [item.replace("_left_", "_0_").replace("_right_", "_1_") for item in list(df.columns)]
    
    data = []
    labels = df["labels"].to_list()
    
    # Sửa lỗi số 4: Lấy thông số video an toàn (có thì lấy, không có thì dùng mặc định)
    video_fps = df.get("video_fps", [25] * len(df)).to_list()
    video_size_width = df.get("video_size_width", [1280] * len(df)).to_list()
    video_size_height = df.get("video_size_height", [720] * len(df)).to_list()

    print("Đang nạp dữ liệu siêu tốc vào RAM...")
    for index, row in df.iterrows():
        # Lấy leftEar làm chuẩn số lượng frame
        leftEar_X_list = safe_parse_list_fast(row.get("leftEar_X", ""))
        num_frames = len(leftEar_X_list)
        
        if num_frames == 0: continue

        current_row = np.empty(shape=(num_frames, len(BODY_IDENTIFIERS + HAND_IDENTIFIERS), 2))

        for idx, identifier in enumerate(BODY_IDENTIFIERS + HAND_IDENTIFIERS):
            # Sửa lỗi số 2 (Cột Cổ): Nếu thiếu cột, tự động sinh mảng 0.0 có độ dài khớp num_frames
            x_list = safe_parse_list_fast(row.get(identifier + "_X", ""))
            y_list = safe_parse_list_fast(row.get(identifier + "_Y", ""))
            
            x_arr = np.array(x_list) if len(x_list) > 0 else np.zeros(num_frames)
            y_arr = np.array(y_list) if len(y_list) > 0 else np.zeros(num_frames)
            
            # Cân bằng padding
            if len(x_arr) < num_frames: x_arr = np.pad(x_arr, (0, num_frames - len(x_arr)))
            elif len(x_arr) > num_frames: x_arr = x_arr[:num_frames]
            if len(y_arr) < num_frames: y_arr = np.pad(y_arr, (0, num_frames - len(y_arr)))
            elif len(y_arr) > num_frames: y_arr = y_arr[:num_frames]

            current_row[:, idx, 0] = x_arr
            current_row[:, idx, 1] = y_arr

        data.append(current_row)

    return df, data, labels, video_fps, video_size_width, video_size_height

def tensor_to_dictionary(landmarks_tensor: np.ndarray) -> dict:
    output = {}
    for landmark_index, identifier in enumerate(BODY_IDENTIFIERS + HAND_IDENTIFIERS):
        output[identifier] = landmarks_tensor[:, landmark_index]
    return output

def dictionary_to_depth_map(landmarks_dict: dict) -> np.ndarray:
    # Lấy số frame dựa trên key đầu tiên để tránh lỗi KeyError
    first_key = list(landmarks_dict.keys())[0]
    num_frames = len(landmarks_dict[first_key])
    
    output = np.empty(shape=(num_frames, len(BODY_IDENTIFIERS + HAND_IDENTIFIERS), 2))
    
    for landmark_index, identifier in enumerate(BODY_IDENTIFIERS + HAND_IDENTIFIERS):
        # Ép kiểu về numpy array để dùng Slicing (nhát cắt) siêu tốc
        data = np.array(landmarks_dict[identifier]) 
        
        # Slicing: Lấy toàn bộ cột 0 (X) và cột 1 (Y)
        output[:, landmark_index, 0] = data[:, 0]
        output[:, landmark_index, 1] = data[:, 1]
        
    return output

def augment_depth_map(depth_map, num_augmentations=3, threshold=0.5):
    # (Đoạn này giữ nguyên logic của bạn, chỉ thêm lời khuyên hạ num_augmentations xuống để tránh nặng file)
    augmented_versions = []
    depth_map_dict = tensor_to_dictionary(depth_map)

    for _ in range(num_augmentations):
        aug_dict = depth_map_dict.copy()

        if random.random() < threshold:
            aug_dict = augment_rotate(aug_dict, (-13, 13))
        if random.random() < threshold:
            aug_dict = augment_shear(aug_dict, "perspective", (0, 0.1))
        if random.random() < threshold:
            aug_dict = augment_shear(aug_dict, "squeeze", (0, 0.15))
        if random.random() < threshold:
            aug_dict = augment_arm_joint_rotate(aug_dict, 0.3, (-4, 4))
        
        # Thêm điều kiện xác suất và truyền một góc ngẫu nhiên từ -15 đến 15 độ
        if random.random() < threshold:
            random_angle = random.uniform(-15, 15)
            aug_dict = augment_rotate_hands_around_wrist(aug_dict, random_angle)

        augmented_tensor = dictionary_to_depth_map(aug_dict)
        augmented_versions.append(augmented_tensor)

    return augmented_versions

def augment_and_save(input_csv, output_csv, num_augmentations=1):
    # Đã giảm num_augmentations mặc định xuống 1 để tránh file quá to
    df, data, labels, video_fps, video_size_width, video_size_height = load_dataset(input_csv)

    augmented_data = []
    augmented_labels = []
    augmented_video_fps = []
    augmented_video_size_width = []
    augmented_video_size_height = []

    print(f"Đang Augment {len(data)} video gốc...")
    for i, depth_map in enumerate(data):
        if (i + 1) % 100 == 0:
            print(f"Đã xử lý {i + 1}/{len(data)} videos")
            
        aug_versions = augment_depth_map(depth_map, num_augmentations=num_augmentations)
        augmented_data.extend(aug_versions)
        augmented_labels.extend([labels[i]] * len(aug_versions))
        augmented_video_fps.extend([video_fps[i]] * len(aug_versions))
        augmented_video_size_width.extend([video_size_width[i]] * len(aug_versions))
        augmented_video_size_height.extend([video_size_height[i]] * len(aug_versions))

    new_rows = []
    print("Đang đóng gói dữ liệu để lưu ra CSV...")
    for i, depth_map in enumerate(augmented_data):
        row = {}
        for idx, identifier in enumerate(BODY_IDENTIFIERS + HAND_IDENTIFIERS):
            # Ép về chuỗi list
            row[identifier + "_X"] = str(list(depth_map[:, idx, 0])).replace(' ', '')
            row[identifier + "_Y"] = str(list(depth_map[:, idx, 1])).replace(' ', '')

        row["labels"] = augmented_labels[i]
        # Không lưu lại FPS/Width/Height nếu nó không có ý nghĩa
        # row["video_fps"] = augmented_video_fps[i]
        
        new_rows.append(row)

    augmented_df = pd.DataFrame(new_rows)
    combined_df = pd.concat([df, augmented_df], ignore_index=True)
    combined_df.columns = [item.replace("_0_", "_left_").replace("_1_", "_right_") for item in combined_df.columns]

    combined_df.to_csv(output_csv, index=False)
    print(f"Hoàn tất! Dữ liệu tăng cường đã được lưu tại {output_csv}")

if __name__ == "__main__":
    input_csv = "vsl_data/data/vsl_train.csv"       
    output_csv = "vsl_data/data/vsl_train_augmented.csv"  
    # Bạn có thể chỉnh num_augmentations = 1 hoặc 2 tùy thuộc vào dung lượng ổ cứng
    augment_and_save(input_csv, output_csv, num_augmentations=1)