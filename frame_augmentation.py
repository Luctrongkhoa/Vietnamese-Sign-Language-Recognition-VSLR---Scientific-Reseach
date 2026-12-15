import pandas as pd
import pickle
import numpy as np
import re
import random
from data_augmentation import tensor_to_dictionary, dictionary_to_depth_map
from normalization.body_normalization import normalize_single_dict as normalize_single_body_dict, BODY_IDENTIFIERS
from normalization.hand_normalization import normalize_single_dict as normalize_single_hand_dict, HAND_IDENTIFIERS as BASE_HAND_IDENTIFIERS

ALL_INTERNAL_IDENTIFIERS = BODY_IDENTIFIERS + \
                           [f"{name}_0" for name in BASE_HAND_IDENTIFIERS] + \
                           [f"{name}_1" for name in BASE_HAND_IDENTIFIERS]

def safe_parse_list_fast(s):
    """
    Quét và bóc tách tọa độ siêu tốc bằng Regex FindAll.
    Tự động 'chữa lành' và tách các số bị dính liền nhau (VD: 0.640.594 -> 0.64 và 0.594)
    """
    if pd.isna(s) or s == "": return []
    # Thuật toán tìm mọi số thực, bất chấp việc thiếu dấu phẩy
    matches = re.findall(r'[-+]?\d*\.\d+(?:[eE][-+]?\d+)?|[-+]?\d+', str(s))
    return [float(x) for x in matches]

def expand_middle_frames_alternate(frame_data):
    # Ép về List để tránh lỗi Numpy Broadcast (operands could not be broadcast)
    frame_data = list(frame_data)
    current_frames = len(frame_data)
    if current_frames == 0:
        return frame_data
    start_idx = current_frames // 3
    end_idx = 2 * (current_frames // 3)
    before_middle = frame_data[:start_idx]
    middle_frames = frame_data[start_idx:end_idx]
    after_middle = frame_data[end_idx:]
    expanded_middle = []
    for frame in middle_frames:
        expanded_middle.extend([frame, frame])
    return before_middle + expanded_middle + after_middle

def double_after_every_two_frames(frame_data):
    # Ép về List để tránh lỗi Toán học ma trận
    frame_data = list(frame_data)
    if len(frame_data) == 0:
        return frame_data
    expanded_frames = []
    for i in range(len(frame_data)):
        expanded_frames.append(frame_data[i])
        if (i + 1) % 2 == 0:
            expanded_frames.append(frame_data[i])
    return expanded_frames

def expand_normalize_and_save(input_csv, output_pkl_file, label_shift=0):
    print(f"\n========================================")
    print(f"Bắt đầu xử lý Augment thời gian cho: {input_csv}")
    
    df = pd.read_csv(input_csv)
    
    # Đồng bộ tên cột
    df.columns = [item.replace("_left_", "_0_").replace("_right_", "_1_") for item in list(df.columns)]
    
    # Đệm cột cổ
    if "neck_X" not in df.columns:
        df["neck_X"] = ""
        df["neck_Y"] = ""

    label_col = "labels" if "labels" in df.columns else "label"
    final_dataset = []

    for index, row in df.iterrows():
        if (index + 1) % 500 == 0 or index == 0:
            print(f"Đang xử lý dòng {index + 1}/{len(df)}...")
        
        leftEar_X_list = safe_parse_list_fast(row.get("leftEar_X", ""))
        num_frames = len(leftEar_X_list)
        if num_frames == 0: continue

        depth_map = np.empty(shape=(num_frames, len(ALL_INTERNAL_IDENTIFIERS), 2))

        for i, identifier in enumerate(ALL_INTERNAL_IDENTIFIERS):
            x_list = safe_parse_list_fast(row.get(identifier + "_X", ""))
            y_list = safe_parse_list_fast(row.get(identifier + "_Y", ""))
            
            x_arr = np.array(x_list) if len(x_list) > 0 else np.zeros(num_frames)
            y_arr = np.array(y_list) if len(y_list) > 0 else np.zeros(num_frames)
            
            if len(x_arr) < num_frames: x_arr = np.pad(x_arr, (0, num_frames - len(x_arr)))
            elif len(x_arr) > num_frames: x_arr = x_arr[:num_frames]
            
            if len(y_arr) < num_frames: y_arr = np.pad(y_arr, (0, num_frames - len(y_arr)))
            elif len(y_arr) > num_frames: y_arr = y_arr[:num_frames]

            depth_map[:, i, 0] = x_arr
            depth_map[:, i, 1] = y_arr

        depth_map_dict = tensor_to_dictionary(depth_map)
        label = int(row[label_col]) - label_shift

        original_dict = depth_map_dict
        middle_expanded_dict = {k: expand_middle_frames_alternate(v) for k, v in depth_map_dict.items()}
        double_expanded_dict = {k: double_after_every_two_frames(v) for k, v in depth_map_dict.items()}

        for data_dict in [original_dict, middle_expanded_dict, double_expanded_dict]:
            normalized_dict = normalize_single_body_dict(data_dict)
            normalized_dict = normalize_single_hand_dict(normalized_dict)
            final_array = dictionary_to_depth_map(normalized_dict)
            final_dataset.append((final_array, label))

    print(f"Đang đóng gói {len(final_dataset)} mẫu (đã gấp 3 lần) vào file Pickle. Đợi xíu...")
    with open(output_pkl_file, 'wb') as f:
        pickle.dump(final_dataset, f)
    print("Hoàn tất!")

def sanity_check_pkl(pkl_file):
    print(f"\n--- KIỂM TRA AN TOÀN FILE: {pkl_file} ---")
    with open(pkl_file, 'rb') as f:
        data = pickle.load(f)
    if len(data) == 0:
        print("CẢNH BÁO: File rỗng!")
        return
        
    sample_idx = random.randint(0, len(data) - 1)
    tensor, label = data[sample_idx]
    
    print(f"Số lượng mẫu (sau khi Augment): {len(data)}")
    print(f"Kích thước 1 Tensor mẫu: {tensor.shape}")
    
    hand_start_idx = len(BODY_IDENTIFIERS)
    hand_sum = np.sum(np.abs(tensor[:, hand_start_idx:, :]))
    
    if hand_sum == 0.0:
        print("❌ LỖI: Bàn Tay đang bị mất (Toàn số 0.0)!")
    else:
        print("✅ TUYỆT VỜI: Bàn Tay đã được bắt thành công!")
    print("--------------------------------------------------")

if __name__ == "__main__":
    FIXED_LABEL_SHIFT = 0
    
    # Input chính là file augmented xịn sò của bạn
    input_csv = "vsl_data/data/vsl_train_augmented.csv"
    output_pkl = "vsl_data/data/vsl_train_final_augmented.pkl"
    
    expand_normalize_and_save(input_csv, output_pkl, label_shift=FIXED_LABEL_SHIFT)
    sanity_check_pkl(output_pkl)