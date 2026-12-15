import pandas as pd
import pickle
import numpy as np
from data_augmentation import depth_map_to_dictionary, dictionary_to_depth_map
from normalization.body_normalization import normalize_single_dict as normalize_single_body_dict, BODY_IDENTIFIERS
from normalization.hand_normalization import normalize_single_dict as normalize_single_hand_dict, HAND_IDENTIFIERS as BASE_HAND_IDENTIFIERS

ALL_IDENTIFIERS = BODY_IDENTIFIERS + \
                  [f"{name}_0" for name in BASE_HAND_IDENTIFIERS] + \
                  [f"{name}_1" for name in BASE_HAND_IDENTIFIERS]

def safe_parse_list(s):
    """Hàm đọc chuỗi siêu tốc và tự động vá lỗi rác."""
    if pd.isna(s): return []
    s = str(s).strip("[]").replace('array(', '').replace('tensor(', '').replace(')', '').replace("'", "").replace('"', "")
    if not s: return []
    res = []
    for x in s.split(','):
        x = x.strip()
        if not x: continue
        if x.lower() in ['nan', 'inf', '-inf']: res.append(0.0)
        else:
            try: res.append(float(x))
            except ValueError: res.append(0.0)
    return res

def process_test_csv(csv_file, output_pkl_file):
    """Đọc CSV, làm sạch, Normalize và lưu ra file Pickle (KHÔNG augment)."""
    print(f"Bắt đầu xử lý tập Validation/Test: {csv_file}")
    df = pd.read_csv(csv_file)
    final_dataset = []

    for index, row in df.iterrows():
        if (index + 1) % 50 == 0 or index == 0:
            print(f"Processing row {index + 1}/{len(df)}")
        
        leftEar_X_list = safe_parse_list(row.get("leftEar_X", ""))
        num_frames = len(leftEar_X_list)
        
        if num_frames == 0: 
            print(f"Bỏ qua dòng {index + 1} do không có dữ liệu.")
            continue

        depth_map = np.empty(shape=(num_frames, len(ALL_IDENTIFIERS), 2))

        for i, identifier in enumerate(ALL_IDENTIFIERS):
            x_list = safe_parse_list(row.get(identifier + "_X", ""))
            y_list = safe_parse_list(row.get(identifier + "_Y", ""))
            
            x_arr = np.array(x_list) if len(x_list) > 0 else np.zeros(num_frames)
            y_arr = np.array(y_list) if len(y_list) > 0 else np.zeros(num_frames)
            
            if len(x_arr) < num_frames: x_arr = np.pad(x_arr, (0, num_frames - len(x_arr)))
            elif len(x_arr) > num_frames: x_arr = x_arr[:num_frames]
            
            if len(y_arr) < num_frames: y_arr = np.pad(y_arr, (0, num_frames - len(y_arr)))
            elif len(y_arr) > num_frames: y_arr = y_arr[:num_frames]

            depth_map[:, i, 0] = x_arr
            depth_map[:, i, 1] = y_arr

        # Normalize offline (Chỉ 1 phiên bản gốc, không tạo thêm bản middle hay double)
        depth_map_dict = depth_map_to_dictionary(depth_map)
        normalized_dict = normalize_single_body_dict(depth_map_dict)
        normalized_dict = normalize_single_hand_dict(normalized_dict)
        final_array = dictionary_to_depth_map(normalized_dict)
        
        final_dataset.append((final_array, row["labels"]))

    with open(output_pkl_file, 'wb') as f:
        pickle.dump(final_dataset, f)
    print(f"Hoàn tất! Đã lưu {len(final_dataset)} mẫu chuẩn vào {output_pkl_file}")

if __name__ == "__main__":
    # Đổi tên file ở đây để xử lý
    input_test_csv = "data/WLASL100_val_25fps.csv"       
    output_test_pkl = "data/WLASL100_val_25fps.pkl"  
    
    process_test_csv(input_test_csv, output_test_pkl)