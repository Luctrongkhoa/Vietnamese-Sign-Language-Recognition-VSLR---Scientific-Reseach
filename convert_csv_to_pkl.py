import pandas as pd
import pickle
import numpy as np
import re
import random
from data_augmentation import tensor_to_dictionary, dictionary_to_depth_map
from normalization.body_normalization import normalize_single_dict as normalize_single_body_dict, BODY_IDENTIFIERS
from normalization.hand_normalization import normalize_single_dict as normalize_single_hand_dict, HAND_IDENTIFIERS as BASE_HAND_IDENTIFIERS

# Tạo danh sách chuẩn với _0 và _1 để khớp hoàn toàn với file CSV và Normalize
ALL_IDENTIFIERS = BODY_IDENTIFIERS + \
                  [f"{name}_0" for name in BASE_HAND_IDENTIFIERS] + \
                  [f"{name}_1" for name in BASE_HAND_IDENTIFIERS]

def safe_parse_list_fast(s):
    """
    Dùng Regex để bóc tách số liệu siêu tốc, loại bỏ rác (tensor, array, dấu ngoặc).
    Nhanh hơn cách dùng .replace() thủ công hàng chục lần.
    """
    if pd.isna(s) or s == "": return []
    # Chỉ giữ lại số, dấu phẩy, dấu chấm, dấu trừ và e/E (cho số thực khoa học)
    s = re.sub(r'[^0-9,.\-eE]', '', str(s))
    if not s: return []
    return [float(x) for x in s.split(',') if x]

def process_csv_to_pkl(csv_file, output_pkl_file, label_shift=1):
    print(f"\n========================================")
    print(f"Bắt đầu xử lý file: {csv_file}")
    df = pd.read_csv(csv_file)
    
    # 1. ĐỒNG BỘ TÊN CỘT: Chuyển _left_/_right_ sang _0_/_1_ để không bị mất dữ liệu tay
    df.columns = [item.replace("_left_", "_0_").replace("_right_", "_1_") for item in list(df.columns)]
    
    # 2. XỬ LÝ CỘT NECK (CỔ): Điền chuỗi rỗng "" để nó tự pad thành mảng 0.0 đều nhau, không bị lệch frame
    if "neck_X" not in df.columns:
        df["neck_X"] = ""
        df["neck_Y"] = ""

    # 3. KIỂM TRA TÊN CỘT NHÃN (Tránh crash nếu tên cột là 'label' thay vì 'labels')
    label_col = "labels" if "labels" in df.columns else "label"

    final_dataset = []

    for index, row in df.iterrows():
        if (index + 1) % 500 == 0 or index == 0:
            print(f"Đang xử lý dòng {index + 1}/{len(df)}...")
        
        # Dùng leftEar để làm thước đo số lượng frame gốc của video
        leftEar_X_list = safe_parse_list_fast(row.get("leftEar_X", ""))
        num_frames = len(leftEar_X_list)
        
        if num_frames == 0: 
            continue # Bỏ qua các dòng lỗi không có frame nào

        depth_map = np.empty(shape=(num_frames, len(ALL_IDENTIFIERS), 2))

        for i, identifier in enumerate(ALL_IDENTIFIERS):
            x_list = safe_parse_list_fast(row.get(identifier + "_X", ""))
            y_list = safe_parse_list_fast(row.get(identifier + "_Y", ""))
            
            x_arr = np.array(x_list) if len(x_list) > 0 else np.zeros(num_frames)
            y_arr = np.array(y_list) if len(y_list) > 0 else np.zeros(num_frames)
            
            # Cân bằng (pad/cắt) số lượng frame cho khớp với num_frames
            if len(x_arr) < num_frames: x_arr = np.pad(x_arr, (0, num_frames - len(x_arr)))
            elif len(x_arr) > num_frames: x_arr = x_arr[:num_frames]
            
            if len(y_arr) < num_frames: y_arr = np.pad(y_arr, (0, num_frames - len(y_arr)))
            elif len(y_arr) > num_frames: y_arr = y_arr[:num_frames]

            depth_map[:, i, 0] = x_arr
            depth_map[:, i, 1] = y_arr

        # Normalize offline ngay tại đây
        depth_map_dict = tensor_to_dictionary(depth_map)
        normalized_dict = normalize_single_body_dict(depth_map_dict)
        normalized_dict = normalize_single_hand_dict(normalized_dict)
        final_array = dictionary_to_depth_map(normalized_dict)
        
        # Lùi nhãn (Shift): Đảm bảo Train và Test luôn lùi giống nhau (ví dụ: 1-100 lùi thành 0-99)
        label = int(row[label_col]) - label_shift
        final_dataset.append((final_array, label))

    with open(output_pkl_file, 'wb') as f:
        pickle.dump(final_dataset, f)
    print(f"Hoàn tất! Đã lưu {len(final_dataset)} mẫu chuẩn vào {output_pkl_file}")

def sanity_check_pkl(pkl_file):
    """
    Hàm kiểm tra dữ liệu sau khi xuất để đảm bảo bàn tay KHÔNG bị xóa thành số 0.
    """
    print(f"\n--- KIỂM TRA AN TOÀN FILE: {pkl_file} ---")
    with open(pkl_file, 'rb') as f:
        data = pickle.load(f)
    
    if len(data) == 0:
        print("CẢNH BÁO ĐỎ: File rỗng!")
        return
        
    # Lấy ngẫu nhiên 1 mẫu để kiểm tra
    sample_idx = random.randint(0, len(data) - 1)
    tensor, label = data[sample_idx]
    
    print(f"Số lượng mẫu trong file: {len(data)}")
    print(f"Kích thước 1 Tensor mẫu (Frames, Landmarks, 2): {tensor.shape}")
    print(f"Nhãn (Label) của mẫu kiểm tra: {label}")
    
    # Kiểm tra xem dữ liệu bàn tay có bị rỗng (toàn số 0) không
    # Trong ALL_IDENTIFIERS, tay bắt đầu từ sau danh sách BODY_IDENTIFIERS
    hand_start_idx = len(BODY_IDENTIFIERS)
    hand_data = tensor[:, hand_start_idx:, :]
    
    # Tính tổng giá trị tuyệt đối của phần dữ liệu tay
    hand_sum = np.sum(np.abs(hand_data))
    
    if hand_sum == 0.0:
        print("❌ LỖI NGHIÊM TRỌNG: Dữ liệu Bàn Tay đang bị mất (Toàn số 0.0)!")
    else:
        print("✅ TUYỆT VỜI: Dữ liệu Bàn Tay đã được bắt thành công, tọa độ sắc nét!")
    print("--------------------------------------------------")


if __name__ == "__main__":
    # 1. Định nghĩa mức lùi nhãn cố định
    # Nếu file CSV của bạn có nhãn từ 1 đến 100, hãy để SHIFT = 1 để mô hình PyTorch hiểu từ 0 đến 99
    # Nếu file CSV đã đánh số từ 0 đến 99 rồi, hãy đổi SHIFT = 0
    FIXED_LABEL_SHIFT = 0
    
    # 2. Xử lý dữ liệu (Thay đổi tên file cho đúng với thư mục data của bạn)
    # File Train
    process_csv_to_pkl("vsl_data/data/vsl_train.csv", "vsl_data/data/vsl_train.pkl", label_shift=FIXED_LABEL_SHIFT)
    sanity_check_pkl("vsl_data/data/vsl_train.pkl")
    
    # File Test
    process_csv_to_pkl("vsl_data/data/vsl_test.csv", "vsl_data/data/vsl_test.pkl", label_shift=FIXED_LABEL_SHIFT)
    sanity_check_pkl("vsl_data/data/vsl_test.pkl")

    # File Val
    process_csv_to_pkl("vsl_data/data/vsl_val.csv", "vsl_data/data/vsl_val.pkl", label_shift=FIXED_LABEL_SHIFT)
    sanity_check_pkl("vsl_data/data/vsl_val.pkl")



# Mở file pkl của bạn
with open("data/WLASL100_train_25fps.pkl", "rb") as f:
    data = pickle.load(f)

# Lấy thử video đầu tiên
tensor, label = data[0]

# Ở mô hình SPOTER, 27 điểm đầu là BODY, các điểm sau là TAY.
# Ta tính tổng các tọa độ tay để xem nó có bị = 0.0 hay không.
hand_sum = np.sum(np.abs(tensor[:, 27:, :]))

if hand_sum > 0:
    print(f"✅ CHÚC MỪNG! Dữ liệu khớp 100%. Bàn tay đã có dữ liệu thực (Tổng = {hand_sum}).")
else:
    print("❌ LỖI: Bàn tay vẫn bị mất dữ liệu (Toàn số 0).")