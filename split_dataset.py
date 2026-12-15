import pandas as pd
import numpy as np
from sklearn.utils import shuffle
import os

def smart_split_dataset(input_csv, train_csv, val_csv, test_csv):
    print(f"Đang đọc dữ liệu từ {input_csv}...")
    df = pd.read_csv(input_csv)
    
    # Xáo trộn toàn bộ dữ liệu trước khi chia
    df = shuffle(df, random_state=42)
    
    train_data = []
    val_data = []
    test_data = []
    
    # Phân nhóm theo từng Label (Từ vựng)
    grouped = df.groupby('labels')
    
    print(f"Đang phân bổ dữ liệu cho {len(grouped)} từ vựng...")
    
    for label, group in grouped:
        n_samples = len(group)
        
        # CHIẾN THUẬT CHIA THÔNG MINH
        if n_samples == 1:
            # Nếu chỉ có 1 video -> Bắt buộc cho vào Train để mô hình biết từ này
            train_data.append(group.iloc[0])
        elif n_samples == 2:
            # Nếu có 2 video -> 1 Train, 1 Val
            train_data.append(group.iloc[0])
            val_data.append(group.iloc[1])
        elif n_samples >= 3:
            # Nếu có >= 3 video -> Tỷ lệ 8:1:1
            n_val = max(1, int(n_samples * 0.1))
            n_test = max(1, int(n_samples * 0.1))
            n_train = n_samples - n_val - n_test
            
            for i in range(n_train):
                train_data.append(group.iloc[i])
            for i in range(n_train, n_train + n_val):
                val_data.append(group.iloc[i])
            for i in range(n_train + n_val, n_samples):
                test_data.append(group.iloc[i])

    # Chuyển lại thành DataFrame
    df_train = pd.DataFrame(train_data)
    df_val = pd.DataFrame(val_data)
    df_test = pd.DataFrame(test_data)
    
    # Lưu ra file
    print("\n--- KẾT QUẢ CHIA TẬP ---")
    print(f"Tập Train: {len(df_train)} videos")
    print(f"Tập Val:   {len(df_val)} videos")
    print(f"Tập Test:  {len(df_test)} videos")
    
    df_train.to_csv(train_csv, index=False)
    df_val.to_csv(val_csv, index=False)
    df_test.to_csv(test_csv, index=False)
    print("\n✅ Đã lưu thành công 3 file Train/Val/Test!")

if __name__ == "__main__":
    # Thay đổi đường dẫn nếu cần
    INPUT_FILE = "vsl_data/data/WLASL100_train_25fps.csv" # File gốc 4300 video bạn vừa trích xuất xong
    
    TRAIN_FILE = "vsl_data/data/vsl_train.csv"
    VAL_FILE   = "vsl_data/data/vsl_val.csv"
    TEST_FILE  = "vsl_data/data/vsl_test.csv"
    
    smart_split_dataset(INPUT_FILE, TRAIN_FILE, VAL_FILE, TEST_FILE)