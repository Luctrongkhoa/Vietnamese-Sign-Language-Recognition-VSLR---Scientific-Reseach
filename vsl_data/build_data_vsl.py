import cv2
import pandas as pd
import os
import json
import numpy as np
from tqdm import tqdm

# Import MediaPipe solutions
import mediapipe as mp
mp_hands_core = mp.solutions.hands
mp_pose_core = mp.solutions.pose

# Định nghĩa các điểm mốc chuẩn của SPOTER
BODY_IDENTIFIERS = [
    "nose", "neck", "rightEye", "leftEye", "rightEar", "leftEar", 
    "rightShoulder", "leftShoulder", "rightElbow", "leftElbow", 
    "rightWrist", "leftWrist"
]

HAND_IDENTIFIERS_SINGLE = [
    "wrist", "thumbCMC", "thumbMP", "thumbIP", "thumbTip",
    "indexMCP", "indexPIP", "indexDIP", "indexTip",
    "middleMCP", "middlePIP", "middleDIP", "middleTip",
    "ringMCP", "ringPIP", "ringDIP", "ringTip",
    "littleMCP", "littlePIP", "littleDIP",  "littleTip"
]

ALL_COLS = BODY_IDENTIFIERS + \
           [f"{name}_left" for name in HAND_IDENTIFIERS_SINGLE] + \
           [f"{name}_right" for name in HAND_IDENTIFIERS_SINGLE]

def process_single_video(video_path, label_idx):
    # Khởi tạo MediaPipe dùng trực tiếp module đã import
    hands = mp_hands_core.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.5, min_tracking_confidence=0.5)
    pose = mp_pose_core.Pose(static_image_mode=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        hands.close()
        pose.close()
        return None

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    video_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    video_height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    
    video_data = {identifier + "_X": [] for identifier in ALL_COLS}
    video_data.update({identifier + "_Y": [] for identifier in ALL_COLS})
    
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pose_results = pose.process(frame_rgb)
        hands_results = hands.process(frame_rgb)
        
        # 1. Trích xuất Pose (Cơ thể)
        pose_landmarks = pose_results.pose_landmarks.landmark if pose_results.pose_landmarks else None
        pose_indices = {
            "nose": 0, "rightEye": 5, "leftEye": 2, "rightEar": 8, "leftEar": 7,
            "rightShoulder": 12, "leftShoulder": 11, "rightElbow": 14,
            "leftElbow": 13, "rightWrist": 16, "leftWrist": 15
        }
        
        for name in BODY_IDENTIFIERS:
            if name == "neck":
                if pose_landmarks:
                    r_sh = pose_landmarks[pose_indices["rightShoulder"]]
                    l_sh = pose_landmarks[pose_indices["leftShoulder"]]
                    nose = pose_landmarks[pose_indices["nose"]]
                    
                    mid_sh_x = (r_sh.x + l_sh.x) / 2
                    mid_sh_y = (r_sh.y + l_sh.y) / 2
                    neck_x = (nose.x + mid_sh_x) / 2
                    neck_y = (nose.y + mid_sh_y) / 2
                    
                    video_data["neck_X"].append(neck_x)
                    video_data["neck_Y"].append(neck_y)
                else:
                    video_data["neck_X"].append(0.0)
                    video_data["neck_Y"].append(0.0)
            else:
                if pose_landmarks:
                    idx = pose_indices[name]
                    video_data[name + "_X"].append(pose_landmarks[idx].x)
                    video_data[name + "_Y"].append(pose_landmarks[idx].y)
                else:
                    video_data[name + "_X"].append(0.0)
                    video_data[name + "_Y"].append(0.0)
                    
        # 2. Trích xuất Bàn tay (Hands)
        for hand_id in HAND_IDENTIFIERS_SINGLE:
            video_data[hand_id + "_left_X"].append(0.0)
            video_data[hand_id + "_left_Y"].append(0.0)
            video_data[hand_id + "_right_X"].append(0.0)
            video_data[hand_id + "_right_Y"].append(0.0)
            
        if hands_results.multi_hand_landmarks and hands_results.multi_handedness:
            for hand_idx, hand_info in enumerate(hands_results.multi_handedness):
                hand_type = hand_info.classification[0].label.lower() 
                hand_landmarks = hands_results.multi_hand_landmarks[hand_idx].landmark
                
                for lm_idx, name in enumerate(HAND_IDENTIFIERS_SINGLE):
                    video_data[f"{name}_{hand_type}_X"][-1] = hand_landmarks[lm_idx].x
                    video_data[f"{name}_{hand_type}_Y"][-1] = hand_landmarks[lm_idx].y

        frame_count += 1

    cap.release()
    hands.close()
    pose.close()

    if frame_count == 0:
        return None

    result_row = {"labels": label_idx, "video_fps": video_fps, "video_size_width": video_width, "video_size_height": video_height}
    for k, v in video_data.items():
        result_row[k] = str(v).replace(' ', '')
        
    return result_row

if __name__ == "__main__":
    csv_label_path = "label.csv"
    video_folder_path = "videos"  
    output_csv_path = "data/WLASL100_train_25fps.csv" 
    output_json_mapping = "classes_mapping.json"      
    
    print("1. Đang đọc file label.csv...")
    df_labels = pd.read_csv(csv_label_path)
    
    unique_labels = sorted(df_labels["LABEL"].unique())
    print(f"-> Đã tìm thấy {len(unique_labels)} từ vựng Tiếng Việt khác nhau.")
    
    label_to_index = {label: idx for idx, label in enumerate(unique_labels)}
    
    with open(output_json_mapping, "w", encoding="utf-8") as f:
        json.dump(unique_labels, f, ensure_ascii=False, indent=4)
    print(f"-> Đã lưu cuốn từ điển vào: {output_json_mapping}")
    
    tasks = []
    for _, row in df_labels.iterrows():
        video_filename = row["VIDEO"]
        text_label = row["LABEL"]
        
        full_video_path = os.path.join(video_folder_path, video_filename)
        if os.path.exists(full_video_path):
            idx_label = label_to_index[text_label]
            tasks.append((full_video_path, idx_label))
        else:
            pass 

    print(f"2. Bắt đầu xử lý {len(tasks)} videos...")
    
    final_rows = []
    for video_path, label_idx in tqdm(tasks, total=len(tasks)):
        result = process_single_video(video_path, label_idx)
        if result is not None:
            final_rows.append(result)
                
    print("3. Đang lưu ra file CSV...")
    final_df = pd.DataFrame(final_rows)
    
    os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
    final_df.to_csv(output_csv_path, index=False)
    
    print(f"✅ HOÀN TẤT TUYỆT ĐỐI! Dữ liệu đã sẵn sàng tại: {output_csv_path}")