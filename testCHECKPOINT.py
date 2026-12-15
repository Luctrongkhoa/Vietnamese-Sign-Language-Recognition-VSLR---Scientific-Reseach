import torch
import os
from torch.utils.data import DataLoader
from spoter.spoter_model import SPOTER
import sys
import subprocess
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import mediapipe as mp

from normalization.body_normalization import BODY_IDENTIFIERS, normalize_single_dict as normalize_single_body_dict
from normalization.hand_normalization import HAND_IDENTIFIERS, normalize_single_dict as normalize_single_hand_dict

# Initialize MediaPipe Hands and Pose
mp_hands = mp.solutions.hands
mp_pose = mp.solutions.pose

HAND_IDENTIFIERS_SINGLE = [
    "wrist", "thumbCMC", "thumbMP", "thumbIP", "thumbTip",
    "indexMCP", "indexPIP", "indexDIP", "indexTip",
    "middleMCP", "middlePIP", "middleDIP", "middleTip",
    "ringMCP", "ringPIP", "ringDIP", "ringTip",
    "littleMCP", "littlePIP", "littleDIP",  "littleTip"
]

# Tương thích hoàn toàn với hệ thống train đã tối ưu (_0 và _1)
ALL_LANDMARK_IDENTIFIERS = BODY_IDENTIFIERS + \
                           [f"{name}_0" for name in HAND_IDENTIFIERS_SINGLE] + \
                           [f"{name}_1" for name in HAND_IDENTIFIERS_SINGLE]

def get_prediction_from_tensor(keypoint_tensor: torch.Tensor, model: SPOTER, device: torch.device):
    with torch.no_grad():
        data = keypoint_tensor.to(device, dtype=torch.float)
        output = model(data)  # Shape: (batch_size, 1, num_classes)
        predicted_index = output.argmax(dim=2).squeeze().item()
        return predicted_index

def extract_keypoints_from_frame(frame: np.ndarray, hands_model, pose_model):
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pose_results = pose_model.process(image_rgb)
    hands_results = hands_model.process(image_rgb)

    frame_keypoints_dict = {identifier: (0.0, 0.0) for identifier in ALL_LANDMARK_IDENTIFIERS}

    # Pose landmarks
    if pose_results.pose_landmarks:
        pose_landmarks = pose_results.pose_landmarks.landmark
        pose_indices = {
            "nose": 0, "rightEye": 5, "leftEye": 2, "rightEar": 8, "leftEar": 7,
            "rightShoulder": 12, "leftShoulder": 11, "rightElbow": 14,
            "leftElbow": 13, "rightWrist": 16, "leftWrist": 15
        }
        for name, idx in pose_indices.items():
            if name in BODY_IDENTIFIERS: 
                frame_keypoints_dict[name] = (pose_landmarks[idx].x, pose_landmarks[idx].y)

        if "neck" in BODY_IDENTIFIERS:
            right_shoulder = pose_landmarks[pose_indices["rightShoulder"]]
            left_shoulder = pose_landmarks[pose_indices["leftShoulder"]]
            shoulders_mid_x = (right_shoulder.x + left_shoulder.x) / 2
            shoulders_mid_y = (right_shoulder.y + left_shoulder.y) / 2
            nose = pose_landmarks[pose_indices["nose"]]
            neck_x = (nose.x + shoulders_mid_x) / 2
            neck_y = (nose.y + shoulders_mid_y) / 2
            frame_keypoints_dict["neck"] = (neck_x, neck_y)

    # Hand landmarks
    if hands_results.multi_hand_landmarks:
        for hand_idx, hand_landmarks in enumerate(hands_results.multi_hand_landmarks):
            hand_suffix = "_0" if hand_idx == 0 else "_1"
            for lm_idx, landmark in enumerate(hand_landmarks.landmark):
                if lm_idx < len(HAND_IDENTIFIERS_SINGLE):
                    identifier = HAND_IDENTIFIERS_SINGLE[lm_idx] + hand_suffix
                    if identifier in ALL_LANDMARK_IDENTIFIERS:
                        frame_keypoints_dict[identifier] = (landmark.x, landmark.y)

    return frame_keypoints_dict

def process_webcam_live(model_checkpoint_path: str, num_classes: int, hidden_dim: int, device: str, label_videos: list,
                        sequence_length: int = 30, prediction_interval: int = 15):
    
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA is not available. Switching to CPU.")
        device = 'cpu'
    device = torch.device(device)

    if not os.path.exists(model_checkpoint_path):
        print(f"LỖI: Không tìm thấy file checkpoint tại '{model_checkpoint_path}'.")
        return None

    # ĐÃ SỬA LỖI 1: Nạp "cái xác" trước rồi mới nhét "bộ não" (state_dict) vào
    print(f"Đang nạp mô hình từ: {model_checkpoint_path}...")
    model = SPOTER(num_classes=num_classes, hidden_dim=hidden_dim)
    model.load_state_dict(torch.load(model_checkpoint_path, map_location=device))
    model.to(device)
    model.eval()
    
    hands_processor = mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.5, min_tracking_confidence=0.5)
    pose_processor = mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)

    cap = cv2.VideoCapture(0)  # 0 for default webcam
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    keypoint_sequence_buffer = [] 
    current_predicted_label = "Đang chờ..."
    frame_count = 0

    print("\n[ CAMERA ĐÃ MỞ ] Hãy ra hiệu. Nhấn phím 'q' trên cửa sổ Camera để thoát.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to grab frame.")
            break

        frame = cv2.flip(frame, 1)  # Lật camera như gương

        current_frame_keypoints_dict = extract_keypoints_from_frame(frame, hands_processor, pose_processor)
        keypoint_sequence_buffer.append(current_frame_keypoints_dict)

        if len(keypoint_sequence_buffer) > sequence_length:
            keypoint_sequence_buffer.pop(0)

        # Suy luận mỗi 'prediction_interval' khung hình
        if len(keypoint_sequence_buffer) == sequence_length and frame_count % prediction_interval == 0:
            sequence_for_normalization = {}
            for identifier in ALL_LANDMARK_IDENTIFIERS:
                sequence_for_normalization[identifier] = [frame_kp_dict.get(identifier, (0.0, 0.0)) for frame_kp_dict in keypoint_sequence_buffer]

            normalized_sequence_dict = normalize_single_body_dict(sequence_for_normalization)
            normalized_sequence_dict = normalize_single_hand_dict(normalized_sequence_dict)

            normalized_keypoints_list_of_lists = []
            for identifier in ALL_LANDMARK_IDENTIFIERS:
                normalized_keypoints_list_of_lists.append(normalized_sequence_dict[identifier])
            
            normalized_keypoints_tensor = torch.tensor(normalized_keypoints_list_of_lists, dtype=torch.float32).permute(1, 0, 2)
            normalized_keypoints_tensor = normalized_keypoints_tensor - 0.5
            input_tensor = normalized_keypoints_tensor.unsqueeze(0)

            predicted_index = get_prediction_from_tensor(input_tensor, model, device)
            if predicted_index is not None and 0 <= predicted_index < len(label_videos):
                current_predicted_label = label_videos[predicted_index]
            else:
                current_predicted_label = "Không nhận dạng được"
            
            print(f"AI Dự đoán: {current_predicted_label}")
            
        frame_count += 1

        frame = put_vietnamese_text(frame, current_predicted_label, (10, frame.shape[0] - 50), font_size=40, color=(0, 255, 0))
        cv2.imshow('Live Sign Language Recognition', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    hands_processor.close()
    pose_processor.close()

def put_vietnamese_text(img, text, position, font_size=32, color=(0, 0, 255)):
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    font_path = "C:/Windows/Fonts/arial.ttf"
    try:
        font = ImageFont.truetype(font_path, font_size)
    except:
        font = ImageFont.load_default()
    draw.text(position, text, font=font, fill=color)
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

if __name__ == "__main__":
    # 1. ĐƯỜNG DẪN ĐẾN FILE CHECKPOINT (Bạn nhớ sửa tên thư mục cho đúng)
    checkpoint_file = "out-checkpoints/my_vsl_experiment/checkpoint_best.pth" 
    
    # 2. TỰ ĐỘNG LOAD TỪ ĐIỂN 3315 TỪ TIẾNG VIỆT
    import json
    json_mapping_path = "vsl_data/classes_mapping.json" # Đường dẫn tới file JSON từ điển
    
    if not os.path.exists(json_mapping_path):
        print(f"LỖI: Không tìm thấy file từ điển tại {json_mapping_path}")
        sys.exit()
        
    with open(json_mapping_path, "r", encoding="utf-8") as f:
        label_videos = json.load(f)
        
    print(f"Đã nạp thành công từ điển gồm {len(label_videos)} từ vựng Tiếng Việt.")
    
    # 3. CẤU HÌNH THÔNG SỐ (Tự động lấy số class từ từ điển)
    num_classes = len(label_videos) # Sẽ tự động là 3315
    hidden_dim = 108
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 4. GỌI HÀM WEBCAM RA ĐỂ CHẠY
    process_webcam_live(checkpoint_file, num_classes, hidden_dim, device, label_videos)


"""
if __name__ == "__main__":
    # ĐÃ SỬA LỖI 2: Dọn dẹp lại hàm main, trỏ đúng file checkpoint của bạn
    # BẠN HÃY SỬA TÊN "my_experiment_temporal" BÊN DƯỚI THÀNH TÊN THÍ NGHIỆM BẠN ĐÃ CHẠY TRAIN NHÉ
    checkpoint_file = "out-checkpoints/my_experiment/checkpoint_best.pth" 
    
    num_classes = 100
    hidden_dim = 108
    device = "cuda" if torch.cuda.is_available() else "cpu"

 # Danh sách chuẩn 100 từ vựng của WLASL100
    label_videos = [
        "book", "drink", "computer", "before", "chair", "go", "clothes", "who", "candy", "cousin", 
        "deaf", "fine", "help", "no", "thin", "walk", "year", "yes", "all", "black", 
        "cool", "finish", "hot", "like", "many", "mother", "now", "orange", "table", "thanksgiving", 
        "what", "woman", "bed", "blue", "bowling", "can", "dog", "family", "fish", "graduate", 
        "hat", "hearing", "kiss", "language", "later", "man", "shirt", "study", "tall", "white", 
        "wrong", "accident", "apple", "bird", "change", "color", "corn", "cow", "dance", "dark", 
        "doctor", "eat", "enjoy", "forget", "give", "last", "meet", "pink", "pizza", "play", 
        "school", "secretary", "short", "time", "want", "work", "africa", "basketball", "birthday", "brown", 
        "but", "cheat", "city", "cook", "decide", "full", "how", "jacket", "letter", "medicine", 
        "need", "paint", "paper", "pull", "purple", "right", "same", "son", "tell", "thursday"
    ]
    
    # GỌI HÀM WEBCAM RA ĐỂ CHẠY
    process_webcam_live(checkpoint_file, num_classes, hidden_dim, device, label_videos)
"""