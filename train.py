import os
import argparse
import random
import logging
import torch
import numpy as np
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import torch.nn.functional as F
from torchvision import transforms
from torch.utils.data import DataLoader
from pathlib import Path

# Thêm 2 thư viện chuyên dụng để đánh giá và vẽ Confusion Matrix
import sklearn.metrics as metrics
import seaborn as sns

from utils import __balance_val_split, __split_of_train_sequence, __log_class_statistics
from datasets.czech_slr_dataset import CzechSLRDataset
from spoter.spoter_model import SPOTER
from spoter.utils import train_epoch, evaluate
from spoter.gaussian_noise import GaussianNoise

def get_default_args():
    parser = argparse.ArgumentParser(add_help=False)

    parser.add_argument("--experiment_name", type=str, default="my_experiment",
                        help="Name of the experiment after which the logs and plots will be named")
    parser.add_argument("--num_classes", type=int, default=100, help="Number of classes to be recognized by the model")
    parser.add_argument("--hidden_dim", type=int, default=108,
                        help="Hidden dimension of the underlying Transformer model")
    parser.add_argument("--seed", type=int, default=379,
                        help="Seed with which to initialize all the random components of the training")

    # Data
    parser.add_argument("--training_set_path", type=str, default="", help="Path to the training dataset CSV file")
    parser.add_argument("--testing_set_path", type=str, default="", help="Path to the testing dataset CSV file")
    parser.add_argument("--experimental_train_split", type=float, default=None,
                        help="Determines how big a portion of the training set should be employed")

    parser.add_argument("--validation_set", type=str, choices=["from-file", "split-from-train", "none"],
                        default="from-file", help="Type of validation set construction.")
    parser.add_argument("--validation_set_size", type=float,
                        help="Proportion of the training set to be split as validation set")
    parser.add_argument("--validation_set_path", type=str, default="", help="Path to the validation dataset CSV file")

    # Training hyperparameters
    parser.add_argument("--epochs", type=int, default=200, help="Number of epochs to train the model for")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate for the model training")
    parser.add_argument("--log_freq", type=int, default=1,
                        help="Log frequency (frequency of printing all the training info)")

    parser.add_argument("--resume_checkpoint", type=str, default=None,
                        help="Path to a checkpoint file to resume training from")

    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"],
                        help="Thiết bị để huấn luyện ('cuda' hoặc 'cpu')")

    # Checkpointing & Visualization
    parser.add_argument("--save_checkpoints", action="store_false", help="Determines whether to save weights checkpoints")
    parser.add_argument("--plot_stats", action="store_false", help="Determines whether continuous statistics should be plotted at the end")
    parser.add_argument("--plot_lr", action="store_false", help="Determines whether the LR should be plotted at the end")

    # Scheduler
    parser.add_argument("--scheduler_factor", type=float, default=0.1, help="Factor for the ReduceLROnPlateau scheduler")
    parser.add_argument("--scheduler_patience", type=int, default=5,
                        help="Patience for the ReduceLROnPlateau scheduler")

    # Gaussian noise normalization
    parser.add_argument("--gaussian_mean", type=int, default=0, help="Mean parameter for Gaussian noise layer")
    parser.add_argument("--gaussian_std", type=int, default=0.001,
                        help="Standard deviation parameter for Gaussian noise layer")

    return parser


def train(args):
    # Initialize all the random seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    os.environ["PYTHONHASHSEED"] = str(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
    g = torch.Generator()
    g.manual_seed(args.seed)

    # Tạo thư mục
    Path("out-checkpoints/" + args.experiment_name + "/").mkdir(parents=True, exist_ok=True)
    Path("out-img/").mkdir(parents=True, exist_ok=True)

    # Set the output format to print into the console and save into LOG file
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(os.path.join("out-checkpoints", args.experiment_name, args.experiment_name + "_" + str(args.experimental_train_split).replace(".", "") + ".log"), encoding='utf-8')
        ]
    )

    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA không khả dụng, chuyển sang sử dụng CPU.")
        logging.warning("CUDA không khả dụng, chuyển sang sử dụng CPU.")
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    print(f"Đang sử dụng thiết bị: {device}")
    logging.info(f"Đang sử dụng thiết bị: {device}")

    # Construct the model
    slrt_model = SPOTER(num_classes=args.num_classes, hidden_dim=args.hidden_dim)
    slrt_model.train(True)
    slrt_model.to(device)

    cel_criterion = nn.CrossEntropyLoss()
    resume_checkpoint_path = os.path.join("out-checkpoints", args.experiment_name, "resume_checkpoint.pth")
    start_epoch = 0

    # Training set
    transform = transforms.Compose([GaussianNoise(args.gaussian_mean, args.gaussian_std)])
    train_set = CzechSLRDataset(args.training_set_path, transform=transform, augmentations=False)
    num_workers = 4 if torch.cuda.is_available() else 0

    print("Đang khởi tạo cấu trúc ẩn của mô hình...")
    dummy_input = train_set[0][0].unsqueeze(0).to(device)
    slrt_model(dummy_input)

    # Optimizer (Đã thêm Weight Decay chống overfitting nếu cần)
    sgd_optimizer = optim.SGD(slrt_model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(sgd_optimizer, mode='min', factor=args.scheduler_factor, patience=args.scheduler_patience)

    # Dataloaders
    if args.validation_set == "from-file":
        val_set = CzechSLRDataset(args.validation_set_path)
        val_loader = DataLoader(val_set, shuffle=True, generator=g, num_workers=num_workers, pin_memory=torch.cuda.is_available())
    elif args.validation_set == "split-from-train":
        train_set, val_set = __balance_val_split(train_set, 0.2)
        val_set.transform = None
        val_set.augmentations = False
        val_loader = DataLoader(val_set, shuffle=True, generator=g, num_workers=num_workers, pin_memory=torch.cuda.is_available())
    else:
        val_loader = None

    if args.testing_set_path:
        eval_set = CzechSLRDataset(args.testing_set_path, augmentations=False)
        eval_loader = DataLoader(eval_set, shuffle=False, num_workers=num_workers, pin_memory=torch.cuda.is_available())
    else:
        eval_loader = None

    if args.experimental_train_split:
        train_set = __split_of_train_sequence(train_set, args.experimental_train_split)

    train_loader = DataLoader(train_set, shuffle=True, generator=g, num_workers=num_workers, pin_memory=torch.cuda.is_available())

    # TRAINING
    train_acc, val_acc = 0.0, 0.0
    losses, train_accs, val_accs, lr_progress = [], [], [], []
    best_val_acc = 0.0

    if args.resume_checkpoint and os.path.exists(args.resume_checkpoint):
        print(f"Đang nạp Checkpoint từ: {args.resume_checkpoint}")
        checkpoint = torch.load(args.resume_checkpoint, map_location=device)
        
        # Kiểm tra xem đây là file resume (lưu toàn bộ) hay file best (chỉ lưu trọng số)
        if 'model_state_dict' in checkpoint:
            slrt_model.load_state_dict(checkpoint['model_state_dict'])
            sgd_optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
            best_val_acc = checkpoint['best_val_acc']
            losses = checkpoint['losses']
            train_accs = checkpoint['train_accs']
            val_accs = checkpoint['val_accs']
            lr_progress = checkpoint['lr_progress']
            print("Đã nạp thành công toàn bộ trạng thái (Epoch, Optimizer, Lịch sử).")
        else:
            # DÀNH RIÊNG CHO FILE checkpoint_best.pth
            slrt_model.load_state_dict(checkpoint)
            print("LƯU Ý: Đây là file checkpoint_best. Đã nạp xong bộ não xịn nhất!")
            print("Sẽ bắt đầu Fine-Tuning với Optimizer mới và đếm lại Epoch từ 1.")
            # Không gán lại start_epoch nên nó sẽ tự hiểu là bắt đầu từ Epoch 0
            
    elif args.resume_checkpoint:
        print(f"Cảnh báo: Không tìm thấy file '{args.resume_checkpoint}'.")

    def save_resume_checkpoint(epoch, model, optimizer, scheduler, best_val_acc, losses, train_accs, val_accs, lr_progress):
        torch.save({ 'epoch': epoch, 'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(), 'scheduler_state_dict': scheduler.state_dict(), 'best_val_acc': best_val_acc, 'losses': losses, 'train_accs': train_accs, 'val_accs': val_accs, 'lr_progress': lr_progress, }, resume_checkpoint_path)

    print("Starting " + args.experiment_name + "...\n")

    for epoch in range(start_epoch, args.epochs):
        train_loss, _, _, train_acc = train_epoch(slrt_model, train_loader, cel_criterion, sgd_optimizer, device)
        losses.append(train_loss / len(train_loader))
        train_accs.append(train_acc)

        if val_loader:
            slrt_model.train(False)
            val_loss, _, _, val_acc = evaluate(slrt_model, val_loader, cel_criterion, device)
            slrt_model.train(True)
            val_accs.append(val_acc)
            # Mở lại scheduler nếu bạn muốn học giảm LR tự động
            # scheduler.step(val_loss)

        if args.save_checkpoints: 
            if val_loader and val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(slrt_model.state_dict(), os.path.join("out-checkpoints", args.experiment_name, "checkpoint_best.pth"))
                print(f"Epoch {epoch + 1}: New best validation accuracy: {best_val_acc:.4f}. Model saved.")
            
            if (epoch + 1) % args.log_freq == 0: 
                save_resume_checkpoint(epoch, slrt_model, sgd_optimizer, scheduler, best_val_acc, losses, train_accs, val_accs, lr_progress)

        if epoch % args.log_freq == 0:
            current_lr = sgd_optimizer.param_groups[0]["lr"]
            print(f"[{epoch + 1}] TRAIN  loss: {train_loss / len(train_loader):.4f} acc: {train_acc:.4f} LR: {current_lr:.6f}")
            if val_loader:
                print(f"[{epoch + 1}] VALIDATION  acc: {val_acc:.4f}")
            print("")

        lr_progress.append(sgd_optimizer.param_groups[0]["lr"])

    # ---------------------------------------------------------
    # TESTING & ĐÁNH GIÁ CHUYÊN SÂU
    # ---------------------------------------------------------
    save_resume_checkpoint(args.epochs - 1, slrt_model, sgd_optimizer, scheduler, best_val_acc, losses, train_accs, val_accs, lr_progress)
    print("\nTesting checkpointed models starting...\n")
    
    if eval_loader: 
        best_checkpoint_path = os.path.join("out-checkpoints", args.experiment_name, "checkpoint_best.pth")
        if os.path.exists(best_checkpoint_path):
            tested_model = SPOTER(num_classes=args.num_classes, hidden_dim=args.hidden_dim)
            tested_model.to(device)
            tested_model(dummy_input)
            tested_model.load_state_dict(torch.load(best_checkpoint_path, map_location=device))
            tested_model.train(False)
            
            print("Đang tính toán các chỉ số đánh giá chi tiết trên tập Test...")
            all_preds = []
            all_labels = []
            all_probs = []
            
            with torch.no_grad():
                for inputs, labels in eval_loader:
                    inputs = inputs.to(device).float()
                    labels = labels.to(device).long()
                    
                    outputs = tested_model(inputs)
                    if outputs.dim() == 3:  # Bóc tách shape (batch, 1, num_classes)
                        outputs = outputs.squeeze(1)
                        
                    probs = F.softmax(outputs, dim=1)
                    _, preds = torch.max(outputs, 1)
                    
                    all_labels.extend(labels.cpu().numpy())
                    all_preds.extend(preds.cpu().numpy())
                    all_probs.extend(probs.cpu().numpy())
                    
            all_labels = np.array(all_labels)
            all_preds = np.array(all_preds)
            all_probs = np.array(all_probs)
            
            # --- 1. Tính Toán Metrics ---
            # 1.1 Top-1 Accuracy
            top1_acc = metrics.accuracy_score(all_labels, all_preds)
            
            # 1.2 Top-5 Accuracy
            try:
                top5_acc = metrics.top_k_accuracy_score(all_labels, all_probs, k=5, labels=np.arange(args.num_classes))
            except Exception:
                top5_acc = "N/A"
                
            # 1.3 Precision, Recall, F1-Score & Per-Class Accuracy
            # Report này in ra Precision, Recall, F1 cho từng Class một (Recall chính là Per-class Accuracy)
            report_dict = metrics.classification_report(all_labels, all_preds, output_dict=True, zero_division=0)
            report_str = metrics.classification_report(all_labels, all_preds, digits=4, zero_division=0)
            
            macro_precision = report_dict['macro avg']['precision']
            macro_recall = report_dict['macro avg']['recall']
            macro_f1 = report_dict['macro avg']['f1-score']
            
            # 1.4 AUC-ROC
            try:
                auc_score = metrics.roc_auc_score(all_labels, all_probs, multi_class='ovr', average='macro', labels=np.arange(args.num_classes))
            except Exception:
                auc_score = "N/A (Tập test không đủ class để tính)"
                
            # 1.5 Confusion Matrix
            cm = metrics.confusion_matrix(all_labels, all_preds, labels=np.arange(args.num_classes))
            
            # --- 2. In và Ghi Log Kết Quả ---
            print("\n" + "="*50)
            print("BÁO CÁO KẾT QUẢ TRÊN TẬP TEST (TESTING SET)")
            print("="*50)
            print(f"Top-1 Accuracy : {top1_acc:.4f}")
            print(f"Top-5 Accuracy : {top5_acc if isinstance(top5_acc, str) else f'{top5_acc:.4f}'}")
            print(f"Macro Precision: {macro_precision:.4f}")
            print(f"Macro Recall   : {macro_recall:.4f}")
            print(f"Macro F1-Score : {macro_f1:.4f}")
            print(f"AUC-ROC        : {auc_score if isinstance(auc_score, str) else f'{auc_score:.4f}'}")
            print("\n" + "-"*50)
            print("CHI TIẾT TỪNG CLASS (Precision, Recall, F1):")
            print(" *Lưu ý: Cột Recall chính là Per-Class Accuracy")
            print("-"*50)
            print(report_str)
            
            # Ghi vào file log
            logging.info(f"TEST RESULT - Top-1 Acc: {top1_acc:.4f} | Top-5 Acc: {top5_acc} | F1: {macro_f1:.4f} | AUC: {auc_score}")
            logging.info(f"\n{report_str}")
            
            # --- 3. Vẽ Confusion Matrix ---
            # Tăng kích thước ảnh để vẽ nhiều class không bị mờ
            plt.figure(figsize=(24, 20))
            sns.heatmap(cm, annot=False, cmap='Blues', cbar=True)
            plt.ylabel('Thực tế (True Label)', fontsize=14)
            plt.xlabel('Dự đoán (Predicted Label)', fontsize=14)
            plt.title(f'Confusion Matrix - {args.experiment_name}', fontsize=18)
            
            cm_img_path = os.path.join("out-img", args.experiment_name + "_confusion_matrix.png")
            plt.savefig(cm_img_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"\n✅ Đã lưu ảnh Confusion Matrix tại: {cm_img_path}")
            
        else:
            print("No best checkpoint found to test.")

    # Vẽ biểu đồ Loss và Accuracy
    if args.plot_stats:
        fig, ax = plt.subplots()
        ax.plot(range(1, len(losses) + 1), losses, c="#D64436", label="Training loss")
        ax.plot(range(1, len(train_accs) + 1), train_accs, c="#00B09B", label="Training accuracy")
        if val_loader:
            ax.plot(range(1, len(val_accs) + 1), val_accs, c="#E0A938", label="Validation accuracy")
        ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
        ax.set(xlabel="Epoch", ylabel="Accuracy / Loss", title="")
        plt.legend(loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=4, fancybox=True, shadow=True, fontsize="xx-small")
        ax.grid()
        loss_img_path = "out-img/" + args.experiment_name + "_loss.png"
        fig.savefig(loss_img_path)
        plt.close(fig) # Xả RAM
        logging.info(f"Đã lưu biểu đồ Training/Validation tại: {loss_img_path}")

    # Vẽ biểu đồ Learning Rate
    if args.plot_lr:
        fig1, ax1 = plt.subplots()
        ax1.plot(range(1, len(lr_progress) + 1), lr_progress, label="LR")
        ax1.set(xlabel="Epoch", ylabel="LR", title="")
        ax1.grid()
        lr_img_path = "out-img/" + args.experiment_name + "_lr.png"
        fig1.savefig(lr_img_path)
        plt.close(fig1)

    print("\nThe experiment is finished.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser("", parents=[get_default_args()], add_help=False)
    args = parser.parse_args()
    train(args)