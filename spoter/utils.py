import logging
import torch

def train_epoch(model, dataloader, criterion, optimizer, device, scheduler=None):
    pred_correct, pred_all = 0, 0
    running_loss = 0.0

    for i, data in enumerate(dataloader):
        inputs, labels = data
        
        # Đưa dữ liệu lên thiết bị (GPU)
        inputs = inputs.to(device)
        # Ép label về dạng mảng 1 chiều [batch_size] thay vì [batch_size, 1]
        labels = labels.to(device, dtype=torch.long).view(-1)

        optimizer.zero_grad()
        
        # Đầu ra của model có dạng [batch_size, 1, num_classes]
        # Ta dùng squeeze(1) để loại bỏ chiều thừa, còn [batch_size, num_classes]
        outputs = model(inputs).squeeze(1)

        # Tính Loss cho cả 32 video cùng lúc
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

        # Tính toán độ chính xác (Accuracy) cho cả batch
        preds = torch.argmax(outputs, dim=1)
        pred_correct += (preds == labels).sum().item()
        pred_all += labels.size(0) # Cộng thêm số lượng sample trong batch hiện tại

    if scheduler:
        scheduler.step(running_loss / len(dataloader))

    return running_loss, pred_correct, pred_all, (pred_correct / pred_all)


def evaluate(model, dataloader, criterion, device, print_stats=False):
    pred_correct, pred_all = 0, 0
    stats = {i: [0, 0] for i in range(3315)} # Hỗ trợ tối đa 3315 classes
    running_loss = 0.0

    for i, data in enumerate(dataloader):
        inputs, labels = data
        inputs = inputs.to(device)
        labels = labels.to(device, dtype=torch.long).view(-1)

        with torch.no_grad():
            outputs = model(inputs).squeeze(1)
            loss = criterion(outputs, labels)
            running_loss += loss.item()

        # Tính độ chính xác
        preds = torch.argmax(outputs, dim=1)
        corrects = (preds == labels)
        pred_correct += corrects.sum().item()
        pred_all += labels.size(0)

        # Cập nhật thống kê riêng cho từng class
        for p, l, c in zip(preds, labels, corrects):
            stats[int(l.item())][1] += 1
            if c.item():
                stats[int(l.item())][0] += 1

    if print_stats:
        stats = {key: value[0] / value[1] for key, value in stats.items() if value[1] != 0}
        print("Label accuracies statistics:")
        print(str(stats) + "\n")
        logging.info("Label accuracies statistics:")
        logging.info(str(stats) + "\n")

    return running_loss / len(dataloader), pred_correct, pred_all, (pred_correct / pred_all)


def evaluate_top_k(model, dataloader, device, k=5):
    pred_correct, pred_all = 0, 0

    for i, data in enumerate(dataloader):
        inputs, labels = data
        inputs = inputs.to(device)
        labels = labels.to(device, dtype=torch.long).view(-1)

        with torch.no_grad():
            outputs = model(inputs).squeeze(1)

        # Lấy top k dự đoán cao nhất cho từng video trong batch
        topk_indices = torch.topk(outputs, k, dim=1).indices
        
        # Kiểm tra xem label thực tế có nằm trong top k dự đoán không
        for b in range(labels.size(0)):
            if labels[b].item() in topk_indices[b].tolist():
                pred_correct += 1
        pred_all += labels.size(0)

    return pred_correct, pred_all, (pred_correct / pred_all)