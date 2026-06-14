#!/usr/bin/env python
# coding: utf-8

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import json
from torchsummary import summary
import time
from tqdm import tqdm
import numpy as np

from utils.visualize import visualize_dataset
from utils.get_dataset import get_dataset
from models.myModel import myCNNModel

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os


def get_env_int(name, default):
    return int(os.getenv(name, default))


def get_env_float(name, default):
    return float(os.getenv(name, default))


def get_env_bool(name, default):
    value = os.getenv(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "y", "on"}


def get_env_str(name, default):
    return os.getenv(name, default)


def get_env_list_of_ints(name, default):
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_optimizer(optimizer_name, model, lr, momentum, weight_decay):
    if optimizer_name == "sgd":
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
        optimizer_kwargs = {"lr": lr, "momentum": momentum, "weight_decay": weight_decay}
    elif optimizer_name == "adam":
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        optimizer_kwargs = {"lr": lr, "weight_decay": weight_decay}
    elif optimizer_name == "adamw":
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        optimizer_kwargs = {"lr": lr, "weight_decay": weight_decay}
    elif optimizer_name == "rmsprop":
        optimizer = optim.RMSprop(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
        optimizer_kwargs = {"lr": lr, "momentum": momentum, "weight_decay": weight_decay}
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")
    return optimizer, optimizer_kwargs


def build_scheduler(scheduler_name, optimizer, milestones, gamma):
    if scheduler_name == "multistep":
        scheduler = optim.lr_scheduler.MultiStepLR(
            optimizer=optimizer,
            milestones=milestones,
            gamma=gamma,
            last_epoch=-1,
        )
        scheduler_kwargs = {"milestones": milestones, "gamma": gamma, "last_epoch": -1}
    else:
        raise ValueError(f"Unsupported scheduler: {scheduler_name}")
    return scheduler, scheduler_kwargs


def build_criterion(loss_name, smoothing):
    if loss_name == "cross_entropy":
        criterion = nn.CrossEntropyLoss()
        loss_kwargs = {}
    elif loss_name == "label_smoothing":
        from timm.loss import LabelSmoothingCrossEntropy

        criterion = LabelSmoothingCrossEntropy(smoothing=smoothing)
        loss_kwargs = {"smoothing": smoothing}
    else:
        raise ValueError(f"Unsupported loss: {loss_name}")
    return criterion, loss_kwargs


def save_experiment_config(
    saved_model_path,
    experiment_id,
    model_kwargs,
    optimizer_name,
    optimizer_kwargs,
    scheduler_name,
    scheduler_kwargs,
    loss_name,
    loss_kwargs,
    batch_size,
    num_epochs,
    lr,
    patience,
    num_workers,
    device,
):
    config = {
        "experiment": {
            "id": experiment_id,
        },
        "model": {
            "class_name": "myCNNModel",
            "kwargs": model_kwargs,
            "activation": model_kwargs["activation_name"],
        },
        "optimizer": {"class_name": optimizer_name, **optimizer_kwargs},
        "scheduler": {"class_name": scheduler_name, **scheduler_kwargs},
        "criterion": {"class_name": loss_name, **loss_kwargs},
        "run": {
            "batch_size": batch_size,
            "num_epochs": num_epochs,
            "patience": patience,
            "num_workers": num_workers,
            "device": device,
            "lr": lr,
        },
    }

    with open(f"{saved_model_path}/experiment_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)


def save_metrics_summary(
    saved_model_path,
    experiment_id,
    model_parameters,
    history,
    best_epoch,
    avg_test_loss,
    avg_test_acc,
):
    history_array = np.array(history)
    epoch_times = history_array[:, 4].tolist() if len(history_array) > 0 else []
    best_val_acc = float(history_array[:, 3].max()) if len(history_array) > 0 else None
    avg_epoch_time = float(np.mean(history_array[:, 4])) if len(history_array) > 0 else None

    summary = {
        "experiment_id": experiment_id,
        "model_parameters": int(model_parameters),
        "best_epoch": int(best_epoch),
        "best_validation_accuracy": best_val_acc,
        "final_test_loss": float(avg_test_loss),
        "final_test_accuracy": float(avg_test_acc),
        "epoch_times": epoch_times,
        "avg_epoch_time": avg_epoch_time,
    }

    with open(f"{saved_model_path}/metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)



# Train!!!
def fire(
    model,
    loss_fn,
    optimizer,
    scheduler,
    epochs,
    saved_model_path,
    patience,
    train_dataloader,
    val_dataloader,
    train_dataset,
    val_dataset,
    device,
):

    model.to(device)
    # summary(model, input_size=(3, 32, 32))
    
    history = []
    
    best_acc = 0.0
    best_epoch = 0
    no_improve_count = 0

    loop_bar = tqdm(range(epochs))

    for epoch in loop_bar:
        loop_bar.set_description(f"Epoch {epoch+1}/{epochs}")
        epoch_start = time.time()
        
        model.train()
        train_loss, train_acc, val_loss, val_acc = 0.0, 0.0, 0.0, 0.0
        
        train_bar = tqdm(train_dataloader, leave=False, desc="train")
        for i, (inputs, labels) in enumerate(train_bar):
            inputs = inputs.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            
            outputs = model(inputs)
            
            loss = loss_fn(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * inputs.size(0)
            ret, pred = torch.max(outputs.data, 1)
            correct_counts = pred.eq(labels.data.view_as(pred))
            acc = correct_counts.float().mean()
            train_acc += acc.item() * inputs.size(0)
            train_bar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{acc.item() * 100:.2f}%")
        
        model.eval()
        with torch.no_grad():
            val_bar = tqdm(val_dataloader, leave=False, desc="val")
            for i, (inputs, labels) in enumerate(val_bar):
                inputs = inputs.to(device)
                labels = labels.to(device)
                
                outputs = model(inputs)
                loss = loss_fn(outputs, labels)
                
                val_loss += loss.item() * inputs.size(0)
                ret, pred = torch.max(outputs.data, 1)
                correct_counts = pred.eq(labels.data.view_as(pred))
                acc = correct_counts.float().mean()
                val_acc += acc.item() * inputs.size(0)
                val_bar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{acc.item() * 100:.2f}%")
            
        scheduler.step()
        
        avg_train_loss = train_loss / len(train_dataset)
        avg_train_acc = train_acc / len(train_dataset)
 
        avg_val_loss = val_loss / len(val_dataset)
        avg_val_acc = val_acc / len(val_dataset)
        
        # torch.save(model.state_dict(), f"{saved_model_path}/checkpoint_{epoch}.pt")
        if best_acc < avg_val_acc:
            best_acc = avg_val_acc
            best_epoch = epoch + 1
            torch.save(model.state_dict(), f"{saved_model_path}/best_model.pt")
            no_improve_count = 0
        else:
            no_improve_count += 1
        
        epoch_end = time.time()
        ecplise_time = epoch_end - epoch_start
        
        history.append([avg_train_loss, avg_val_loss, avg_train_acc, avg_val_acc, ecplise_time])
                
        loop_bar.set_postfix(
            train_loss=f'{avg_train_loss:.4f}',
            val_loss=f'{avg_val_loss:.4f}',
            train_acc=f'{avg_train_acc * 100:.4f}%',
            val_acc=f'{avg_val_acc * 100:.4f}%',
            no_improve_count=no_improve_count
        )
        
        if no_improve_count >= patience:
            return history, best_epoch
        
    return history, best_epoch


def main():
    train_dataset, val_dataset, test_dataset = get_dataset(val_ratio=0.1)
    # visualize_dataset()

    experiment_id = get_env_str("NNDL_EXPERIMENT_ID", "manual_run")
    batch_size = get_env_int("NNDL_BATCH_SIZE", 128)
    num_epochs = get_env_int("NNDL_NUM_EPOCHS", 100)
    lr = get_env_float("NNDL_LR", 0.01)
    patience = get_env_int("NNDL_PATIENCE", 5)
    num_workers = get_env_int("NNDL_NUM_WORKERS", 0)
    cfg = get_env_list_of_ints("NNDL_CFG", [32, 64, 128, 256])
    dropout = get_env_float("NNDL_DROPOUT", 0.8)
    res = get_env_bool("NNDL_RES", True)
    activation_name = get_env_str("NNDL_ACTIVATION", "relu")
    optimizer_name = get_env_str("NNDL_OPTIMIZER", "sgd")
    weight_decay = get_env_float("NNDL_WEIGHT_DECAY", 0.0)
    momentum = get_env_float("NNDL_MOMENTUM", 0.0)
    scheduler_name = get_env_str("NNDL_SCHEDULER", "multistep")
    scheduler_milestones = get_env_list_of_ints(
        "NNDL_SCHEDULER_MILESTONES",
        [50, 70, 120, 200, 500, 1000, 2500, 3000],
    )
    scheduler_gamma = get_env_float("NNDL_SCHEDULER_GAMMA", 0.1)
    loss_name = get_env_str("NNDL_LOSS", "cross_entropy")
    label_smoothing = get_env_float("NNDL_LABEL_SMOOTHING", 0.1)

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    pin_memory = device == "cuda"

    saved_model_path = f"Project-2/sec1_CIFAR10/saved_models/{experiment_id}"

    print(saved_model_path)

    if not os.path.exists(saved_model_path):
        os.makedirs(saved_model_path)

    train_dataloader = torch.utils.data.DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_dataloader = torch.utils.data.DataLoader(
        dataset=val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    test_dataloader = torch.utils.data.DataLoader(
        dataset=test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    print(f"device: {device}")

    model_kwargs = {
        "num_classes": 10,
        "cfg": cfg,
        "res": res,
        "dropout": dropout,
        "activation_name": activation_name,
    }

    model = myCNNModel(**model_kwargs)

    criterion, loss_kwargs = build_criterion(loss_name, label_smoothing)
    optimizer, optimizer_kwargs = build_optimizer(optimizer_name, model, lr, momentum, weight_decay)
    scheduler, scheduler_kwargs = build_scheduler(
        scheduler_name,
        optimizer,
        scheduler_milestones,
        scheduler_gamma,
    )

    model_parameters = count_parameters(model)
    print("model_parameters:", model_parameters)
    save_experiment_config(
        saved_model_path,
        experiment_id,
        model_kwargs,
        optimizer_name,
        optimizer_kwargs,
        scheduler_name,
        scheduler_kwargs,
        loss_name,
        loss_kwargs,
        batch_size,
        num_epochs,
        lr,
        patience,
        num_workers,
        device,
    )

    history, best_epoch = fire(
        model,
        criterion,
        optimizer,
        scheduler,
        num_epochs,
        saved_model_path,
        patience,
        train_dataloader,
        val_dataloader,
        train_dataset,
        val_dataset,
        device,
    )
    print(f"Finish Training, Best Epoch: {best_epoch}")
    torch.save(history, f"{saved_model_path}/history.pt")

    history = np.array(history)

    plt.figure(figsize=(10, 10))
    plt.plot(history[:best_epoch, 0:2])
    plt.legend(['Train Loss', 'Val Loss'])
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.xticks(np.arange(0, best_epoch + 1, step=5))
    # plt.yticks(np.arange(0, 1.05, 0.1))
    plt.grid()
    plt.savefig(f"{saved_model_path}/loss_curve.png")

    plt.figure(figsize=(10, 10))
    plt.plot(history[:best_epoch, 2:4])
    plt.legend(['Train Acc', 'Val Acc'])
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.xticks(np.arange(0, best_epoch + 1, step=5))
    plt.yticks(np.arange(0, 1.05, 0.05))
    plt.grid()
    plt.savefig(f"{saved_model_path}/acc_curve.png")

    model_path = f"{saved_model_path}/best_model.pt"
    model = myCNNModel(**model_kwargs)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    test_loss = 0.0
    test_acc = 0.0

    with torch.no_grad():
        for inputs, labels in test_dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            test_loss += loss.item() * inputs.size(0)
            _, pred = torch.max(outputs.data, 1)
            correct_counts = pred.eq(labels.data.view_as(pred))
            acc = correct_counts.float().mean()
            test_acc += acc.item() * inputs.size(0)

    avg_test_loss = test_loss / len(test_dataset)
    avg_test_acc = test_acc / len(test_dataset)
    print(f"Test Loss: {avg_test_loss:.4f} | Test Accuracy: {avg_test_acc:.4f}")
    save_metrics_summary(
        saved_model_path,
        experiment_id,
        model_parameters,
        history,
        best_epoch,
        avg_test_loss,
        avg_test_acc,
    )


if __name__ == "__main__":
    main()
