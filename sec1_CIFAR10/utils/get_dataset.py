import torch
import torchvision
import torchvision.transforms as transforms
from pathlib import Path


DATA_ROOT = Path(__file__).resolve().parent.parent / "data"

def get_dataset(val_ratio = 0.1):
    
    norm_mean = [0.4914, 0.4822, 0.4465]
    norm_std = [0.2023, 0.1994, 0.2010]

    base_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std)
    ])

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std),
        transforms.RandomErasing(scale=(0.04, 0.2), ratio=(0.5, 2))
    ])

    full_train_dataset = torchvision.datasets.CIFAR10(
        root = str(DATA_ROOT),
        train = True,
        download = True,
        transform = base_transform
    )

    val_sz = int(len(full_train_dataset) * val_ratio)
    train_sz = len(full_train_dataset) - val_sz

    train_subset, val_subset = torch.utils.data.random_split(full_train_dataset, [train_sz, val_sz])

    # random_split returns Subset; changing Subset.transform has no effect because
    # samples are still read from the wrapped dataset's transform.
    train_base_dataset = torchvision.datasets.CIFAR10(
        root = str(DATA_ROOT),
        train = True,
        download = False,
        transform = train_transform
    )
    val_base_dataset = torchvision.datasets.CIFAR10(
        root = str(DATA_ROOT),
        train = True,
        download = False,
        transform = base_transform
    )

    train_dataset = torch.utils.data.Subset(train_base_dataset, train_subset.indices)
    val_dataset = torch.utils.data.Subset(val_base_dataset, val_subset.indices)
    
    test_dataset = torchvision.datasets.CIFAR10(
        root = str(DATA_ROOT),
        train = False,
        download = True,
        transform = base_transform
    )
    
    return train_dataset, val_dataset, test_dataset

def get_origin_dataset():
    

    base_transform = transforms.Compose([
        transforms.ToTensor()
    ])
    
    train_dataset = torchvision.datasets.CIFAR10(
        root = str(DATA_ROOT),
        train = True,
        download = True,
        transform = base_transform
    )
    
    test_dataset = torchvision.datasets.CIFAR10(
        root = str(DATA_ROOT),
        train = False,
        download = True,
        transform = base_transform
    )
    
    return train_dataset, test_dataset
