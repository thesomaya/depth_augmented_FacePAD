import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from torch.utils.tensorboard import SummaryWriter

import utils
from models import DualBranchMobileNet, MultiChannelCNN, DepthAuxiliaryMobileNet, CNN3ch, MobileNetStudent
from datasets import VideoDataset3ch_OULU, VideoDataset4ch_OULU, VideoDataset3ch, VideoDataset4ch
from utils import create_log_directory, AdaptiveCenterCropAndResize, collate_fn, save_checkpoint, train_epoch, validate_epoch, train_epoch_distill, validate_epoch_student

############### Args ##########################
def parse_args():
    parser = argparse.ArgumentParser(description='Train Model with RGB + Depth input')
    parser.add_argument('--log_dir', type=str, default='/content/logs', help='Path to save training logs and checkpoints')
    parser.add_argument('--gpu', type=int, default=0, help='GPU device number')
    parser.add_argument('--num_epochs', type=int, default=100, help='num_epochs for training the model (early stopping applied)')
    parser.add_argument('--num_frames', type=int, choices=[1], default=1, help='Number of frames for each video')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size for training')
    parser.add_argument('--model', type=str, default='DB', choices=['3ch', 'DB', '4ch', 'Aux', 'KD'], help='Model to be trained')
    parser.add_argument('--chkpt_path', type=str, default='', help='Teacher model checkpoint path (.pth) for knowledge distillation (model=KD)')
    parser.add_argument('--orig_dataset_path', type=str, default='/content/data', help='Path to original video dataset')
    parser.add_argument('--depth_dataset_path', type=str, default='/content/data_depth', help='Path to cached depth map dataset (videos)')
    parser.add_argument('--protocol_root', type=str, default='/content/data/Baseline', help='Folder that contains Protocol_1 ... Protocol_4')
    parser.add_argument('--dataset', type=str, default='OULU', choices=['RA', 'RM', 'RY', 'OULU'], help='Dataset to be used')
    parser.add_argument('--protocol', type=str, default='1', help='OULU-NPU dataset protocol being trained')
    parser.add_argument('--n_split', type=str, default='6', help='OULU-NPU dataset split for protocol 3 & 4')
    parser.add_argument('--exp_description', type=str, default='Train Model with RGB+Depth 4channel input, channel expansion, MobileNetv3Large (With pretrained weights), OULU-NPU train data, Protocol-1')
    return parser.parse_args()
args = parse_args()

log_dir = create_log_directory(base_dir=args.log_dir)

print('\n############### Args ##########################')
for arg, value in vars(args).items():
    print(f"{arg}: {value}")
print('################################################\n')

with open(os.path.join(log_dir, 'training_log.txt'), 'w') as log_file:
    log_file.write('############### Args ##########################\n')
    for arg, value in vars(args).items():
        log_file.write(f"{arg}: {value}\n")
    log_file.write('################################################\n')
    log_file.write('\n')
######################################################

transform = transforms.Compose([AdaptiveCenterCropAndResize((224, 224))])


def oulu_list(split):
    # split is 'Train' or 'Dev'
    folder = os.path.join(args.protocol_root, f'Protocol_{args.protocol}')
    if args.protocol in ('3', '4'):
        return os.path.join(folder, f'{split}_{args.n_split}.txt')
    return os.path.join(folder, f'{split}.txt')


if args.model == '3ch':
    if args.dataset == 'OULU':
        train_dataset = VideoDataset3ch_OULU(
            orig_root_dir=args.orig_dataset_path + '/Train_files',
            file_list_path=oulu_list('Train'),
            transform=transform,
            num_frames=args.num_frames,
            is_train=True,
            protocol=args.protocol
        )
        val_dataset = VideoDataset3ch_OULU(
            orig_root_dir=args.orig_dataset_path + '/Dev_files',
            file_list_path=oulu_list('Dev'),
            transform=transform,
            num_frames=args.num_frames,
            is_train=False,
            protocol=args.protocol
        )
    else:
        train_dataset = VideoDataset3ch(
            orig_root_dir=args.orig_dataset_path + '/train',
            transform=transform,
            num_frames=args.num_frames,
            is_train=True
        )
        val_dataset = VideoDataset3ch(
            orig_root_dir=args.orig_dataset_path + '/devel',
            transform=transform,
            num_frames=args.num_frames,
            is_train=False
        )
else:  # for depth augmented models
    if args.dataset == 'OULU':
        train_dataset = VideoDataset4ch_OULU(
            orig_root_dir=args.orig_dataset_path + '/Train_files',
            depth_root_dir=args.depth_dataset_path + '/Train_files',
            file_list_path=oulu_list('Train'),
            transform=transform,
            num_frames=args.num_frames,
            is_train=True,
            protocol=args.protocol
        )
        val_dataset = VideoDataset4ch_OULU(
            orig_root_dir=args.orig_dataset_path + '/Dev_files',
            depth_root_dir=args.depth_dataset_path + '/Dev_files',
            file_list_path=oulu_list('Dev'),
            transform=transform,
            num_frames=args.num_frames,
            is_train=False,
            protocol=args.protocol
        )
    else:
        train_dataset = VideoDataset4ch(
            orig_root_dir=args.orig_dataset_path + '/train',
            depth_root_dir=args.depth_dataset_path + '/train',
            transform=transform,
            num_frames=args.num_frames,
            is_train=True
        )
        val_dataset = VideoDataset4ch(
            orig_root_dir=args.orig_dataset_path + '/devel',
            depth_root_dir=args.depth_dataset_path + '/devel',
            transform=transform,
            num_frames=args.num_frames,
            is_train=False
        )

train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, pin_memory=True)
print(f"Training samples: {len(train_dataset)}, Validation samples: {len(val_dataset)}")
print(f'Train data loader length: {len(train_loader)}, Val data loader length: {len(val_loader)}\n')

########################## Model Instantiation ##########################

device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')

if args.model == 'DB':
    model = DualBranchMobileNet(num_classes=2).to(device)
elif args.model == 'Aux':
    model = DepthAuxiliaryMobileNet(num_classes=2).to(device)
elif args.model == '4ch':
    model = MultiChannelCNN(num_classes=2).to(device)
elif args.model == '3ch':
    model = CNN3ch(num_classes=2).to(device)
elif args.model == 'KD':
    model = MobileNetStudent(num_classes=2).to(device)  # the student is the model being trained
    checkpoint = torch.load(args.chkpt_path, map_location=device)
    teacher_model = DualBranchMobileNet(num_classes=2).to(device)
    teacher_model.load_state_dict(checkpoint['model_state_dict'])
    teacher_model.eval()
    for param in teacher_model.parameters():
        param.requires_grad = False
else:
    raise ValueError("Invalid model choice. Choose from ['3ch', 'DB', '4ch', 'Aux', 'KD'].")

########################## Train ##########################

optimizer = optim.Adam(model.parameters(), lr=1e-4)
criterion = nn.CrossEntropyLoss()

if args.model == 'KD':
    alpha = 0.7  # weight for distillation loss
    temperature = 3.0
    criterion_KL = nn.KLDivLoss(reduction='batchmean')

writer = SummaryWriter(log_dir=log_dir)
checkpoint_dir = os.path.join(log_dir, 'checkpoints')
os.makedirs(checkpoint_dir, exist_ok=True)

# utils.py reads these two as globals
utils.device = device
utils.checkpoint_dir = checkpoint_dir

best_val_loss = float('inf')
early_stopping_counter = 0
early_stopping_patience = 10

num_epochs = args.num_epochs
for epoch in range(num_epochs):

    if args.model == 'KD':
        train_loss, train_acc = train_epoch_distill(
            model, teacher_model, train_loader, criterion, criterion_KL, optimizer,
            alpha, temperature, epoch
        )
        val_loss, val_acc = validate_epoch_student(model, val_loader, criterion)
    else:
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, epoch)
        val_loss, val_acc = validate_epoch(model, val_loader, criterion)

    with open(os.path.join(log_dir, 'training_log.txt'), 'a') as log_file:
        log_file.write(f"Epoch {epoch+1}, Training Loss: {train_loss}, Training Acc: {train_acc}\n")
        log_file.write(f"Epoch {epoch+1}, Validation Loss: {val_loss}, Validation Acc: {val_acc}\n")
        log_file.write("\n")
    writer.add_scalars('Loss', {'train': train_loss, 'val': val_loss}, epoch)
    writer.add_scalars('Accuracy', {'train': train_acc, 'val': val_acc}, epoch)
    print(f"Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        early_stopping_counter = 0
        is_best = True
    else:
        early_stopping_counter += 1
        is_best = False

    save_checkpoint({
        'epoch': epoch + 1,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_loss': train_loss,
        'val_loss': val_loss,
        'val_acc': val_acc,
    }, is_best=is_best, filename=f"checkpoint_epoch_{epoch + 1}.pth")

    if early_stopping_counter >= early_stopping_patience:
        print("Early stopping triggered")
        with open(os.path.join(log_dir, 'training_log.txt'), 'a') as log_file:
            log_file.write("Early stopping triggered")
        break

writer.close()
