import os
import sys
import argparse
import logging
from tqdm import tqdm

# Extend sys.path to import modules from parent directories
sys.path.extend(['.', '..', '../../', '../../../'])

# HuggingFace & audio model imports
from transformers import AutoConfig, Wav2Vec2Model, Wav2Vec2Processor

# Data loading utilities
from torch.utils.data import DataLoader
import torch
import torch.nn.functional as F

# loggin
from tensorboardX import SummaryWriter

# Local modules
from dataset import EmoDataset, pad_collate_fn
from model import EmoTransformer
from model_ablation import EmoTransformerTwostream

import random
import numpy as np

def seed_libs(seed=2020):
    """
       Fix the seeds for the random generators of torch and other libraries
       :param seed: Seed to pass to the random seed generators
       """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)


def seed_torch(seed=2020):
    """
    Fix the seeds for the random generators of torch and other libraries
    :param seed: Seed to pass to the random seed generators
    """

    seed_libs(2020)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Train multimodal emotion recognition model")
    parser.add_argument('--dataset',type=str, default='ravdess', choices=['ravdess', 'cremad'])
    parser.add_argument('--cache_dir', type=str, default='./cache')
    parser.add_argument('--model_id', type=str, default='jonatasgrosman/wav2vec2-large-xlsr-53-english')
    parser.add_argument('--use_audio', action='store_true')
    parser.add_argument('--use_video', action='store_true')
    parser.add_argument('--arch', type=str, default='msa', choices=['none', 'msa', 'sa', 'ca', 'saca', 'casa'])
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--exp_name', type=str, default='wav2vec2-xlsr')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--d_model', type=int, default=512)
    parser.add_argument('--p_model', type=int, default=128)
    parser.add_argument('--scheduler', type=str, default='linear', choices=['linear', 'cosine'])
    parser.add_argument('--use_neptune', action='store_true')
    parser.add_argument('--pe_type', type=str, default='learnable', choices=['time_based', 'learnable', 'rope', 'sinusoidal', 'tarope'])
    parser.add_argument('--use_ctm', action='store_true', help="Use cross temporal matching loss")
    parser.add_argument('--lambda_ctm', type=float, default=0.5, help="Weight for cross temporal matching loss")
    parser.add_argument('--random_drop', action='store_true', help="Use random modality drop during training")

    return parser.parse_args()


def setup_logging(log_path):
    """Configure logging format and file."""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    logging.basicConfig(
        filename=log_path,
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

def evaluate(model, modality, test_loader, device, global_steps, writer, best_accuracy, save_path, update_best=None):
    """Evaluate model on the validation set."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    all_labels = []
    all_preds = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating"):
            input_dict, labels = batch
            input_dict = {k: v.to(device) for k, v in input_dict.items()}
            input_dict['modality'] = modality
            labels = labels.to(device)

            output_dict = model(input_dict)
            outputs = output_dict['logits']
            loss = F.cross_entropy(outputs, labels)
            total_loss += loss.item()

            preds = torch.argmax(outputs, dim=-1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())

    accuracy = correct / total
    avg_loss = total_loss / len(test_loader)

    if modality == 'both':
        prefix=""
    else:
        prefix = f"{modality}_"
    
    # Logging
    writer.add_scalar(f'Eval/{prefix}loss', avg_loss, global_steps)
    writer.add_scalar(f'Eval/{prefix}accuracy', accuracy, global_steps)
    writer.add_scalar(f'Eval/{prefix}best_accuracy', best_accuracy, global_steps)

    logging.info(
        f"[Eval] Step {global_steps} — "
        'modality: ' + modality + ' ' +
        f"Loss: {avg_loss:.4f}, "
        f"Accuracy: {accuracy:.4f}, "
    )

    # Save final model checkpoint
    torch.save(model.state_dict(), os.path.join(save_path, "final_model.pth"))

    # Save best model checkpoint
    if update_best is None:
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            torch.save(model.state_dict(), os.path.join(save_path, "best_model.pth"))
            logging.info(f"New best model saved at step {global_steps} with accuracy {accuracy:.4f}")
            update_best = True
        else:
            update_best = False
    elif update_best is True:
        best_accuracy = accuracy
    else:
        pass
    return best_accuracy, update_best


def main():
    args = parse_args()
    seed_torch(seed=2020) #Set random seeds
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(device)
    
    # Load dataset
    if args.dataset=='ravdess':
        args.folds_dir = './datasets/RAVDESS/folds'
        args.out_dir = './results_ravdess'
        data_files = {
            "train": os.path.join(args.folds_dir, f"train{args.fold}.csv"),
            "validation": os.path.join(args.folds_dir, f"test{args.fold}.csv"),
        }
    elif args.dataset=='cremad':
        args.folds_dir = './crema-datasets/CREMA-D/fold'
        args.out_dir = './results_cremad'
        data_files = {
            "train": os.path.join(args.folds_dir, f"train.csv"),
            "validation": os.path.join(args.folds_dir, f"test.csv"),
        }
    
    # Create output directories
    save_path = os.path.join(args.out_dir, args.exp_name, f"fold{args.fold}")
    os.makedirs(save_path, exist_ok=True)
    setup_logging(os.path.join(save_path, "run.log"))

    logging.info("Arguments: " + str(vars(args)))

    writer = SummaryWriter(os.path.join(save_path, "tensorboard_logs"))
    
    processor = Wav2Vec2Processor.from_pretrained(args.model_id, cache_dir=args.cache_dir)
    train_dataset = EmoDataset(data_files["train"], processor=processor, use_audio=args.use_audio, use_video=args.use_video)
    test_dataset = EmoDataset(data_files["validation"], processor=processor, use_audio=args.use_audio, use_video=args.use_video)

    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Test dataset size: {len(test_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=pad_collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, collate_fn=pad_collate_fn)

    num_labels = train_dataset.num_labels

    if args.arch in ['none', 'msa']:
        model = EmoTransformer(args, num_labels)
    else:
        model = EmoTransformerTwostream(args, num_labels)
    model.freeze_feature_extractor()
    
    print("learnable parameters:" + str(sum(p.numel() for p in model.parameters() if p.requires_grad)))
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total_steps = len(train_loader) * args.epochs

    if args.scheduler == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    elif args.scheduler == 'linear':
        scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.0, total_iters=total_steps)

    best_accuracy = 0.0
    best_accuracy_audio = 0.0
    best_accuracy_video = 0.0
    global_steps = 0

    # --- Training Loop ---
    for epoch in range(args.epochs):
        for batch in tqdm(train_loader, desc=f"Training Epoch {epoch + 1}/{args.epochs}"):
            model.train()
            input_dict, labels = batch
            input_dict = {k: v.to(device) for k, v in input_dict.items()}
            labels = labels.to(device)

            global_steps += 1
            total_loss = 0.0
            output_dict = model(input_dict)
            logits = output_dict['logits']
            loss = F.cross_entropy(logits, labels)
            total_loss += loss
            #if 'ctm_loss' in output_dict:
            ctm_loss = output_dict['ctm_loss']
            if ctm_loss is not None:
                writer.add_scalar('Train/ctm_loss', ctm_loss.item(), global_steps)
                total_loss += args.lambda_ctm * ctm_loss

            total_loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            writer.add_scalar('Train/loss', loss.item(), global_steps)
            writer.add_scalar('Train/lr', scheduler.get_last_lr()[0], global_steps)

                    
        logging.info(f"[Train] Epoch {epoch + 1} — Loss: {loss.item():.4f}")
        best_accuracy, update_best = evaluate(
            model, 'both', test_loader, device, global_steps, writer, 
            best_accuracy, save_path, None
        )
        if args.random_drop:
            best_accuracy_audio, _ = evaluate(
                model, 'audio', test_loader, device, global_steps, writer, 
                best_accuracy_audio, save_path, update_best
            )
            best_accuracy_video, _ = evaluate(
                model, 'video', test_loader, device, global_steps, writer, 
                best_accuracy_video, save_path, update_best
            )


if __name__ == "__main__":
    main()