import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
import pandas as pd
import torchaudio
import torchvision
import numpy as np
import os
from tqdm import tqdm


import torch.utils.data as data
from PIL import Image
import functools
import librosa


# AU columns (same as AUsFeatureExtractor.save_embs_complete)
AU_COLUMNS = [
    "AU01_c", "AU02_c", "AU04_c", "AU05_c", "AU06_c", "AU07_c",
    "AU09_c", "AU10_c", "AU12_c", "AU14_c", "AU15_c", "AU17_c",
    "AU20_c", "AU23_c", "AU25_c", "AU26_c", "AU28_c", "AU45_c",
    "AU01_r", "AU02_r", "AU04_r", "AU05_r", "AU06_r", "AU07_r",
    "AU09_r", "AU10_r", "AU12_r", "AU14_r", "AU15_r", "AU17_r",
    "AU20_r", "AU23_r", "AU25_r", "AU26_r", "AU45_r",
]

def read_au_csv(au_csv_path):
    df = pd.read_csv(au_csv_path, sep=",", engine='python')
    cols_present = [c for c in AU_COLUMNS if c in df.columns]
    if len(cols_present) == 0:
        raise ValueError(f"No AU columns found in {au_csv_path}. Found: {df.columns.tolist()[:20]}")
    arr = df[cols_present].values.astype(np.float32)  # (T, D)
    success = (df["success"].values == 1)
    mask = (success == 1)
    return arr, cols_present, mask

class EmoDataset(Dataset):
    def __init__(self, csv_file, emotion2idx=None, processor=None, use_audio=True, use_video=False):
        self.use_audio = use_audio
        self.use_video = use_video
        if not use_audio and not use_video:
            raise ValueError("At least one modality (audio or video) must be enabled.")

        self.data = pd.read_csv(csv_file, sep='\t', engine='python')

        # Emotion mapping
        if emotion2idx is None:
            emotions = sorted(self.data['emotion'].unique())
            self.emotion2idx = {emo: idx for idx, emo in enumerate(emotions)}
            self.idx2emotion = {idx: emo for emo, idx in self.emotion2idx.items()}
        else:
            self.emotion2idx = emotion2idx

        self.num_labels = len(self.emotion2idx)
        self.processor = processor
        self.target_sampling_rate = 16000

        # Load all data into memory
        self.audio_data = []
        self.video_data = []
        self.labels = []
        self.ids = []

        for _, row in tqdm(self.data.iterrows(), desc="Loading Data"):
            self.ids.append(row['audio_path'].split('/')[-1].replace('.wav', ''))
            # --- Audio ---
            if self.use_audio:
                data_dict = {}
                waveform, sample_rate = torchaudio.load(row['audio_path'])
                if sample_rate != self.target_sampling_rate:
                    resampler = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=self.target_sampling_rate)
                    waveform = resampler(waveform)
                waveform = waveform.squeeze(0).numpy()
                proc_out = self.processor(waveform, sampling_rate=self.target_sampling_rate, return_tensors="pt", padding=True)
                data_dict['audio'] = proc_out['input_values'].squeeze(0)  # (T,)
                data_dict['audio_mask'] = proc_out['attention_mask'].squeeze(0).bool()  # (T,)
#                    if len(data_dict['audio']) > self.target_sampling_rate * 5:  # truncate to 5 seconds
#                        data_dict['audio'] = data_dict['audio'][:self.target_sampling_rate * 5]
#                        data_dict['audio_mask'] = data_dict['audio_mask'][:self.target_sampling_rate * 5]
                self.audio_data.append(data_dict)

            # --- AU ---
            if self.use_video:
                data_dict = {}
                au_features, au_cols, au_mask = read_au_csv(row['au_path'])  # (Tv, D)
                au_tensor = torch.tensor(au_features, dtype=torch.float32)
                data_dict['video'] = au_tensor  # (T, 35)
                data_dict['video_mask'] = torch.tensor(au_mask, dtype=torch.bool)  # (T,)
                self.video_data.append(data_dict)
                
            # --- Label ---
            label = torch.tensor(self.emotion2idx[row['emotion']], dtype=torch.long)
            self.labels.append(label)
        
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        data_dict = {}
        if self.use_audio:
            data_dict['audio'] = self.audio_data[idx]['audio']
            data_dict['audio_mask'] = self.audio_data[idx]['audio_mask']
        if self.use_video:
            data_dict['video'] = self.video_data[idx]['video']
            data_dict['video_mask'] = self.video_data[idx]['video_mask']
            
        data_dict['id'] = self.ids[idx]
        label = self.labels[idx]
        return data_dict, label


def pad_collate_fn(batch):
    """
    Collate function for padding variable-length inputs within a batch.

    Args:
        batch (list): List of tuples (input_dict, label)

    Returns:
        Tuple of (batched_input_dict, labels), where modalities are padded to max length.
    """
    input_dicts, labels = zip(*batch)
    batched_inputs = {}

    # --- Pad Audio Waveforms ---
    if 'audio' in input_dicts[0]:
        audio = [item['audio'] for item in input_dicts]
        padded_audio = pad_sequence(audio, batch_first=True)  # shape: (B, T_max)

        # Generate binary mask: True for valid time steps
        audio_mask = [item['audio_mask'] for item in input_dicts]
        audio_mask = pad_sequence(audio_mask, batch_first=True, padding_value=False)  # shape: (B, T_max)
        
        batched_inputs['audio'] = padded_audio
        batched_inputs['audio_mask'] = audio_mask

    # --- Pad AU Features ---
    if 'video' in input_dicts[0]:
        video = [item['video'] for item in input_dicts]
        padded_video = pad_sequence(video, batch_first=True)  # shape: (B, T_max, D)

        # Binary mask for AU sequence
        video_mask = [item['video_mask'] for item in input_dicts]
        video_mask = pad_sequence(video_mask, batch_first=True, padding_value=False)  # shape: (B, T_max)
        
        batched_inputs['video'] = padded_video
        batched_inputs['video_mask'] = video_mask

    labels = torch.stack(labels)  # shape: (B,)

    return batched_inputs, labels

def video_loader(video_dir_path):
    video = np.load(video_dir_path)
    video_data = []
    for i in range(np.shape(video)[0]):
        video_data.append(Image.fromarray(video[i, :, :, :]))
    return video_data

def load_audio(audiofile, sr):
    audios = librosa.core.load(audiofile)
    y = audios[0]
    return y, sr


def get_mfccs(y, sr):
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=10)
    return mfcc


def make_dataset(subset, annotation_path):
    with open(annotation_path, 'r') as f:
        annots = f.readlines()

    dataset = []
    for line in annots:
        filename, audiofilename, label, id, trainvaltest = line.split(';')
        if trainvaltest.rstrip() != subset:
            continue

        sample = {'video_path': filename,
                  'audio_path': audiofilename,
                  'label': int(label) - 1,
                  'id': int(id)}
        dataset.append(sample)
    return dataset