# 🎧 Multimodal Emotion Recognition

#### **Multimodal Self-Attention Network with Temporal Alignment for Audio-Visual Emotion Recognition**
Inyong Koo, Yeeun Seong, Minseok Son, Jaehyuk Jang, Changick Kim

![MMER](./ICASSP_overview.png)

This repository provides a pytorch implementation for the paper "Multimodal Self-Attention Network with Temporal Alignment for Audio-Visual Emotion Recognition (ICASSP 2026)".


## 📁 Project Structure

```
AVEmotionRecognition/
├── cache/                   # xlsr-Wav2Vec 2.0 pretrained weights
├── datasets/                # Raw and preprocessed datasets
├── OpenFace/                # OpenFace installation and binaries
└── src/
    ├── __init__.py
    ├── audio_cnn.py
    ├── AUsFeatureExtractor.py
    ├── create_trainval.py
    ├── dataset.py
    ├── demo.py
    ├── emo2vec.py
    ├── loss.py
    ├── model.py
    ├── pos_emb.py
    ├── rope_attention.py
    └── train.py
```

## 🚀 Getting Started
### 🛠️ Environment


This project was developed and tested under the following environment:

- Ubuntu 18.04
- Python: 3.8
- CUDA: 11.8
- PyTorch: 2.4.1 (cu118)

You can set up the environment using the commands below:

```
# Install PyTorch 2.4.1 (CUDA 11.8)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install required packages
pip install transformers librosa tensorboardX
```

For OpenFace installation, please refer to the official guide:

🔗 https://github.com/TadasBaltrusaitis/OpenFace/wiki/Unix-Installation


A full list of required packages and versions can be found in `env.txt`.

### 📁 Dataset Preparation

This project uses the **RAVDESS** and **CREMA-D** datasets.
They should be placed under `EmotionRecognition/datasets/` following the structure below:

```
AVEmotionRecognition/
└── datasets/
    ├── RAVDESS/
    │   ├── Actor_01~24/        # Video files for facial analysis (.mp4)
    │   ├── audios_16kHz/       # 16 kHz audio files (.wav)
    │   ├── extracted_AU/       # OpenFace AU features (.csv)
    │   └── fold/               # Train/Test split files (.csv)
    └── CREMA-D/
        ├── VideoFlash/         # Video files for facial analysis (.flv)
        ├── AudioWav/           # Audio files (.wav)
        ├── extracted_AU/       # OpenFace AU features (.csv)
        └── folds/              # Train/Test split files (.csv)
```

#### 🔹 CREMA-D Download

🔗 https://gitlab.com/cs-cooper-lab/crema-d-mirror

After downloading, extract AU features using:

```
python src/preprocessing.py --dataset CREMA-D
```

#### 🔹 RAVDESS Speech Download

🔗 https://zenodo.org/records/1188976#.Xpaa3i-caAP

Required files include:

- Audio_Speech_Actors_01-24.zip
- Video_Speech_Actor_01.zip
- …
- Video_Speech_Actor_24.zip

After extracting the archives, generate audio and AU features with:
```
python src/preprocessing.py --dataset RAVDESS
```

## 🧠 Model Training

Example command for full training:

```
python src/train.py \
    --exp_name <EXPERIMENT_NAME> \
    --dataset cremad \
    --use_audio \
    --use_video \
    --arch msa \                    # Use multimodal self-attention
    --pe_type tarope \              # Use TaRoPE positional encoding
    --use_ctm \                     # Enable CTM loss
    --random_drop                   # MOdality drop during training
```
Please refer to `src/train.py` for detailed training options.

## 🎬 Demo

```
# CREMA-D Pretrained Model
python src/demo.py \
    --num_classes 6 \
    --video <VIDEO_PATH> \
    --output <OUTPUT_PATH> \
    --model_ckpt <MODEL_PATH>
```
