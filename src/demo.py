#!/usr/bin/env python3
"""
demo.py

- Input: mp4 video
- Steps:
  1) Copy video to temp dir
  2) Run OpenFace FeatureExtraction via AUsFeatureExtractor.extract_features_OpenFace
  3) Read OpenFace CSV (you provided header with x_0..x_67, y_0..y_67 etc)
     -> compute bbox per frame from landmark coordinates (with padding)
  4) Extract audio (ffmpeg -> 16k mono)
  5) Segment audio with Silero VAD (get speech timestamps)
  6) Tokenize audio with Wav2Vec2Processor
  7) Run EmoTransformer multimodal inference (audio + AU)
  8) Render video: for each frame, draw bbox (from OpenFace landmarks) and left-side
     panel with per-label scores (global probs). Save output mp4.

"""

import os
import argparse
import shutil
import tempfile
import subprocess
import torch
import pandas as pd
import cv2
import numpy as np
from transformers import Wav2Vec2Processor
import soundfile as sf

# Local project imports: these must be in PYTHONPATH / same folder
from preprocessing import extract_features_OpenFace
from model import EmoTransformer
import time

from silero_vad import load_silero_vad, read_audio, get_speech_timestamps

# AU columns used at inference (same as before)
AU_COLUMNS = [
    "AU01_r", "AU02_r", "AU04_r", "AU05_r", "AU06_r", "AU07_r",
    "AU09_r", "AU10_r", "AU12_r", "AU14_r", "AU15_r", "AU17_r",
    "AU20_r", "AU23_r", "AU25_r", "AU26_r", "AU45_r",
    "AU01_c", "AU02_c", "AU04_c", "AU05_c", "AU06_c", "AU07_c",
    "AU09_c", "AU10_c", "AU12_c", "AU14_c", "AU15_c", "AU17_c",
    "AU20_c", "AU23_c", "AU25_c", "AU26_c", "AU28_c", "AU45_c"
]

LABELS_CREMAD = ['ANG', 'DIS', 'FEA', 'HAP', 'NEU', 'SAD'] # 6 class

def read_openface_and_compute_bbox(csv_path, landmark_count=68, pad_pixels=6):
    """
    Reads OpenFace CSV and returns:
      df: full dataframe
      au_arr: numpy array (T, D) or None
      bbox_by_frame: dict[int_frame] -> (x,y,w,h)

    Only frames with success==1 are used to compute bbox (if 'success' column exists).
    Landmark columns expected: x_0..x_{n-1} and y_0..y_{n-1} OR X_0.. / Y_0..
    """
    df = pd.read_csv(csv_path, sep=",", engine='python')
    # AU columns
    au_cols = [c for c in AU_COLUMNS if c in df.columns]
    au_arr = df[au_cols].values.astype(np.float32) if len(au_cols) > 0 else None

    bbox_by_frame = {}
    # try lowercase x_i/y_i first
    x_cols = [f"x_{i}" for i in range(landmark_count) if f"x_{i}" in df.columns]
    y_cols = [f"y_{i}" for i in range(landmark_count) if f"y_{i}" in df.columns]

    # fallback to uppercase X_i/Y_i
    if len(x_cols) < landmark_count or len(y_cols) < landmark_count:
        X_cols = [f"X_{i}" for i in range(landmark_count) if f"X_{i}" in df.columns]
        Y_cols = [f"Y_{i}" for i in range(landmark_count) if f"Y_{i}" in df.columns]
        # prefer uppercase if more complete
        if len(X_cols) >= landmark_count and len(Y_cols) >= landmark_count:
            x_cols = X_cols
            y_cols = Y_cols

    # Decide which rows to consider: only success==1 if column exists, else all rows
    if "success" in df.columns:
        # success column can be numeric or string; treat '1'/'1.0'/1 as success
        def is_success(v):
            try:
                return (str(v).strip() == "1") or (float(v) == 1.0)
            except Exception:
                return False
        success_mask = df["success"].apply(lambda v: is_success(v))
        rows_iter = df[success_mask].iterrows()
    else:
        rows_iter = df.iterrows()

    # if we have landmarks, compute bbox per selected frame rows
    if len(x_cols) >= 10 and len(y_cols) >= 10:
        # ensure consistent ordering (x_0..x_67 etc)
        x_cols = sorted(x_cols, key=lambda s: int(s.split("_")[-1]))
        y_cols = sorted(y_cols, key=lambda s: int(s.split("_")[-1]))
        for _, row in rows_iter:
            # frame index (OpenFace usually produces 0-based frame index)
            if "frame" not in df.columns:
                continue
            frame_idx = int(row["frame"])
            xs = row[x_cols].to_numpy(dtype=float)
            ys = row[y_cols].to_numpy(dtype=float)
            # remove nans
            valid = (~np.isnan(xs)) & (~np.isnan(ys))
            if valid.sum() == 0:
                continue
            xs = xs[valid]; ys = ys[valid]
            x_min, x_max = float(xs.min()), float(xs.max())
            y_min, y_max = float(ys.min()), float(ys.max())
            # add padding in pixels
            x = int(max(0, np.floor(x_min - pad_pixels)))
            y = int(max(0, np.floor(y_min - pad_pixels)))
            w = int(max(1, np.ceil(x_max - x_min + 2 * pad_pixels)))
            h = int(max(1, np.ceil(y_max - y_min + 2 * pad_pixels)))
            bbox_by_frame[frame_idx] = (x, y, w, h)
    else:
        # No landmarks found -> bbox_by_frame remains empty
        pass

    return df, au_arr, bbox_by_frame

def extract_audio_from_video(video_path, out_wav_path, sr=16000):
    cmd = ["ffmpeg", "-y", "-i", str(video_path), "-ac", "1", "-ar", str(sr), "-vn", str(out_wav_path)]
    completed = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if completed.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {completed.stderr.decode('utf-8')}")
    return out_wav_path

def draw_score_panel(frame, labels, probs, top_left=(10,10), bar_width=110, line_h=26, font_scale=0.55, scale = 1.0, opacity=0.5):
    x0, y0 = top_left
    bar_width = int(bar_width * scale)
    line_h = int(line_h * scale)
    font_scale = font_scale * scale
    panel_h = max((len(labels) * line_h) + int(12 * scale), int(40 * scale))
    panel_w = int(bar_width * 2.2)
    offset = int(6 * scale)
    
    # overlay 생성
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0 - offset, y0 - offset), (x0 + panel_w, y0 + panel_h),
                  (0, 0, 0), thickness=-1, lineType=cv2.LINE_AA)

    # overlay를 원본 frame과 합성 (opacity 적용)
    cv2.addWeighted(overlay, opacity, frame, 1 - opacity, 0, frame)
    
    for i, (lab, p) in enumerate(zip(labels, probs)):
        y = y0 + i * line_h + offset
        txt = f"{lab}: {p:.2f}"
        cv2.putText(frame, txt, (x0 + offset, y + int(16 * scale)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1, cv2.LINE_AA)
        bx = x0 + bar_width
        bh = int(10 * scale)
        cv2.rectangle(frame, (bx, y + offset), (bx + bar_width, y + offset + bh), (80, 80, 80), -1)
        fill = int(bar_width * float(p))
        cv2.rectangle(frame, (bx, y + offset), (bx + fill, y + offset + bh), (50, 170, 50), -1)
    return frame

def downsample_by_grouping(X: torch.Tensor, src_fps: int, target_fps: int, target_len: int = None):
    N, C = X.shape
    duration = N / src_fps

    if target_len is None:
        target_len = int(torch.floor(torch.tensor(duration * target_fps)).item())

    if target_len <= 0:
        # edge case safety
        target_len = 1

    group_size = float(N) / float(target_len)
    src_indices = torch.arange(N, device=X.device, dtype=torch.float32)
    groups = torch.floor(src_indices / group_size).long()
    groups = torch.clamp(groups, 0, target_len - 1)

    # 그룹별 합 (scatter_add)
    sums = torch.zeros((target_len, C), device=X.device, dtype=X.dtype)
    counts = torch.zeros((target_len,), device=X.device, dtype=X.dtype)

    sums.index_add_(0, groups, X)
    counts.index_add_(0, groups, torch.ones(N, device=X.device, dtype=X.dtype))

    counts = counts.unsqueeze(-1)  # (target_len, 1)
    counts_safe = counts.clone()
    counts_safe[counts_safe == 0] = 1  # avoid div0

    Y = sums / counts_safe
    return Y

def make_utterance(speech_timestamps, min_len=2.0, max_gap=1.0):
    i = 0
    n = len(speech_timestamps)
    out = []
    while i < n:
        cur_s, cur_e = speech_timestamps[i]['start'], speech_timestamps[i]['end']
        cur_dur = cur_e - cur_s
        if cur_dur >= min_len:
            out.append({'start': cur_s, 'end': cur_e})
            i += 1
            continue
        # otherwise try merging with next segments
        j = i
        merged_s, merged_e = cur_s, cur_e
        merged_dur = cur_dur
        while merged_dur < min_len and j+1 < n:
            next_s, next_e = speech_timestamps[j+1]['start'], speech_timestamps[j+1]['end']
            gap = next_s - merged_e
            if gap <= max_gap:
                # merge
                merged_e = next_e
                merged_dur = merged_e - merged_s
                j += 1
                if merged_dur >= min_len:
                    out.append({'start': merged_s, 'end': merged_e})
                    break
                else:
                    continue
            else:
                break
        i = j + 1 
    return out

def build_min_args(args):
    class A: pass
    a = A()
    a.use_audio = True
    a.use_video = not args.audio_only
    a.use_au = True
    a.d_model = args.d_model
    a.pe_type = args.pe_type
    a.arch = args.arch
    a.num_layers = args.num_layers
    a.p_model = args.p_model
    a.model_id = args.model_id
    a.cache_dir = args.cache_dir
    a.random_drop = False
    a.use_mp = args.use_mp
    return a

def main():
    parser = argparse.ArgumentParser(description="Demo: use OpenFace landmarks to compute bbox and overlay")
    parser.add_argument('--video', required=True, help='Input video path (mp4)')
    parser.add_argument('--output', type=str, default=None, help='Output video path (mp4)')
    parser.add_argument('--openface', help='OpenFace root (contains build/bin/FeatureExtraction)',
                        default='../OpenFace')
    parser.add_argument('--model_ckpt', required=True)
    parser.add_argument('--model_id', type=str, default='jonatasgrosman/wav2vec2-large-xlsr-53-english')
    parser.add_argument('--cache_dir', type=str, default='./cache')
    parser.add_argument('--num_classes', type=int, default=8)
    parser.add_argument('--d_model', type=int, default=512)
    parser.add_argument('--pe_type', type=str, default='rope')
    parser.add_argument('--arch', type=str, default='msa')
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--p_model', type=int, default=128)
    parser.add_argument('--use_mp', action='store_true')
    parser.add_argument('--label_map', type=str, default=None)
    parser.add_argument('--audio_only', action='store_true', help='If set, use only audio modality (no AU)')
    args = parser.parse_args()
    
    if args.output == None:
        args.output = os.path.splitext(args.video)[0] + "_pred.mp4"

    if args.num_classes == 6:
        LABELS = LABELS_CREMAD
        
    tmp_dir = './demo'
    #tmp_dir = tempfile.mkdtemp(prefix="demo_multimod_")
    try:
        video_basename = os.path.basename(args.video)
        base_no_ext = os.path.splitext(video_basename)[0]
        tmp_video = os.path.join(tmp_dir, video_basename)
        shutil.copy2(args.video, tmp_video)
        
        start_time = time.time()
        step_time = start_time
        
        if args.audio_only:
            au_tensor = torch.zeros((1, 1, 1), dtype=torch.float32)
            au_mask = torch.zeros((1, 1), dtype=torch.bool)
        else:
            # 1) Run OpenFace (produces CSV)
            openface_out = os.path.join(tmp_dir, "openface_out")
            os.makedirs(openface_out, exist_ok=True)
            print(f"[{time.time()-start_time:.1f}s] Running OpenFace FeatureExtraction...")
            extract_features_OpenFace(video_basename, tmp_dir, args.openface, openface_out, static="")

            csv_path = os.path.join(openface_out, base_no_ext, base_no_ext + ".csv")
            if not os.path.exists(csv_path):
                raise FileNotFoundError(f"Expected OpenFace CSV at {csv_path}")

            print("Reading OpenFace CSV and computing bbox from landmarks...")
            df_of, au_arr, bbox_by_frame = read_openface_and_compute_bbox(csv_path, landmark_count=68, pad_pixels=6)

            if au_arr is None:
                raise RuntimeError("No AU columns found in OpenFace CSV. Model expects AU features.")
            au_tensor = torch.from_numpy(au_arr).unsqueeze(0)  # (1, T_video, D)
            au_mask = torch.ones((1, au_tensor.size(1)), dtype=torch.bool)

            print(f"Done! (t={time.time()-step_time:.2f}s)")
            step_time = time.time()
        
        # 2) Extract audio
        wav_path = os.path.join(tmp_dir, base_no_ext + ".wav")
        print(f"[{time.time()-start_time:.1f}s] Extracting audio via ffmpeg...")
        extract_audio_from_video(tmp_video, wav_path, sr=16000)

        print(f"Done! (t={time.time()-step_time:.2f}s)")
        step_time = time.time()

        # 3) Tokenizer setup (processor loaded once)
        processor = Wav2Vec2Processor.from_pretrained(args.model_id, cache_dir=args.cache_dir)
        waveform, sr = sf.read(wav_path)

        # ensure mono numpy array
        if waveform.ndim > 1:
            waveform = waveform.mean(axis=1)
        audio_duration = waveform.shape[0] / float(sr)
        print(f"Audio duration: {audio_duration:.3f}s, samples: {waveform.shape[0]}")

        print(f"Tokenizer loaded... (t={time.time()-step_time:.2f}s)")
        step_time = time.time()

        # Apply VAD
        print("Applying VAD to audio...")
        model_vad = load_silero_vad()
        speech_timestamps = get_speech_timestamps(waveform, model_vad, threshold=0.3, return_seconds=True)
        print("Raw speech segments from VAD:")
        for ts in speech_timestamps:
            print(f"  {ts['start']:.2f}s - {ts['end']:.2f}s, duration {(ts['end'] - ts['start']):.2f}s")
        chunks = make_utterance(speech_timestamps, min_len=0.0, max_gap=2.0)
        print("Detected speech segments:")
        for ts in chunks:
            print(f"  {ts['start']:.2f}s - {ts['end']:.2f}s, duration {(ts['end'] - ts['start']):.2f}s")
            
        # 4) load model
        model_args = build_min_args(args)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(device)
        model = EmoTransformer(model_args, num_classes=args.num_classes)
        model.to(device)

        ckpt = torch.load(args.model_ckpt, map_location=device)
        model.load_state_dict(ckpt, strict=False)
        
        print(f"Loading model... (t={time.time()-step_time:.2f}s)")
        step_time = time.time()
        model.eval()

        # -------------------------
        # Segment-wise inference
        # -------------------------
        # global 10Hz timeline length
        TARGET_FPS = 10
        global_pred_len = int(np.ceil(audio_duration * TARGET_FPS))
        pred_10fps_full = torch.zeros((global_pred_len, args.num_classes), dtype=torch.float32, device=device)

        video_fps = 30.0  # assume 30fps input video from OpenFace
            
        # For each speech segment, run model on that short audio + aligned AU
        for seg_idx, ts in enumerate(chunks):
            start_s = float(ts['start'])
            end_s = float(ts['end'])
            if end_s <= start_s:
                continue
            
            # audio samples slice
            s_audio = int(np.floor(start_s * sr))
            e_audio = int(np.ceil(end_s * sr))
            s_audio = max(0, min(s_audio, waveform.shape[0]-1))
            e_audio = max(s_audio+1, min(e_audio, waveform.shape[0]))
            
            seg_wave = waveform[s_audio:e_audio]
            if seg_wave.size == 0:
                continue
            
            # tokenizer (returns tensors on cpu)
            proc_out = processor(seg_wave, sampling_rate=sr, return_tensors="pt", padding=True)
            input_values = proc_out.input_values.to(device)  # (1, L, D_audio)
            attention_mask = proc_out.attention_mask.to(device) if 'attention_mask' in proc_out else None

            if args.audio_only:
                seg_au = torch.zeros((1, 1, 1), dtype=torch.float32).to(device)
                seg_au_mask = torch.zeros((1, 1), dtype=torch.bool).to(device)
            else:
                # align AU: compute corresponding video-frame indices for segment
                s_video = int(np.floor(start_s * video_fps))
                e_video = int(np.ceil(end_s * video_fps))  # exclusive-ish
                s_video = max(0, min(s_video, au_tensor.size(1)-1))
                e_video = max(s_video+1, min(e_video, au_tensor.size(1)))

                seg_au = au_tensor[:, s_video:e_video, :].to(device)  # (1, T_seg, D_video)
                seg_au_mask = au_mask[:, s_video:e_video].to(device)  # (1, T_seg)
            
            input_dict = {
                'audio': input_values,
                'audio_mask': attention_mask if attention_mask is not None else None,
                'video': seg_au,
                'video_mask': seg_au_mask,
                'modality': 'both'
            }
            with torch.no_grad():
                pred_seg = model(input_dict, debug=True) # (T_seg, num_classes)
            
            # normalize shape: ensure (T_seg, C)
            
            if pred_seg.dim() == 3 and pred_seg.size(0) == 1:
                pred_seg = pred_seg.squeeze(0)
            
            # compute global indices in 10Hz grid
            s_global = int(np.floor(start_s * TARGET_FPS))
            # If model produced slightly different length, use min
            seg_len = pred_seg.size(0)
            e_global = s_global + seg_len  # exclusive

            # clamp within pred_10fps_full
            s_global = max(0, s_global)
            e_global = min(global_pred_len, e_global)
            take_len = e_global - s_global
            if take_len <= 0:
                continue
            # pick portion of pred_seg that maps into [gs:ge)
            pred_10fps_full[s_global:e_global, :] = pred_seg[:take_len, :]
            pred_label = pred_seg.mean(dim=0).argmax().item()
            print(f"Segment {seg_idx}: {start_s:.2f}-{end_s:.2f}s (seg_len {(end_s - start_s):.2f}s), prediction: {LABELS[pred_label]}")

        pred_10fps = pred_10fps_full.cpu()
        print(f"Forward pass... Done! (t={time.time()-step_time:.2f}s)")
        step_time = time.time()
        
        
        # 5) Render overlay video using bbox_by_frame (landmark-based)
        print(f"[{time.time()-start_time:.1f}s] Rendering overlay video using landmark-based bbox...")
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            raise RuntimeError("Cannot open input video for overlay.")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        tmp_noaudio = os.path.join(tmp_dir, f"{base_no_ext}_noaudio.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out_vid = cv2.VideoWriter(tmp_noaudio, fourcc, fps, (w, h))
        font_scale = max(int(h / 720.0), 1)
        frame_idx = 0
        # prepare a default probs vector to avoid UnboundLocalError
        default_probs = np.zeros((args.num_classes,), dtype=np.float32)
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            # draw bbox if exists
            timestamp = frame_idx / fps
            
            
            # sample prediction at 10Hz grid
            idx_10hz = int(np.floor(timestamp * TARGET_FPS))
            if idx_10hz < 0 or idx_10hz >= pred_10fps.size(0):
                probs = default_probs
            else:
                probs = pred_10fps[idx_10hz].cpu().numpy()
            
            #print('Frame {}: time {:.2f}s, probs {}'.format(frame_idx, timestamp, probs))
            if not args.audio_only:
                in_face = frame_idx in bbox_by_frame
                if in_face:
                    x, y, ww, hh = bbox_by_frame[frame_idx]
                    # clamp
                    x = max(0, min(x, w - 1))
                    y = max(0, min(y, h - 1))
                    ww = max(1, min(ww, w - x))
                    hh = max(1, min(hh, h - y))
                    # bounding box
                    cv2.rectangle(frame, (x, y), (x + ww, y + hh), (0, 255, 0), 2 * font_scale, lineType=cv2.LINE_AA)
                    # top-1 label
                    topk = np.argmax(probs) if np.any(probs) else 0
                    txt = f"{LABELS[topk]}: {probs[topk]:.2f}"
                    if probs[topk] > 0.0:
                        cv2.putText(frame, txt, (x, max(12, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6* font_scale, (255, 255, 255), 2* font_scale, cv2.LINE_AA)
                else:
                    # put prediction on the center of the frame
                    topk = np.argmax(probs) if np.any(probs) else 0
                    txt = f"{LABELS[topk]}: {probs[topk]:.2f}"
                    if probs[topk] > 0.0:
                        cv2.putText(frame, txt, (int(w/2) - 60, int(h/2)), cv2.FONT_HERSHEY_SIMPLEX, 1.0 * font_scale, (255, 255, 255), 2* font_scale, cv2.LINE_AA)
            else:
                # darken the frame
                overlay = frame * 0
                cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
                
                # put prediction on the center of the frame
                topk = np.argmax(probs) if np.any(probs) else 0
                txt = f"{LABELS[topk]}: {probs[topk]:.2f}"
                if probs[topk] > 0.0:
                    cv2.putText(frame, txt, (int(w/2) - 60, int(h/2)), cv2.FONT_HERSHEY_SIMPLEX, 1.0 * font_scale, (255, 255, 255), 2* font_scale, cv2.LINE_AA)
                    
            # draw score panel (top-left), scaled by frame size
            frame = draw_score_panel(frame, LABELS, probs, top_left=(12, 12), scale= 0.5 * font_scale)

            out_vid.write(frame)
            frame_idx += 1

        cap.release()
        out_vid.release()
        
        # --- mux the previously extracted WAV (wav_path) into the rendered (no-audio) video using ffmpeg ---
        # Ensure wav_path exists
        if not os.path.exists(wav_path):
            print(f"Warning: extracted wav not found at {wav_path}. Final video saved without audio at {tmp_noaudio}")
            # Optionally move tmp_noaudio to final output
            shutil.move(tmp_noaudio, args.output)
        else:
            final_out = args.output
            # Use wav_path as audio input (1) and tmp_noaudio as video input (0)
            ffmpeg_cmd = [
                "ffmpeg", "-y",
                "-i", tmp_noaudio,   # video (no audio)
                "-i", wav_path,      # wav audio
                "-map", "0:v:0",     # video from first input
                "-map", "1:a:0",     # audio from second input (wav)
                "-c:v", "copy",      # copy video (no re-encode)
                "-c:a", "aac",       # encode audio to aac
                "-b:a", "192k",
                "-shortest",
                final_out
            ]
            try:
                completed = subprocess.run(ffmpeg_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
                # remove temporary no-audio file
                try:
                    os.remove(tmp_noaudio)
                except Exception:
                    pass
                print(f"Saved overlay video with extracted audio to: {final_out}")
            except subprocess.CalledProcessError as e:
                err = e.stderr.decode("utf-8", errors="ignore")
                print("ffmpeg failed to mux WAV audio. Keeping no-audio video at:", tmp_noaudio)
                print("ffmpeg stderr:", err)
                # fallback: move no-audio to final output
                shutil.move(tmp_noaudio, final_out)
                
        print(f"Done! (t={time.time()-step_time:.2f}s)")
        step_time = time.time()

        print("Saved overlay video to:", args.output)
    finally:
        pass
        #shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
