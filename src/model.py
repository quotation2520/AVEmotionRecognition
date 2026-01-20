import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Wav2Vec2Model

from rope_attention import *
from loss import mp_infonce
from pos_emb import TimeBasedPositionalEncoding, LearnablePositionalEncoding

def downsample_attention_mask(attn_mask, target_len):
    """
    Downsamples attention_mask to match the Wav2Vec2 feature length (e.g., 255),
    using linear interpolation to reach the target length.
    """
    B, L = attn_mask.shape
    attn_mask = attn_mask.float().unsqueeze(1)  # (B, 1, L)
    attn_mask_ds = torch.nn.functional.interpolate(attn_mask, size=target_len, mode='linear')
    return attn_mask_ds.squeeze(1).bool()  # (B, target_len)

def downsample_by_grouping(X: torch.Tensor, mask: torch.Tensor, src_fps: int, target_fps: int, target_len: int = None):
    """
    X: (N, C) torch.Tensor
    mask: (N,) torch.BoolTensor, True=valid
    src_fps: Original FPS (ex: 30)
    target_fps: Target FPS (ex: 10)
    target_len: total number of timestamps (if None, calculate by duration)
    """
    N, C = X.shape
    duration = N / src_fps

    if target_len is None:
        target_len = int(torch.floor(torch.tensor(duration * target_fps)).item())
    if target_len == 0:
        return torch.zeros((0, C), device=X.device, dtype=X.dtype)
    group_size = N / target_len
    src_indices = torch.arange(N, device=X.device, dtype=torch.float32)
    groups = torch.floor(src_indices / group_size).long()
    groups = torch.clamp(groups, 0, target_len - 1)

    # 그룹별 합 (scatter_add)
    sums = torch.zeros((target_len, C), device=X.device, dtype=X.dtype)
    counts = torch.zeros((target_len,), device=X.device, dtype=X.dtype)

    sums.index_add_(0, groups, X * mask.unsqueeze(-1).float())
    counts.index_add_(0, groups, mask.float())

    counts = counts.unsqueeze(-1)  # (target_len, 1)
    counts_safe = counts.clone()
    counts_safe[counts_safe == 0] = 1  # avoid div0

    Y = sums / counts_safe
    return Y

class EmoTransformer(nn.Module):
    def __init__(self, args, num_classes):
        super().__init__()
        self.use_audio = args.use_audio
        self.use_video = args.use_video
        self.model_id = args.model_id
        self.num_classes = num_classes
        self.d_model = args.d_model
        self.pe_type = args.pe_type  # 'time_based' | 'learnable' | 'tarope' | 'sinusoidal' | 'tarope'
        self.use_ctm = getattr(args, 'use_ctm', False) and self.use_audio and self.use_video
        self.eta_a = 50  # Audio frames per second (e.g., 50 Hz for Wav2Vec2)
        self.eta_v = 30  # Video frames per second (e.g., 30 fps for AU features)
        self.arch = args.arch  # 'msa' | 'sa' | 'ca' | 'casa' | 'saca'
        self.random_drop = getattr(args, 'random_drop', False)  # Randomly drop one modality during training
        
        self.nhead = 8
        self.num_layers = args.num_layers
        self.dropout = 0.1
        
        if self.use_audio:
            self.audio_encoder = Wav2Vec2Model.from_pretrained(args.model_id, cache_dir=args.cache_dir)
            audio_dim = self.audio_encoder.config.hidden_size
            self.audio_tokenizer = nn.Sequential(
                nn.Linear(audio_dim, self.d_model),
                nn.LayerNorm(self.d_model),
            )
            self.audio_pos_encoder = self._get_positional_encoder(self.eta_a)

        if self.use_video:
            video_dim = 35  # AU feature dimensionality
            self.video_tokenizer = nn.Sequential(
                nn.Linear(video_dim, self.d_model),
                nn.LayerNorm(self.d_model),
            )
            self.video_pos_encoder = self._get_positional_encoder(self.eta_v)
        
        if self.use_ctm:
            self.p_model = getattr(args, 'p_model', self.d_model)
            if self.p_model > 0:
                self.proj_audio = nn.Linear(self.d_model, self.p_model)
                self.proj_video = nn.Linear(self.d_model, self.p_model)
            
        if self.arch == 'none':
            self.transformer_encoder = None
        
        elif self.pe_type == 'tarope':
            self.transformer_encoder = RoPETransformerEncoder(
                d_model=self.d_model,
                nhead=self.nhead,
                num_layers=self.num_layers,
                dim_feedforward=self.d_model * 4,
                dropout=self.dropout
            )
        else:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=self.d_model,
                nhead=self.nhead,
                dim_feedforward=self.d_model * 4,
                dropout=self.dropout,
                activation="gelu",
                batch_first=True
            )
            self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=self.num_layers)
            
        self.classifier = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(self.d_model, self.num_classes)
        )

    def _get_positional_encoder(self, eta):
        if self.pe_type == 'time_based':
            return TimeBasedPositionalEncoding(d_model=self.d_model, eta=eta)
        if self.pe_type == 'sinusoidal':
            return TimeBasedPositionalEncoding(d_model=self.d_model, eta=50)
        elif self.pe_type == 'learnable':
            return LearnablePositionalEncoding(d_model=self.d_model)
        else:  # RoPE
            return None
        
    def _build_time_stamps(self, Ta: int, Tv: int, device):
        """
        Build per-second timestamps shared across the batch (broadcast over B).
        Audio: η_a = sr / downsample_factor
        Video: η_v = video_fps
        """
        tA_1 = torch.arange(Ta, device=device, dtype=torch.float32) / max(self.eta_a, 1e-6)  # (Ta,)
        tB_1 = torch.arange(Tv, device=device, dtype=torch.float32) / max(self.eta_v, 1e-6)  # (Tv,)
        # Broadcast to batch: (B, Ta), (B, Tv)
        return tA_1.unsqueeze(0), tB_1.unsqueeze(0)
    
    def forward(self, input_dict, debug=False):
        use_audio = self.use_audio
        use_video = self.use_video

        if self.training and use_audio and use_video and self.random_drop:
            if torch.rand(1).item() < 0.5:
                if torch.rand(1).item() < 0.5:
                    use_audio = False
                else:
                    use_video = False
                    
        if use_audio:
            B = input_dict['audio'].size(0)
            device = input_dict['audio'].device
        elif use_video:
            B = input_dict['video'].size(0)
            device = input_dict['video'].device
        else:
            raise ValueError("At least one of 'use_audio' or 'use_video' must be True.")

        modality = input_dict.get('modality', 'both')
        if modality == 'audio':
            use_video = False
        elif modality == 'video':
            use_audio = False
        # -------- Audio --------
        if use_audio:
            attention_mask = input_dict.get('audio_mask', None)
            outputs = self.audio_encoder(
                input_dict['audio'],
                attention_mask=attention_mask,
                return_dict=True
            )
            hidden_states = outputs.last_hidden_state  # (B, T, H)

            audio_features = self.audio_tokenizer(hidden_states)  # (B, T, d_model)
            
            if self.audio_pos_encoder is not None:  # If not using RoPE, add an additive PE
                audio_features = self.audio_pos_encoder(audio_features)

            if attention_mask is not None:
                audio_mask = downsample_attention_mask(attention_mask, hidden_states.size(1))  # True=valid
                eta_a = self.eta_a
        else:
            audio_features = torch.empty((B, 0, self.d_model), device=device)  # (B, 0, d_model)
            audio_mask = torch.empty((B, 0), dtype=torch.bool, device=device)  # (B, 0)
            eta_a = self.eta_a

        # -------- Video --------
        if use_video:
            video_features = input_dict['video']                       # (B, Tv, D)
            eta_v = self.eta_v
            video_features = self.video_tokenizer(video_features)   # (B, Tv, d_model)
            video_mask = input_dict.get('video_mask', None)  # (B, Tv), True=valid expected
            if self.video_pos_encoder is not None:
                video_features = self.video_pos_encoder(video_features)
        else:
            eta_v = self.eta_v
            video_features = torch.empty((B, 0, self.d_model), device=device)  # (B, 0, d_model)
            video_mask = torch.empty((B, 0), dtype=torch.bool, device=device)  # (B, 0)
        
        # ------- Modality Synchronization ------
        ctm_loss = None
        if self.use_ctm:
            if self.p_model > 0:
                proj_a = self.proj_audio(audio_features)  # (B, Ta, d_model)
                proj_v = self.proj_video(video_features)  # (B, Tv, d_model)
            else:
                proj_a = audio_features
                proj_v = video_features
            Ta, Tv = proj_a.size(1), proj_v.size(1)
            tA_1, tB_1 = self._build_time_stamps(Ta, Tv, device)   # (1,Ta), (1,Tv)
            tA = tA_1.expand(B, Ta).contiguous()
            tB = tB_1.expand(B, Tv).contiguous()

            ctm_loss = mp_infonce(
                zA=proj_a, zB=proj_v,
                tA=tA, tB=tB,
                maskA=audio_mask, maskB=video_mask,
            )

        transformer_mask = torch.cat([audio_mask, video_mask], dim=1)
        if self.arch == 'none':
            x = torch.cat([audio_features, video_features], dim=1)
            
        elif self.arch != 'msa':
            if self.pe_type == 'tarope':
                tau_a, tau_v = build_temporal_positions(
                    audio_len=audio_features.size(1) if use_audio else 0,
                    video_len=video_features.size(1) if use_video else 0,
                    eta_a=eta_a, eta_v=eta_v,
                    device=audio_features.device, dtype=audio_features.dtype,
                )
                # a_out, v_out = self.layers(a_out, v_out, tau_a, tau_v, a_mask, v_mask)
                for layer in self.layers:
                    a_out, v_out = layer(
                        audio_features, video_features,
                        tau_a=tau_a, tau_v=tau_v,
                        a_mask=audio_mask, v_mask=video_mask
                    )
            else:
                for layer in self.layers:
                    a_out, v_out = layer(audio_features, video_features, a_mask=audio_mask, v_mask=video_mask)        
            x = torch.cat([a_out, v_out], dim=1)
    
        else:
            x = torch.cat([audio_features, video_features], dim=1)
            if self.pe_type == 'tarope':
                tau_a, tau_v = build_temporal_positions(
                    audio_len=audio_features.size(1) if use_audio else 0,
                    video_len=video_features.size(1) if use_video else 0,
                    eta_a=eta_a, eta_v=eta_v, use_frame_rate=True,
                    device=x.device, dtype=x.dtype
                )  # (T,)
                tau_idx = torch.cat([tau_a, tau_v], dim=0)
                if self.pe_type == 'rope':
                    tau_idx = None
                x, attn_maps = self.transformer_encoder(
                    x, tau_idx=tau_idx, src_key_padding_mask=~transformer_mask
                )
            else:
                # -------- Transformer Encoder --------
                x = self.transformer_encoder(x, src_key_padding_mask=~transformer_mask)
        
        if debug: # apply classifier for each time step
            logits = self.classifier(x)
            audio_logits = logits[:, :audio_features.size(1), :] if use_audio else None
            video_logits = logits[:, audio_features.size(1):, :] if use_video else None
            
            t_fps = 10  # target fps
            # downsample to target fps (same as training)
            a_pred_10fps = downsample_by_grouping(audio_logits.squeeze(0), audio_mask.squeeze(0), eta_a, t_fps)
            if not use_video:
                pred_10fps = torch.softmax(a_pred_10fps / 4.0, dim=-1)  # temperature scaling
                return pred_10fps
            
            v_pred_10fps = downsample_by_grouping(video_logits.squeeze(0), video_mask.squeeze(0), eta_v, t_fps)
            
            # align lengths
            if len(a_pred_10fps) != len(v_pred_10fps):
                min_len = min(len(a_pred_10fps), len(v_pred_10fps))
                a_pred_10fps = a_pred_10fps[:min_len]
                v_pred_10fps = v_pred_10fps[:min_len]
            
            pred_10fps = (5.0 * a_pred_10fps + 3.0 * v_pred_10fps) / 8.0
            pred_10fps = torch.softmax(pred_10fps / 4.0, dim=-1) # temperature scaling
            return pred_10fps
            
        # -------- Pooling / CLS --------
        if transformer_mask is not None:
            length = transformer_mask.sum(dim=1, keepdim=True).float()
            cls_output = (x * transformer_mask.unsqueeze(-1)).sum(dim=1) / length
        else:
            cls_output = x.mean(dim=1)
        
        # -------- Classifier --------
        logits = self.classifier(cls_output)
        output_dict = {
            'logits': logits,
            'ctm_loss': ctm_loss,
        }
        return output_dict

    def freeze_feature_extractor(self):
        if hasattr(self, 'audio_encoder') and self.audio_encoder is not None:
            """Freeze the feature extractor layers of Wav2Vec2."""
            self.audio_encoder.feature_extractor._freeze_parameters()
