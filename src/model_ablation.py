import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from transformers import Wav2Vec2Model
from rope_attention import RoPECrossAttention, build_temporal_positions, RoPETransformerEncoderLayer
from loss import mp_infonce
from pos_emb import TimeBasedPositionalEncoding, LearnablePositionalEncoding

def get_total_downsampling_factor(feature_extractor):
    stride_product = 1
    for layer in feature_extractor.conv_layers:
        stride_product *= layer.conv.stride[0]
    return stride_product

def downsample_attention_mask(attn_mask, target_len):
    """
    Downsamples attention_mask to match Wav2Vec2 feature length.
    Uses interpolation to match the target length.
    """
    B, L = attn_mask.shape
    attn_mask = attn_mask.float().unsqueeze(1)  # (B, 1, L)
    attn_mask_ds = torch.nn.functional.interpolate(attn_mask, size=target_len, mode='linear')
    return attn_mask_ds.squeeze(1).bool()  # (B, target_len)

class SelfAttentionBlock(nn.Module):
    """
    Standard Transformer style: Self-Attn -> Add&Norm -> FFN -> Add&Norm
    mask: (B, T) with True=valid. Internally inverted to PyTorch format (True=PAD).
    """
    def __init__(self, d_model, nhead=8, dim_feedforward=None, dropout=0.1):
        super().__init__()
        dim_feedforward = dim_feedforward or 4 * d_model
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=nhead, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        key_padding_mask = (~mask) if mask is not None else None  # True=PAD
        attn_out, _ = self.self_attn(
            query=x, key=x, value=x, key_padding_mask=key_padding_mask, need_weights=False
        )
        x = self.norm1(x + attn_out)
        x_ff = self.ff(x)
        x = self.norm2(x + x_ff)
        return x

class CrossAttentionBlock(nn.Module):
    def __init__(self, d_model, nhead=8, dim_feedforward=None, dropout=0.1):
        super().__init__()
        dim_feedforward = dim_feedforward or 4 * d_model
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x_q, x_kv, q_mask=None, kv_mask=None):
        """
        x_q: (B, Tq, D), x_kv: (B, Tk, D)
        q_mask/kv_mask: (B, T) where True=valid, False=pad
        """
        key_padding_mask = None
        if kv_mask is not None:
            key_padding_mask = ~kv_mask  # True for PAD

        attn_output, _ = self.attn(
            query=x_q,
            key=x_kv,
            value=x_kv,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = self.norm1(x_q + attn_output)
        x_ff = self.ff(x)
        x = self.norm2(x + x_ff)
        return x

# --- Update: Optional Self-Attn with Bi-directional Cross Layer ---
class BiDirectionalCrossLayer(nn.Module):
    """
    Options:
      - use_self: bool  (Whether to enable Self-Attention)
      - self_mode: {'pre','post','both','none'}  (application timing)
          * 'pre'  : Apply one layer of Self-Attn for A/V before Cross-Attn
          * 'post' : Apply one layer of Self-Attn for A/V after Cross-Attn
          * 'both' : pre + post
          * 'none' : Do not use (same as use_self=False)
    """
    def __init__(
        self,
        d_model,
        nhead=8,
        dim_feedforward=None,
        dropout=0.1,
        arch: str = 'none'        # 'pre' | 'post' | 'both' | 'none'
    ):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.dropout = dropout
        self.dim_feedforward = dim_feedforward or 4 * d_model
        self.mode = arch

        # Cross-Attn (A<-V), (V<-A)
        if 'ca' in self.mode:
            self.a_from_v = CrossAttentionBlock(d_model, nhead, self.dim_feedforward, dropout)
            self.v_from_a = CrossAttentionBlock(d_model, nhead, self.dim_feedforward, dropout)

        if 'sa' in self.mode:
            self.self_attn_a = SelfAttentionBlock(d_model, nhead, self.dim_feedforward, dropout)
            self.self_attn_v = SelfAttentionBlock(d_model, nhead, self.dim_feedforward, dropout)

    def forward(self, a, v, a_mask=None, v_mask=None):
        # --- (Optional) Self-Attn before Cross ---
        if self.mode in ('sa', 'saca'):
            a = self.self_attn_a(a, a_mask)
            v = self.self_attn_v(v, v_mask)
        
        if self.mode in ('ca', 'saca', 'casa'):
            a = self.a_from_v(a, v, q_mask=a_mask, kv_mask=v_mask)  # A <- V
            v = self.v_from_a(v, a, q_mask=v_mask, kv_mask=a_mask)  # V <- A

        if self.mode == 'casa':
            a = self.self_attn_a(a, a_mask)
            v = self.self_attn_v(v, v_mask)

        return a, v

class BiDirectionalRoPECrossLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int = 8,
        dim_feedforward: Optional[int] = None,
        dropout: float = 0.1,
        rope_base: float = 10000.0,
        arch: str = 'none',  # 'pre' | 'post' | 'both' | 'none'
    ):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.dropout = dropout
        self.dim_feedforward = dim_feedforward or (4 * d_model)
        self.mode = arch
        # RoPE Cross-Attn blocks (Residual+FFN+Norm)
        if 'ca' in self.mode:
            self.a_from_v = RoPECrossAttention(d_model, nhead, dropout, rope_base, self.dim_feedforward)  # A <- V
            self.v_from_a = RoPECrossAttention(d_model, nhead, dropout, rope_base, self.dim_feedforward)  # V <- A

        # Self-Attn option (same flag as original)
        if 'sa' in self.mode:
            self.self_attn_a = RoPETransformerEncoderLayer(d_model, nhead, self.dim_feedforward, dropout)
            self.self_attn_v = RoPETransformerEncoderLayer(d_model, nhead, self.dim_feedforward, dropout)

    def forward(
        self,
        a: torch.Tensor, v: torch.Tensor,                    # (B,Ta,D), (B,Tv,D)
        tau_a: torch.Tensor, tau_v: torch.Tensor,            # (Ta,) / (B,Ta), (Tv,) / (B,Tv)
        a_mask: Optional[torch.Tensor] = None,
        v_mask: Optional[torch.Tensor] = None
    ):
        # (Optional) Self-Attn before Cross
        if self.mode in ('sa', 'saca'):
            a = self.self_attn_a(a, tau_a, ~a_mask)
            v = self.self_attn_v(v, tau_v, ~v_mask)

        # Bi-directional RoPE Cross-Attn (Residual+FFN+Norm handled inside each block)
        if self.mode in ('ca', 'saca', 'casa'):
            a = self.a_from_v(a, v, tau_q=tau_a, tau_k=tau_v, q_mask=a_mask, kv_mask=v_mask)  # A <- V
            v = self.v_from_a(v, a, tau_q=tau_v, tau_k=tau_a, q_mask=v_mask, kv_mask=a_mask)  # V <- A

        # (Optional) Self-Attn after Cross
        if self.mode == 'casa':
            a = self.self_attn_a(a, tau_a, ~a_mask)
            v = self.self_attn_v(v, tau_v, ~v_mask)

        return a, v

class EmoTransformerTwostream(nn.Module):
    def __init__(self, args, num_classes):
        super().__init__()
        self.use_audio = args.use_audio
        self.use_video = args.use_video
        self.num_classes = num_classes
        self.d_model = args.d_model
        self.pe_type = args.pe_type  # 'time_based' | 'learnable' | 'tarope' | 'sinusoidal'
        self.use_ctm = getattr(args, 'use_ctm', False) and self.use_audio and self.use_video
        self.eta_a = 50  # Audio frames per second (e.g., 50 Hz for Wav2Vec2)
        self.eta_v = 30  # Video frames per second (e.g., 30 fps for AU features)
        self.arch = args.arch  # 'msa' | 'sa' | 'ca' | 'casa' | 'saca'

        # sa, ca, casa, saca require both audio and video
        if self.arch in ['sa', 'ca', 'casa', 'saca'] and not (self.use_audio and self.use_video):
            raise ValueError(f"Architecture '{self.arch}' requires both audio and video inputs.")
        
        self.nhead = 8
        self.num_layers = args.num_layers
        self.dropout = 0.1
        
        if self.use_audio:
            if 'wav2vec2' in args.model_id:
                # Load a pretrained Wav2Vec2 model.
                # `args.model_id` should be a Hugging Face model ID (e.g., "facebook/wav2vec2-base-960h")
                # or a local path to a pretrained checkpoint directory.
                self.audio_encoder = Wav2Vec2Model.from_pretrained(args.model_id, cache_dir=args.cache_dir)
            else:  # TODO: add emotion2vec option
                raise ValueError("args.model_id must include a wav2vec2 identifier")
            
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
            self.layers = nn.ModuleList([
                BiDirectionalRoPECrossLayer(
                    d_model=self.d_model,
                    nhead=self.nhead,
                    dim_feedforward=self.d_model * 4,         # Can be adjusted via args if needed
                    dropout=self.dropout,
                    arch=self.arch
                )
                for _ in range(self.num_layers)
            ])
        else:            
            self.layers = nn.ModuleList([
                BiDirectionalCrossLayer(
                    d_model=self.d_model,
                    nhead=self.nhead,
                    dim_feedforward=self.d_model * 4,  
                    dropout=self.dropout,
                    arch=self.arch
                )
                for _ in range(self.num_layers)
            ])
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
        if self.use_audio:
            B = input_dict['waveform'].size(0)
            device = input_dict['waveform'].device
        elif self.use_video:
            B = input_dict['au'].size(0)
            device = input_dict['au'].device
        else:
            raise ValueError("At least one of 'use_audio' or 'use_video' must be True.")

        # -------- Audio --------
        if self.use_audio:
            attention_mask = input_dict.get('waveform_mask', None)
            
            # Step 1: Extract hidden states from the pretrained Wav2Vec2
            outputs = self.audio_encoder(
                input_dict['waveform'],
                attention_mask=attention_mask,
                return_dict=True
            )
            hidden_states = outputs.last_hidden_state  # (B, T, H)

            audio_features = self.audio_tokenizer(hidden_states)  # (B, T, d_model)
            if self.audio_pos_encoder is not None:  # If not using RoPE, add an additive PE
                audio_features = self.audio_pos_encoder(audio_features)

            if attention_mask is not None:
                audio_mask = downsample_attention_mask(attention_mask, hidden_states.size(1))  # True=valid

        else:
            audio_features = torch.empty((B, 0, self.d_model), device=device)  # (B, 0, d_model)
            audio_mask = torch.empty((B, 0), dtype=torch.bool, device=device)  # (B, 0)

        # -------- Video --------
        if self.use_video:
            video_features = input_dict['au']                       # (B, Tv, 35)
            video_features = self.video_tokenizer(video_features)   # (B, Tv, d_model)
            if self.video_pos_encoder is not None:
                video_features = self.video_pos_encoder(video_features)

            video_mask = input_dict.get('au_mask', None)  # (B, Tv), True=valid expected
        else:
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
            if debug:
                return proj_a, proj_v

        transformer_mask = torch.cat([audio_mask, video_mask], dim=1)
    
        if self.pe_type == 'tarope':
            tau_a, tau_v = build_temporal_positions(
                audio_len=audio_features.size(1) if self.use_audio else 0,
                video_len=video_features.size(1) if self.use_video else 0,
                eta_a=self.eta_a, eta_v=self.eta_v,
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
