import numpy as np
import pandas as pd
import torch.nn as nn
import torch.nn.functional as F
import torch
import math
import pandas as pd
from torch.utils.data import Dataset, DataLoader


def vectorize_time_to_circle(df, col_name, features):

    target_col = col_name if col_name is not None else df.columns[0]
    dt = pd.to_datetime(df[target_col]).dt

    angles = {
        'month':   (dt.month - 1) / 12,
        'day':     (dt.day - 1) / dt.days_in_month,
        'weekday': dt.dayofweek / 7,
        'hour':    dt.hour / 24,
        'minute':  (dt.minute // 15) / 4,
    }

    target = np.zeros((len(df), 2 * len(features)), dtype=np.float32)

    for i, name in enumerate(features):
        angle = angles[name].to_numpy() * 2 * np.pi
        target[:, 2 * i] = np.sin(angle)
        target[:, 2 * i + 1] = np.cos(angle)

    return target
    
def vanilla_pos_encoding(length, emb_size):
    assert emb_size % 2 == 0
    pe = np.zeros((length, emb_size), dtype=np.float32)
    pos = np.arange(length)[:, np.newaxis]

    for i in range(emb_size // 2):
        div_term = 10000 ** ((2 * i) / emb_size)
        angle = pos / div_term
        pe[:, 2 * i] = np.sin(angle[:, 0])
        pe[:, 2 * i + 1] = np.cos(angle[:, 0])

    return pe

def fit_scaler(df, cols):
    vals = df[cols].to_numpy(dtype=np.float32)
    mean = vals.mean(axis=0)
    std = vals.std(axis=0)
    std[std == 0] = 1.0
    return mean, std

def normalize(df, cols, mean, std):
    vals = df[cols].to_numpy(dtype=np.float32)
    return (vals - mean) / std

def denormalize(values, mean, std):
    return values * std + mean

def encode_data(df, cols, date_col, features, mean, std):
    values = normalize(df, cols, mean, std)
    marks = vectorize_time_to_circle(df, date_col, features)
    return values, marks
    
    

class InformerDataset(Dataset):
    def __init__(self, values, marks, seq_len, label_len, pred_len):
        assert len(values) == len(marks)
        assert label_len <= seq_len
        self.values = torch.from_numpy(values)
        self.marks = torch.from_numpy(marks)
        self.seq_len = seq_len
        self.label_len = label_len
        self.pred_len = pred_len

    def __len__(self):
        return len(self.values) - self.seq_len - self.pred_len + 1

    def __getitem__(self, i):
        enc_start = i
        enc_end = i + self.seq_len
        dec_start = enc_end - self.label_len
        dec_end = enc_end + self.pred_len

        x_enc = self.values[enc_start:enc_end]
        x_mark_enc = self.marks[enc_start:enc_end]

        y = self.values[enc_end:dec_end]

        x_dec = torch.cat([
            self.values[dec_start:enc_end],
            torch.zeros(self.pred_len, self.values.shape[1]),
        ])
        x_mark_dec = self.marks[dec_start:dec_end]

        return x_enc, x_mark_enc, x_dec, x_mark_dec, y


def make_datasets(values, marks, n_train, n_val, seq_len, label_len, pred_len):
    splits = {
        'train': (0, n_train),
        'val':   (n_train - seq_len, n_train + n_val),
        'test':  (n_train + n_val - seq_len, len(values)),
    }
    return {
        name: InformerDataset(values[a:b], marks[a:b], seq_len, label_len, pred_len)
        for name, (a, b) in splits.items()
    }


def initialize_layer(layer, gain=1.0, bias=0.0):
    nn.init.orthogonal_(layer.weight, gain=gain)
    if layer.bias is not None:
        nn.init.constant_(layer.bias, bias)
    return layer



class TransposedBatchNorm(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.bn = nn.BatchNorm1d(d_model)

    def forward(self, x):
        return self.bn(x.transpose(1, 2)).transpose(1, 2)
        

class FeedForward(nn.Module):
    def __init__(self, d_model, hidden_size, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, d_model),
        )

    def forward(self, x):
        return self.net(x)
        
class ProbAttentionHead(nn.Module):
    def __init__(self, factor=5, mask_flag=False):
        super().__init__()
        self.factor = factor
        self.mask_flag = mask_flag

    def forward(self, Q, K, V):
        B, H, L_Q, d_head = Q.shape
        _, _, L_K, _ = K.shape
        device = Q.device

        keys_sample_amount = min(self.factor * math.ceil(math.log(L_K)), L_K)
        queries_sample_amount = min(self.factor * math.ceil(math.log(L_Q)), L_Q)

        index_sample = torch.randint(0, L_K, (L_Q, keys_sample_amount), device=device)

        K_expand = K.unsqueeze(-3).expand(B, H, L_Q, L_K, d_head)
        K_sample = K_expand[:, :, torch.arange(L_Q, device=device).unsqueeze(1), index_sample, :]

        Q_K_sample = torch.matmul(Q.unsqueeze(-2), K_sample.transpose(-2, -1)).squeeze(-2)

        M = Q_K_sample.max(dim=-1)[0] - Q_K_sample.mean(dim=-1)

        _, top_indices = M.topk(queries_sample_amount, dim=-1, sorted=False)

        batch_idx = torch.arange(B, device=device)[:, None, None]
        head_idx = torch.arange(H, device=device)[None, :, None]

        Q_reduce = Q[batch_idx, head_idx, top_indices, :]

        scores_top = (Q_reduce @ K.transpose(-2, -1)) * (d_head ** -0.5)

        if self.mask_flag:
            key_pos = torch.arange(L_K, device=device)[None, None, None, :]
            query_pos = top_indices.unsqueeze(-1)
            causal_mask = key_pos > query_pos
            scores_top = scores_top.masked_fill(causal_mask, float('-inf'))

        attn_top = scores_top.softmax(dim=-1)
        out_top = attn_top @ V

        if self.mask_flag:
            V_sum = V.cumsum(dim=-2)
            div = torch.arange(1, L_Q + 1, device=device, dtype=V.dtype).view(1, 1, L_Q, 1)
            out = V_sum / div
        else:
            out = V.mean(dim=-2, keepdim=True).expand(B, H, L_Q, d_head).clone()

        out[batch_idx, head_idx, top_indices, :] = out_top

        return out

class AttentionHead(nn.Module):
    def __init__(self):
        super().__init__()
        
    def forward(self, Q, K, V):
        d_head = Q.size(-1)
        scores = (Q @ K.transpose(-2, -1)) * d_head ** -0.5
        attn = scores.softmax(dim=-1)
        out = attn @ V
        return out

class MultiHeadAttention(nn.Module):
    def __init__(self, emb_size, n_heads, prob_sparse=True, factor=5, mask_flag=False, gain=1.0):
        super().__init__()
        assert emb_size % n_heads == 0
        self.d_head = emb_size // n_heads
        self.emb_size = emb_size
        self.n_heads = n_heads

        self.q_proj = initialize_layer(nn.Linear(emb_size, emb_size, bias=False), gain=gain)
        self.k_proj = initialize_layer(nn.Linear(emb_size, emb_size, bias=False), gain=gain)
        self.v_proj = initialize_layer(nn.Linear(emb_size, emb_size, bias=False), gain=gain)
        self.o_proj = initialize_layer(nn.Linear(emb_size, emb_size, bias=False), gain=gain)

        if prob_sparse:
            self.head = ProbAttentionHead(factor=factor, mask_flag=mask_flag)
        else:
            assert not mask_flag
            self.head = AttentionHead()

    def forward(self, query, key, value):
        B, N_q, D = query.shape
        _, N_kv, _ = key.shape
        assert key.shape == value.shape
        assert key.shape[0] == B and key.shape[2] == D == self.emb_size

        Q = self.q_proj(query).view(B, N_q, self.n_heads, self.d_head).transpose(1, 2)
        K = self.k_proj(key).view(B, N_kv, self.n_heads, self.d_head).transpose(1, 2)
        V = self.v_proj(value).view(B, N_kv, self.n_heads, self.d_head).transpose(1, 2)

        out = self.head(Q, K, V)

        out = out.transpose(2, 1).reshape(B, N_q, D)
        out = self.o_proj(out)
        return out


class DistillingBlock(nn.Module):
    def __init__(self, emb_size, kernel_size=3, gain=1.0, bias=0.0):
        super().__init__()
        self.conv = initialize_layer(
            nn.Conv1d(
                in_channels=emb_size,
                out_channels=emb_size,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
                padding_mode="circular",
            ),
            gain=gain,
            bias=bias,
        )
        self.norm = TransposedBatchNorm(emb_size)
        self.activation = nn.ELU()
        self.pool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        # x: (B, L, D)
        x = self.conv(x.transpose(1, 2)).transpose(1, 2)
        x = self.activation(self.norm(x))
        x = self.pool(x.transpose(1, 2)).transpose(1, 2)
        return x


class EncoderBlock(nn.Module):
    def __init__(self, emb_size, n_heads, hidden_size, factor=5, gain=1.0, dropout=0.1):
        super().__init__()
        self.attn = MultiHeadAttention(
            emb_size=emb_size,
            n_heads=n_heads,
            prob_sparse=True,
            factor=factor,
            mask_flag=False,
            gain=gain,
        )
        self.ffn = FeedForward(d_model=emb_size, hidden_size=hidden_size, dropout=dropout)
        self.norm1 = nn.LayerNorm(emb_size)
        self.norm2 = nn.LayerNorm(emb_size)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = self.norm1(x + self.drop(self.attn(x, x, x)))
        x = self.norm2(x + self.drop(self.ffn(x)))
        return x


class Encoder(nn.Module):
    def __init__(self, n_layers, emb_size, n_heads, hidden_size, factor=5, kernel_size=3, gain=1.0, bias=0.0, dropout=0.1):
        super().__init__()
        self.blocks = nn.ModuleList([
            EncoderBlock(emb_size, n_heads, hidden_size, factor=factor, gain=gain, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.distill_layers = nn.ModuleList([
            DistillingBlock(emb_size, kernel_size=kernel_size, gain=gain, bias=bias)
            for _ in range(n_layers - 1)
        ])
        self.final_norm = nn.LayerNorm(emb_size)

    def forward(self, x):
        for block, distill in zip(self.blocks[:-1], self.distill_layers):
            x = block(x)
            x = distill(x)
        x = self.blocks[-1](x)
        return self.final_norm(x)
        
        
class DecoderBlock(nn.Module):
    def __init__(self, emb_size, n_heads, hidden_size, factor=5, gain=1.0, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(
            emb_size=emb_size,
            n_heads=n_heads,
            prob_sparse=True,
            factor=factor,
            mask_flag=True,
            gain=gain,
        )
        self.cross_attn = MultiHeadAttention(
            emb_size=emb_size,
            n_heads=n_heads,
            prob_sparse=False,
            mask_flag=False,
            gain=gain,
        )
        self.ffn = FeedForward(d_model=emb_size, hidden_size=hidden_size, dropout=dropout)

        self.norm1 = nn.LayerNorm(emb_size)
        self.norm2 = nn.LayerNorm(emb_size)
        self.norm3 = nn.LayerNorm(emb_size)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, enc_out):
        x = self.norm1(x + self.drop(self.self_attn(x, x, x)))
        x = self.norm2(x + self.drop(self.cross_attn(x, enc_out, enc_out)))
        x = self.norm3(x + self.drop(self.ffn(x)))
        return x


class Decoder(nn.Module):
    def __init__(self, n_layers, emb_size, n_heads, hidden_size, output_size, factor=5, gain=1.0, bias=0.0, dropout=0.1):
        super().__init__()
        self.blocks = nn.ModuleList([
            DecoderBlock(emb_size, n_heads, hidden_size, factor=factor, gain=gain, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(emb_size)
        self.projection = initialize_layer(nn.Linear(emb_size, output_size), gain=gain, bias=bias)

    def forward(self, x, enc_out):
        for block in self.blocks:
            x = block(x, enc_out)
        x = self.final_norm(x)
        return self.projection(x)
        
        

class DataEmbedding(nn.Module):
    def __init__(self, n_channels, n_time_feats, emb_size, max_len=5000, kernel_size=3, gain=1.0, dropout=0.1):
        super().__init__()
        self.value_conv = initialize_layer(
            nn.Conv1d(
                in_channels=n_channels,
                out_channels=emb_size,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
                padding_mode="circular",
            ),
            gain=gain,
        )
        self.time_linear = initialize_layer(nn.Linear(n_time_feats, emb_size, bias=False), gain=gain)
        self.register_buffer("pe", torch.from_numpy(vanilla_pos_encoding(max_len, emb_size)))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, x_mark):
        L = x.size(1)
        values = self.value_conv(x.transpose(1, 2)).transpose(1, 2)
        time = self.time_linear(x_mark)
        pos = self.pe[:L]
        return self.drop(values + time + pos)


class Informer(nn.Module):
    def __init__(self, n_channels, n_time_feats, output_size, pred_len,
                 emb_size=512, n_heads=8, hidden_size=2048,
                 enc_layers=2, dec_layers=1, factor=5, kernel_size=3,
                 gain=1.0, dropout=0.1):
        super().__init__()
        self.pred_len = pred_len

        self.enc_embedding = DataEmbedding(n_channels, n_time_feats, emb_size,
                                           kernel_size=kernel_size, gain=gain, dropout=dropout)
        self.dec_embedding = DataEmbedding(n_channels, n_time_feats, emb_size,
                                           kernel_size=kernel_size, gain=gain, dropout=dropout)

        self.encoder = Encoder(enc_layers, emb_size, n_heads, hidden_size,
                               factor=factor, kernel_size=kernel_size, gain=gain, dropout=dropout)
        self.decoder = Decoder(dec_layers, emb_size, n_heads, hidden_size, output_size,
                               factor=factor, gain=gain, dropout=dropout)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        enc_out = self.encoder(self.enc_embedding(x_enc, x_mark_enc))
        dec_out = self.decoder(self.dec_embedding(x_dec, x_mark_dec), enc_out)
        return dec_out[:, -self.pred_len:, :]
        




#model = Informer(n_channels=7, n_time_feats=8, output_size=7, pred_len=24)

