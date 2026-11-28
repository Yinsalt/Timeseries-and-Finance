import torch
import torch.nn as nn


seq_len = 336
patch_len = 16
stride = 8
pred_len = 96
emb_size = 512
pos_enc_size = 128
model_size = emb_size + pos_enc_size
attn_heads = 16
enc_blocks = 3
ff_size = 2 * model_size
dropout = 0.2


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


class Projection(nn.Module):
    def __init__(self, seq_len, patch_len, stride, emb_size):
        super().__init__()
        self.seq_len = seq_len
        self.patch_len = patch_len
        self.stride = stride
        self.pad = nn.ReplicationPad1d((0, stride))
        self.n_tokens = (seq_len - patch_len) // stride + 2
        self.net = initialize_layer(nn.Linear(patch_len, emb_size))

    def forward(self, x):
        assert x.shape[-1] == self.seq_len
        x = self.pad(x)
        x = x.unfold(-1, self.patch_len, self.stride)
        return self.net(x)


class PositionalEncoding(nn.Module):
    def __init__(self, max_seq_len, pos_enc_size, dropout=0.0,gain=1.0):
        super().__init__()
        self.pos_embedding = nn.Embedding(max_seq_len, pos_enc_size)
        nn.init.orthogonal_(self.pos_embedding.weight, gain=gain)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        n = x.size(-2)
        assert n <= self.pos_embedding.num_embeddings
        pos = self.pos_embedding(torch.arange(n, device=x.device))
        pos = pos.expand(*x.shape[:-1], -1)
        return self.dropout(torch.cat([x, pos], dim=-1))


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
    def __init__(self, emb_size,n_heads,gain=1.0):
        super().__init__()
        assert emb_size%n_heads==0
        self.d_head = emb_size//n_heads
        self.emb_size = emb_size
        self.n_heads = n_heads
        
        self.q_proj = initialize_layer(nn.Linear(emb_size,emb_size,bias=False),gain=gain)
        self.k_proj = initialize_layer(nn.Linear(emb_size,emb_size,bias=False),gain=gain)
        self.v_proj = initialize_layer(nn.Linear(emb_size,emb_size,bias=False),gain=gain)
        self.o_proj = initialize_layer(nn.Linear(emb_size,emb_size,bias=False),gain=gain)
        
        self.head = AttentionHead()
        
        
        
    def forward(self,x):
        B,N,D = x.shape
        Q = self.q_proj(x).view(B,N,self.n_heads,self.d_head).transpose(1,2)
        K = self.k_proj(x).view(B,N,self.n_heads,self.d_head).transpose(1,2)
        V = self.v_proj(x).view(B,N,self.n_heads,self.d_head).transpose(1,2)
        out = self.head(Q,K,V)
        out = out.transpose(2,1).reshape(B,N,D)
        out = self.o_proj(out)
        return out


class EncoderBlock(nn.Module):
    def __init__(self, emb_size, n_heads, hidden_size,dropout):
        super().__init__()
        self.mlp = FeedForward(emb_size, hidden_size, dropout=dropout)
        self.mha = MultiHeadAttention(emb_size,n_heads)
        self.norm1 = TransposedBatchNorm(emb_size)
        self.norm2 = TransposedBatchNorm(emb_size)
    
    def forward(self,x):
        res1 = x
        x = self.mha(x) + res1
        x = self.norm1(x)
        res2 = x
        x = self.mlp(x) + res2
        x = self.norm2(x)
        return x
        

class TST(nn.Module):
    def __init__(self, seq_len, patch_len, stride, pred_len,
                 emb_size, pos_enc_size, n_heads, encoder_depth, hidden_size, gain, dropout, eps=1e-5):
        super().__init__()
        model_size = emb_size + pos_enc_size
        self.eps = eps
        self.proj = Projection(seq_len, patch_len, stride, emb_size)
        self.n_tokens = self.proj.n_tokens
        self.pos_enc = PositionalEncoding(self.n_tokens, pos_enc_size, dropout=dropout, gain=gain)
        self.encoders = nn.ModuleList([
            EncoderBlock(model_size, n_heads, hidden_size, dropout) for _ in range(encoder_depth)
        ])
        self.linear = nn.Linear(self.n_tokens * model_size, pred_len)

    def forward(self, x):
        B, M, _ = x.shape
        mean = x.mean(dim=-1, keepdim=True)
        std = torch.sqrt(x.var(dim=-1, keepdim=True, unbiased=False) + self.eps)
        x = (x - mean) / std

        x = self.proj(x)
        x = self.pos_enc(x)
        x = x.reshape(B * M, self.n_tokens, -1)
        for encoder in self.encoders:
            x = encoder(x)
        x = x.reshape(B, M, -1)
        x = self.linear(x)
        x = x * std + mean
        return x

