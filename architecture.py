import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

def multihead_attention_batched(x, mask, P_q, P_k, P_v, P_o):
    heads, dim, dim_head = P_q.shape
    q = torch.einsum('bsd,hde->bhse', x, P_q)
    k = torch.einsum('bsd,hde->bhse', x, P_k)
    v = torch.einsum('bsd,hde->bhse', x, P_v)
    scores = torch.matmul(q, k.transpose(-2, -1)) / np.sqrt(dim_head)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))
    attn_weights = F.softmax(scores, dim=-1)
    context = torch.matmul(attn_weights, v) 
    output = torch.einsum('bhse,hed->bsd', context, P_o)
    return output, attn_weights

class TransformerBlock(nn.Module):
    def __init__(self, dim, heads, dropout=0.1):
        super().__init__()
        dim_head = dim // heads
        self.P_q = nn.Parameter(torch.randn(heads, dim, dim_head))
        self.P_k = nn.Parameter(torch.randn(heads, dim, dim_head))
        self.P_v = nn.Parameter(torch.randn(heads, dim, dim_head))
        self.P_o = nn.Parameter(torch.randn(heads, dim_head, dim))
        for p in [self.P_q, self.P_k, self.P_v, self.P_o]:
            nn.init.xavier_uniform_(p)
        self.feed_forward = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim), nn.Dropout(dropout)
        )
        self.layer_norm1, self.layer_norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        attn_out, weights = multihead_attention_batched(x, mask, self.P_q, self.P_k, self.P_v, self.P_o)
        x = self.layer_norm1(x + self.dropout(attn_out))
        x = self.layer_norm2(x + self.dropout(self.feed_forward(x)))
        return x, weights

class NanoTransformer(nn.Module):
    def __init__(self, num_layers, model_dim, heads):
        super().__init__()
        self.blocks = nn.ModuleList([TransformerBlock(model_dim, heads) for _ in range(num_layers)])

    def forward(self, x, mask=None):
        all_weights = []
        for block in self.blocks:
            x, weights = block(x, mask)
            all_weights.append(weights)
        return x, all_weights