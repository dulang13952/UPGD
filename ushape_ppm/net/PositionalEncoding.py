import torch
import torch.nn as nn
import math
import torch.nn.functional as F


#实现了位置编码
class FixedPositionalEncoding(nn.Module):
    def __init__(self, embedding_dim, max_length=512):
        super(FixedPositionalEncoding, self).__init__()

        pe = torch.zeros(max_length, embedding_dim)
        position = torch.arange(0, max_length, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, embedding_dim, 2).float()
            * (-torch.log(torch.tensor(10000.0)) / embedding_dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[: x.size(0), :]
        return x


class LearnedPositionalEncoding(nn.Module):
    def __init__(self, max_position_embeddings, embedding_dim, seq_length):
        super(LearnedPositionalEncoding, self).__init__()

        self.position_embeddings = nn.Parameter(torch.zeros(1, 256, 512)) #8x

    def forward(self, x, position_ids=None):

        position_embeddings = self.position_embeddings
        # ======= 瓶颈层动态位置编码插值 =======
        B, N, C = x.shape
        # 获取原始的位置编码张量 (可能是 local 变量 position_embeddings 或 self.position_embeddings)
        pos_emb = self.position_embeddings if hasattr(self, 'position_embeddings') else position_embeddings
        
        if pos_emb.shape[1] != N:
            orig_seq_len = pos_emb.shape[1]
            orig_dim = int(math.sqrt(orig_seq_len))
            new_dim = int(math.sqrt(N))
            
            # 变形 -> 插值放大 -> 展平
            pos_emb_2d = pos_emb.permute(0, 2, 1).view(1, C, orig_dim, orig_dim)
            pos_emb_new = F.interpolate(pos_emb_2d, size=(new_dim, new_dim), mode='bicubic', align_corners=False)
            pos_emb_new = pos_emb_new.view(1, C, -1).permute(0, 2, 1)
            
            return x + pos_emb_new
        else:
            return x + pos_emb
        # ==================================
