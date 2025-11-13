# Codebase: https://github.com/codertimo/BERT-pytorch

import math
import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

# Token Embeddings & Visit/Rotary Encoding


class VisitEmbedding(nn.Module):
    def __init__(self, d_model, max_len):
        super().__init__()
        self.d_model=d_model
        self.max_len = max_len
        
    def _build_cache(self,visit_ids):
        if hasattr(self, "pos_emb"):
            return
            
        # Compute the positional encodings once in log space.
        pos_emb = torch.zeros(self.max_len, self.d_model, device=visit_ids.device).float()
        pos_emb.require_grad = False

        position = torch.arange(0, self.max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, self.d_model, 2).float() * -(math.log(10000.0) / self.d_model)).exp() 

        pos_emb[:, 0::2] = torch.sin(position * div_term)
        pos_emb[:, 1::2] = torch.cos(position * div_term)

        self.pos_emb = pos_emb

    def forward(self, visit_ids):
        self._build_cache(visit_ids)
        # visit_ids = (B,S)
        unique_ids, inverse = torch.unique(visit_ids, return_inverse=True)
        pos_emb_unique = self.pos_emb[unique_ids]
        visit_emb = pos_emb_unique[inverse] # (B,S,D_model)
        return visit_emb


class RotaryPositionalEncoding(nn.Module):
    def __init__(self, d_qkv: int, base: int = 10_000):
        super().__init__()
        self.base = base
        self.d_qkv = d_qkv

    def _build_cache(self, n_days_from_last_ids, max_seq_idx):
        if hasattr(self, "cos_cached"):
            return
        
        theta = 1. / (self.base**(torch.arange(0, self.d_qkv, 2).float() / self.d_qkv)).to(n_days_from_last_ids.device)
        seq_idx = torch.arange(max_seq_idx+2).float().to(n_days_from_last_ids.device)
        
        idx_theta = torch.einsum('n,d->nd', seq_idx, theta) # Creating m*theta for each dim idx
        # outerproduct of seq_idx & theta vectors; out shape: (n,d)
        
        idx_theta2 = torch.cat([idx_theta, idx_theta], dim=1)
        # shape: (n, 2d) == [S, D]
        
        cos_cached = idx_theta2.cos() # .cos() => apply element-wise cosine
        sin_cached = idx_theta2.sin() # None => inserts a new axis of size 1
        
        self.cos_cached = cos_cached
        self.sin_cached = sin_cached
        
    def _neg_half(self, x):
        d_2 = self.d_qkv // 2
        return torch.cat([-x[..., d_2:], x[..., :d_2]], dim=-1)
    
    def forward(self, x, n_days_from_last_ids, max_seq_idx):
        # x => (B, S, N_heads, D_qkv)
        self._build_cache(n_days_from_last_ids, max_seq_idx)

        unique_ids, inverse = torch.unique(n_days_from_last_ids, return_inverse=True)
        cos_unique = self.cos_cached[unique_ids]
        sin_unique = self.sin_cached[unique_ids]

        # Map back to original shape
        cos_cached = cos_unique[inverse].unsqueeze(-2) # set N_head dim == 1 for broadcasting
        sin_cached = sin_unique[inverse].unsqueeze(-2)

        x_rope = x[..., :self.d_qkv] # [B, S, N_Heads, D_qkv]
        neg_half_x = self._neg_half(x_rope)

        x_rope = (x_rope * cos_cached) + (neg_half_x * sin_cached)
        return x_rope.transpose(1,2)


class BiPETEEmbedding(nn.Module):
    """
    BiPETE Embedding which is consisted with under features
        1. token_emb : normal embedding matrix
        2. visit_emb : adding positional information per visit using sin, cos
        3. n_days_emb : adding sentence segment info, (sent_A:1, sent_B:2)

        sum of all these features are output of BiPETEEmbedding
    """
    def __init__(self, vocab_size, embed_size, dropout, max_visit_num):
        """
        :param vocab_size: total vocab size
        :param embed_size: embedding size of token embedding
        :param dropout: dropout rate
        """
        super().__init__()
        self.embed_size = embed_size
        self.token_emb = nn.Embedding(vocab_size, embed_size, padding_idx = 0)
        self.visit_emb = VisitEmbedding(d_model=embed_size, max_len=max_visit_num+1)
        self.dropout = nn.Dropout(p=dropout)
    
    # Add embeddings together
    def forward(self, input_seq, segment_ids):
        # check whether input is input_ids or token_embeddings
        if input_seq.shape[-1] == self.embed_size:
            x = input_seq + self.visit_emb(segment_ids)
        else:
            x = self.token_emb(input_seq) + self.visit_emb(segment_ids)
            
        return self.dropout(x)


#  Attention Mechanism


class PositionwiseFeedForward(nn.Module):
    "Implements FFN equation."
    def __init__(self, d_model, d_ff, dropout=0.1):
        super(PositionwiseFeedForward, self).__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        return self.dropout(self.w_2(self.activation(self.w_1(x))))

    
class SublayerConnection(nn.Module):
    """
    A residual connection followed by a layer norm.
    Note for code simplicity the **norm is first** as opposed to last.
    """
    def __init__(self, size, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer: nn.Module, *args, **kwargs):
        "Apply residual connection to any sublayer with the same size."

        if isinstance(sublayer, MultiHeadedAttention) and sublayer.output_attentions==True:
            x_attn, attn = sublayer(self.norm(x), *args, **kwargs)
            x = x + self.dropout(x_attn)
            return x, attn
        else:
            # sublayer is feedforward OR MultiHeadedAttention w/o ouputting attn mtx
            return x + self.dropout(sublayer(self.norm(x), *args, **kwargs))
    
    
class Attention(nn.Module):
    """
    Compute 'Scaled Dot Product Attention
    """
    def forward(self, query, key, value, mask=None, dropout=None):
        
        scores = torch.matmul(query, key.transpose(-2, -1)) \
                 / math.sqrt(query.size(-1))
        
        if mask is not None:
            # apply attention mask (sizes of scores & mask need to match)
            scores = scores.masked_fill(mask == 0, -1e9 if scores.dtype == torch.float32 else -1e4) 
        # scores shape: [B, n_head, seq_len, seq_len] 
        
        p_attn = F.softmax(scores, dim=-1)

        if dropout is not None:
            p_attn = dropout(p_attn)

        return torch.matmul(p_attn, value), p_attn


class MultiHeadedAttention(nn.Module):
    """
    Take in model size and number of heads.
    """
    def __init__(self, n_heads, d_model, dropout, output_attentions=False):
        super().__init__()
        assert d_model % n_heads == 0
        
        # We assume d_v always equals d_k
        self.d_qkv = d_model // n_heads
        self.n_heads = n_heads
        self.rotary_pos_emb = RotaryPositionalEncoding(d_qkv=self.d_qkv)
        self.linear_layers = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(3)])
        self.output_linear = nn.Linear(d_model, d_model)
        self.attention = Attention()
        self.dropout = nn.Dropout(p=dropout)
        
        # For storing attention of layers in BiPETE instance
        self.output_attentions = output_attentions

        
    def forward(self, x, attention_mask, n_days_from_last_ids, max_n_days):
        # x input dim => [batch, n_seq_len, model_hidden_dim]
        batch_size = x.size(0)
        
        # 1) Linear projections in batch from (d_model => n_head x d_k)
        query, key, value = [l(x).view(batch_size, -1, self.n_heads, self.d_qkv).transpose(1, 2)
                             for l, x in zip(self.linear_layers, (x, x, x))]

        # q,k,v each dim => (batch, n_attn_heads, n_seq_len, qkv_dim) 
        # [B, N_heads, S, qkv_D]
        
        # 1.5) Apply rotary positional encoding (permute dims so that o sequence drot pos enc applied tim)
        query = self.rotary_pos_emb(query.transpose(1, 2), n_days_from_last_ids, max_seq_idx=max_n_days)
        key = self.rotary_pos_emb(key.transpose(1, 2), n_days_from_last_ids, max_seq_idx=max_n_days)
        
        # 2) Apply attention on all the projected vectors in batch.
        x, attn = self.attention(query, key, value, mask=attention_mask, dropout=self.dropout)
        # x = (B, n_head, seq_len, emb_dim)
        # attn = (B, n_head, input_seq_len, input_seq_len)

        # 3) "Concat" using a view and apply a final linear.
        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.n_heads* self.d_qkv)

        if self.output_attentions:
            return self.output_linear(x), attn
        else:
            return self.output_linear(x)


class TransformerBlock(nn.Module):
    """
    Bidirectional Encoder = Transformer (self-attention)
    Transformer = MultiHead_Attention + Feed_Forward with sublayer connection
    """
    def __init__(self, hidden, n_attention_heads, feed_forward_hidden, dropout, max_n_days, output_attentions=False):
        """
        :param hidden: hidden size of transformer
        :param n_attn_heads: head sizes of multi-head attention
        :param feed_forward_hidden: feed_forward_hidden, usually 4*hidden_size
        :param dropout: dropout rate
        """
        super().__init__()
        self.max_n_days = max_n_days
        self.output_attentions = output_attentions
        
        self.attention = MultiHeadedAttention(n_heads=n_attention_heads, d_model=hidden, dropout=dropout, 
                                              output_attentions=output_attentions)

        self.feed_forward = PositionwiseFeedForward(d_model=hidden, d_ff=feed_forward_hidden, dropout=dropout)
        self.input_sublayer = SublayerConnection(size=hidden, dropout=dropout)
        self.output_sublayer = SublayerConnection(size=hidden, dropout=dropout)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, attention_mask, n_days_from_last_ids):
        if self.output_attentions:
            x, attn = self.input_sublayer(x, self.attention,
                                attention_mask=attention_mask,
                                n_days_from_last_ids=n_days_from_last_ids,
                                max_n_days = self.max_n_days)
            
            x = self.output_sublayer(x, self.feed_forward)
            
            return self.dropout(x), attn
        else:
            x = self.input_sublayer(x, self.attention,
                                attention_mask=attention_mask,
                                n_days_from_last_ids=n_days_from_last_ids,
                                max_n_days = self.max_n_days)

            x = self.output_sublayer(x, self.feed_forward)
        
            return self.dropout(x)


# BiPETE Model


class BiPETE(nn.Module):
    """
    BiPETE model : Bidirectional Encoder Representations from Transformers.
    """
    def __init__(self, **config):
        super().__init__()
        self.vocab_size = config['vocab_size']
        self.hidden = config['hidden_dim']
        self.n_layers = config['layers']
        self.n_attn_heads = config['n_attn_heads']
        self.dropout = config['dropout']
        self.max_num_visit = config['max_visit_num']
        self.max_n_days = config['max_n_days']
        
        if 'output_attentions' in config and config['output_attentions']:
            self.output_attentions = config['output_attentions']
            self.collected_attentions = []
        else:
            self.output_attentions = False
        
        # paper noted they used 4*hidden_size for ff_network_hidden_size
        self.feed_forward_hidden = self.hidden * 4

        # embedding for BiPETE, sum of positional, segment, token embeddings
        self.embedding = BiPETEEmbedding(self.vocab_size, self.hidden, self.dropout, self.max_num_visit)

        # multi-layers transformer blocks, deep network
        if self.output_attentions:
            self.transformer_blocks = nn.ModuleList(
                [TransformerBlock(self.hidden, self.n_attn_heads, self.hidden * 4, 
                                  self.dropout, self.max_n_days, self.output_attentions) for _ in range(self.n_layers)])
        else:
            self.transformer_blocks = nn.ModuleList(
                [TransformerBlock(self.hidden, self.n_attn_heads, self.hidden * 4, 
                                self.dropout, self.max_n_days) for _ in range(self.n_layers)])

    def forward(self, input_seq, segment_ids, n_days_from_last_visit):
        # create attention mask using padded input (pad token in 'input_ids' is 0)
        attention_mask = (segment_ids > 0).unsqueeze(1).repeat(1, segment_ids.size(1), 1).unsqueeze(1)
        # => [batch_size, 1, seq_len, seq_len]
        
        x = self.embedding(input_seq, segment_ids)

        # running over multiple transformer blocks
        for transformer_block in self.transformer_blocks:
            if self.output_attentions:
                x, attn = transformer_block(x, attention_mask, n_days_from_last_visit)
                self.collected_attentions.append(attn)
            else:
                x = transformer_block(x, attention_mask, n_days_from_last_visit)
        return x


class RNNSequenceClassification(nn.Module):
    def __init__(self, **config):
        super().__init__()
        self.is_bidirectional = config['is_bidirectional']
        self.n_direction = 2 if config['is_bidirectional'] else 1
        self.model_type = config['model_type']
        self.n_layers = config['rnn_n_layers']
        
        self.RNN = nn.RNN(input_size = config['hidden_dim'],
                          hidden_size = config['rnn_hidden_dim'],
                          num_layers = config['rnn_n_layers'],
                          bidirectional = config['is_bidirectional'],
                          dropout = config['rnn_dropout'],
                          batch_first = config['batch_first'])
        
        self.LSTM = nn.LSTM(input_size = config['hidden_dim'],
                            hidden_size = config['rnn_hidden_dim'],
                            num_layers = config['rnn_n_layers'],
                            bidirectional = config['is_bidirectional'],
                            dropout = config['rnn_dropout'],
                            batch_first = config['batch_first'])
        
        self.GRU = nn.GRU(input_size = config['hidden_dim'],
                          hidden_size = config['rnn_hidden_dim'],
                          num_layers = config['rnn_n_layers'],
                          bidirectional = config['is_bidirectional'],
                          dropout = config['rnn_dropout'],
                          batch_first = config['batch_first'])
        
        self.linear = nn.Linear(config['rnn_hidden_dim']*self.n_direction, 1)
        
    def forward(self, x, lengths):
        # x.shape: (B, max_seq_length, emb dim(bipete hidden) )
        
        # lengths: (batch_size,) = lengths of each sequence in the batch
        lengths = lengths.reshape(-1)
        lengths, perm_idx = lengths.sort(0, descending=True)
        x = x[perm_idx]

        # pack the padded sequence
        packed_x = pack_padded_sequence(x, lengths.cpu(), batch_first=True)
        
        if self.model_type =='RNN':
            _, hidden = self.RNN(packed_x)
        elif self.model_type =='LSTM':
            _, (hidden, _) = self.LSTM(packed_x)
        elif self.model_type =='GRU':
            _, hidden = self.GRU(packed_x)
        else:
            raise NameError('select model_type in [RNN,LSTM,GRU]')
        
        # output: (B, max_seq_length, hidden_dim * n_direction)
        # hidden: (n_direction, B, hidden_dim) if bidirectional else (B, hidden_dim)
        
        _, unperm_idx = perm_idx.sort(0)
        
        if self.is_bidirectional:
            hidden = hidden[:, unperm_idx, :]
            last_hidden = torch.cat((hidden[0], hidden[1]), dim=1)
        else:
            hidden = hidden[unperm_idx, :]
            last_hidden = hidden[-1]

        return self.linear(last_hidden)


class BiPETESequenceClassifier(nn.Module):
    """
    Combines BiPETE and RNN Classifier head
    """
    def __init__(self, bipete, **config):
        """
        :param bipete: BiPETE model which should be trained
        """
        super().__init__()
        self.bipete = bipete
        self.sequence_classification = RNNSequenceClassification(**config)
    
                          
    def forward(self, input_seq, segment_ids, n_days, lengths): 
        x = self.bipete(input_seq, segment_ids, n_days)

        x = self.sequence_classification(x, lengths)
        return x