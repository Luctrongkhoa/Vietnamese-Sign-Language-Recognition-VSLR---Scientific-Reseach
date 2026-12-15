
import copy
import torch

import torch.nn as nn
from typing import Optional


def _get_clones(mod, n):
    return nn.ModuleList([copy.deepcopy(mod) for _ in range(n)])


class SPOTERTransformerDecoderLayer(nn.TransformerDecoderLayer):
    """
    Edited TransformerDecoderLayer implementation omitting the redundant self-attention operation as opposed to the
    standard implementation.
    """

    def __init__(self, d_model, nhead, dim_feedforward, dropout, activation):
        # Ensure batch_first=True to match the parent Transformer (which is created with batch_first=True)
        super(SPOTERTransformerDecoderLayer, self).__init__(
            d_model,
            nhead,
            dim_feedforward,
            dropout,
            activation,
            batch_first=True
        )
        # Keep the original self_attn attribute so the layer remains compatible with
        # PyTorch's Transformer decoder internals (they access self_attn.batch_first).
        # We intentionally do not call self.self_attn in forward to avoid redundant
        # self-attention while preserving API compatibility.

    def forward(self, *args, **kwargs) -> torch.Tensor:
        # Support all PyTorch versions by accepting any signature and extracting needed tensors.
        # Expected positional order: (tgt, memory, tgt_mask, memory_mask, tgt_key_padding_mask, memory_key_padding_mask, ...)
        tgt: torch.Tensor = args[0] if len(args) > 0 else kwargs["tgt"]
        memory: torch.Tensor = args[1] if len(args) > 1 else kwargs["memory"]

        # We ignore self-attention entirely as intended by this custom layer.
        # Only use masks relevant to cross-attention and FFN
        if len(args) > 3:
            memory_mask = args[3]
        else:
            memory_mask = kwargs.get("memory_mask", None)

        if len(args) > 5:
            memory_key_padding_mask = args[5]
        else:
            memory_key_padding_mask = kwargs.get("memory_key_padding_mask", None)

        tgt = tgt + self.dropout1(tgt)
        tgt = self.norm1(tgt)
        tgt2 = self.multihead_attn(tgt, memory, memory, attn_mask=memory_mask,
                                   key_padding_mask=memory_key_padding_mask)[0]
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)

        return tgt


class SPOTER(nn.Module):
    """
    Implementation of the SPOTER (Sign POse-based TransformER) architecture for sign language recognition from sequence
    of skeletal data.
    """

    def __init__(self, num_classes, hidden_dim=55):
        super().__init__()

        # transformer hidden dimension
        self.d_model = hidden_dim

        # positional encodings: (1, max_seq_len, d_model)
        max_seq_len = 100
        self.pos = nn.Parameter(torch.rand(1, max_seq_len, self.d_model))

        # learnable class query (1, d_model)
        self.class_query = nn.Parameter(torch.rand(1, self.d_model))

        # Use batch_first=True so inputs are (batch, seq, embed)
        self.transformer = nn.Transformer(d_model=self.d_model, nhead=6, num_encoder_layers=3, num_decoder_layers=3, batch_first=True)
        self.linear_class = nn.Linear(self.d_model, num_classes)

        # input projection will be created lazily on first forward pass (registered there)
        self.input_proj = None

        # Deactivate the initial attention decoder mechanism
        custom_decoder_layer = SPOTERTransformerDecoderLayer(self.transformer.d_model, self.transformer.nhead, 2048,
                                                             0.1, "relu")
        self.transformer.decoder.layers = _get_clones(custom_decoder_layer, self.transformer.decoder.num_layers)

    def forward(self, inputs):
        # Accept inputs either with shape (seq, landmarks, 2) or (batch, seq, landmarks, 2)
        x = inputs

        # If input has no batch dimension, add one
        if x.dim() == 3:
            # (seq, landmarks, 2) -> (1, seq, landmarks, 2)
            x = x.unsqueeze(0)

        # Now x is (batch, seq, landmarks, 2). Flatten landmarks and coords into embedding dim
        batch_size, seq_len = x.shape[0], x.shape[1]
        x = x.flatten(start_dim=2)  # (batch, seq, feat)

        # Ensure tensors and any lazily-created modules are on the same device/dtype as the model
        device = self.pos.device
        dtype = self.pos.dtype

        # move/cast input to model device/dtype
        x = x.to(device=device, dtype=dtype)

        # Create input projection if not present or mismatched
        in_feat = x.shape[-1]
        if self.input_proj is None:
            # register a Linear layer mapping input features to d_model
            self.input_proj = nn.Linear(in_feat, self.d_model)
            # move projection parameters to the model device/dtype
            self.input_proj.to(device=device, dtype=dtype)

        h = self.input_proj(x)  # (batch, seq, d_model)

        # add positional encoding (truncate or expand as needed)
        if seq_len > self.pos.size(1):
            # expand positional encoding to cover seq_len
            extra = torch.randn(1, seq_len - self.pos.size(1), self.d_model, device=self.pos.device, dtype=self.pos.dtype)
            pos = torch.cat([self.pos, extra], dim=1)
        else:
            pos = self.pos[:, :seq_len, :]

        src = h + pos  # (batch, seq, d_model)

        # prepare tgt (class query) shape: (batch, tgt_len=1, d_model)
        tgt = self.class_query.unsqueeze(0).repeat(batch_size, 1, 1)

        # run transformer (batch_first=True)
        out = self.transformer(src, tgt)  # (batch, tgt_len, d_model)

        # project to classes
        res = self.linear_class(out)  # (batch, tgt_len, num_classes)

        return res


if __name__ == "__main__":
    pass
