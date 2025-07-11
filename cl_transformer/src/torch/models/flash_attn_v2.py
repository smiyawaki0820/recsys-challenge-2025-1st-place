import warnings
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", category=FutureWarning, module="flash_attn")
    from flash_attn.bert_padding import pad_input, unpad_input
    from flash_attn.modules.block import Block
    from flash_attn.modules.mha import MHA
    from flash_attn.modules.mlp import FusedMLP, Mlp


def create_mixer_cls(
    num_heads: int,
    dropout: float = 0.0,
    fused_bias_fc: bool = False,
    return_residual: bool = False,
):
    mixer_cls = partial(
        MHA,
        num_heads=num_heads,
        cross_attn=False,
        dropout=dropout,
        causal=False,
        fused_bias_fc=fused_bias_fc,
        use_flash_attn=True,
        return_residual=return_residual,
    )
    return mixer_cls


def create_mlp_cls(
    dim_feedforward: int,
    activation: str = "gelu_approx",
    fused_mlp: bool = False,
    return_residual: bool = False,
):
    if fused_mlp:
        if FusedMLP is None:
            raise ImportError("fused_dense is not installed")
        activation = (
            "gelu_approx" if activation in ["gelu_new", "gelu_fast", "gelu_approx", "gelu_pytorch_tanh"] else activation
        )
        assert activation in ["gelu_approx", "relu", "sqrelu"], f"Unsupported activation: {activation}"
        mlp_cls = partial(
            FusedMLP,
            hidden_features=dim_feedforward,
            activation=activation,
            return_residual=return_residual,
        )
    else:
        approximate = "tanh" if activation in ["gelu_new", "gelu_fast", "gelu_approx", "gelu_pytorch_tanh"] else "none"
        activation_fn = partial(F.gelu, approximate=approximate) if "gelu" in activation else F.relu
        mlp_cls = partial(
            Mlp,
            hidden_features=dim_feedforward,
            activation=activation_fn,
            return_residual=return_residual,
        )
    return mlp_cls


def create_block(
    d_model: int,
    num_heads: int,
    dim_feedforward: int,
    dropout: float = 0.0,
    attention_dropout: float = 0.0,
    activation: str = "gelu",
    layer_norm_eps: float = 1e-5,
    norm_first: bool = False,
    fused_bias_fc: bool = False,
    fused_mlp: bool = False,
    fused_dropout_add_ln: bool = False,
):
    mixer_cls = create_mixer_cls(
        num_heads=num_heads,
        dropout=attention_dropout,
        fused_bias_fc=fused_bias_fc,
        return_residual=(not norm_first),
    )
    mlp_cls = create_mlp_cls(
        dim_feedforward=dim_feedforward,
        activation=activation,
        fused_mlp=fused_mlp,
        return_residual=(not norm_first),
    )
    norm_cls = partial(nn.LayerNorm, eps=layer_norm_eps)
    block = Block(
        d_model,
        mixer_cls,
        mlp_cls,
        norm_cls=norm_cls,
        prenorm=norm_first,
        resid_dropout1=dropout,
        resid_dropout2=dropout,
        fused_dropout_add_ln=fused_dropout_add_ln,
        return_residual=(not norm_first),
    )
    return block


class FlashAttentionTransformerEncoder(nn.Module):
    """
    Limitations:
    1. batch_first = True
    2. mask = None, src_key_padding_mask is only supported.
    3. is_causal = False
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
        activation: str = "relu",
        layer_norm_eps: float = 1e-5,
        norm_first: bool = False,
        fused_bias_fc: bool = False,
        fused_mlp: bool = False,
        fused_dropout_add_ln: bool = False,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                create_block(
                    d_model=d_model,
                    num_heads=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    attention_dropout=attention_dropout,
                    activation=activation,
                    layer_norm_eps=layer_norm_eps,
                    norm_first=norm_first,
                    fused_bias_fc=fused_bias_fc,
                    fused_mlp=fused_mlp,
                    fused_dropout_add_ln=fused_dropout_add_ln,
                )
                for _ in range(num_layers)
            ]
        )
        self.num_layers = num_layers
        self.norm_first = norm_first
        if norm_first:
            self.drop_f = nn.Dropout(dropout)
            self.ln_f = nn.LayerNorm(d_model, eps=layer_norm_eps)

    def forward(
        self,
        src: torch.Tensor,
        src_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden_states = src
        residual = None

        if src_key_padding_mask is None:
            mixer_kwargs = None
            for layer in self.layers:
                if self.norm_first:
                    hidden_states, residual = layer(hidden_states, residual, mixer_kwargs=mixer_kwargs)
                else:
                    hidden_states = layer(hidden_states, mixer_kwargs=mixer_kwargs)
            if self.norm_first:
                dropped = self.drop_f(hidden_states)
                residual = residual + dropped
                hidden_states = self.ln_f(residual)
        else:
            batch, seqlen = hidden_states.shape[:2]
            hidden_states, indices, cu_seqlens, max_seqlen_in_batch, _ = unpad_input(
                hidden_states, ~src_key_padding_mask
            )
            mixer_kwargs = {"cu_seqlens": cu_seqlens, "max_seqlen": max_seqlen_in_batch}
            for layer in self.layers:
                if self.norm_first:
                    hidden_states, residual = layer(hidden_states, residual, mixer_kwargs=mixer_kwargs)
                else:
                    hidden_states = layer(hidden_states, mixer_kwargs=mixer_kwargs)
            if self.norm_first:
                dropped = self.drop_f(hidden_states)
                residual = residual + dropped
                hidden_states = self.ln_f(residual)
            hidden_states = pad_input(hidden_states, indices, batch, seqlen)

        return hidden_states
