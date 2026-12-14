import math

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from mamba_ssm import Mamba
except ImportError as e:
    raise ImportError("Install mamba-ssm to use the landmark generator.") from e


from landmark_topology import (
    FACEMESH_CONNECTION,
    _build_pose_content_sets,
    ori_sequence_idx,
)


def _normalized_adj_from_connections(node_mp_ids, connections, add_self_loops=True):
    """Build the symmetric degree-normalized adjacency in tensor order."""
    N = len(node_mp_ids)
    mp2local = {mp_id: i for i, mp_id in enumerate(node_mp_ids)}
    A = torch.zeros(N, N, dtype=torch.float32)
    for u, v in connections:
        if u in mp2local and v in mp2local:
            iu, iv = mp2local[u], mp2local[v]
            A[iu, iv] = 1.0
            A[iv, iu] = 1.0
    if add_self_loops:
        A.fill_diagonal_(1.0)

    deg = A.sum(dim=1)
    deg_inv_sqrt = torch.pow(deg.clamp_min(1e-6), -0.5)
    D_inv_sqrt = torch.diag(deg_inv_sqrt)
    A_hat = D_inv_sqrt @ A @ D_inv_sqrt
    return A_hat


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model=512, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model).float()
        pe.requires_grad = False
        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return self.pe[:, : x.size(1)]


class Conv2d(nn.Module):
    def __init__(self, cin, cout, kernel_size, stride, padding, residual=False, act="ReLU", *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.conv_block = nn.Sequential(
            nn.Conv2d(cin, cout, kernel_size, stride, padding), nn.BatchNorm2d(cout)
        )
        if act == "ReLU":
            self.act = nn.ReLU()
        elif act == "Tanh":
            self.act = nn.Tanh()
        else:
            self.act = nn.Identity()
        self.residual = residual

    def forward(self, x):
        out = self.conv_block(x)
        if self.residual:
            out += x
        return self.act(out)


def weight_init(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_normal_(m.weight)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.BatchNorm1d):
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)


class _GraphGCNLayer(nn.Module):
    def __init__(self, dim, dropout=0.0):
        super().__init__()
        self.lin = nn.Linear(dim, dim, bias=True)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h, A_hat):
        agg = torch.einsum("nm,bmc->bnc", A_hat, h)
        out = self.lin(agg)
        out = self.dropout(out)
        out = F.gelu(out)
        out = self.norm(out)
        return out


class _GraphAttnPool(nn.Module):
    """Global attention pooling over nodes."""

    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Linear(dim, 1)

    def forward(self, h):
        w = torch.softmax(self.gate(h).squeeze(-1), dim=1)
        pooled = torch.einsum("bn,bnc->bc", w, h)
        return pooled


class GraphLandmarkEncoder(nn.Module):
    """Pool a fixed landmark graph into one feature vector per frame."""

    def __init__(
        self,
        node_mp_ids,
        connections,
        in_dim=2,
        hidden=128,
        out_dim=512,
        depth=4,
        dropout=0.1,
        add_self_loops=True,
    ):
        super().__init__()
        A_hat = _normalized_adj_from_connections(node_mp_ids, connections, add_self_loops=add_self_loops)
        self.register_buffer("A_hat", A_hat)

        self.in_proj = nn.Linear(in_dim, hidden)
        self.in_norm = nn.LayerNorm(hidden)
        self.layers = nn.ModuleList([_GraphGCNLayer(hidden, dropout=dropout) for _ in range(depth)])
        self.pool = _GraphAttnPool(hidden)
        self.out_proj = nn.Sequential(
            nn.Linear(hidden, out_dim),
            nn.Tanh(),
        )

    def forward(self, x):
        h = x.transpose(1, 2).contiguous()
        h = self.in_proj(h)
        h = F.gelu(h)
        h = self.in_norm(h)

        for layer in self.layers:
            h = h + layer(h, self.A_hat)

        pooled = self.pool(h)
        y = self.out_proj(pooled)
        return y.unsqueeze(-1)


class MambaAttnEncoderLayer(nn.Module):
    def __init__(
        self,
        d_model,
        nhead,
        dim_feedforward=2048,
        dropout=0.1,
        d_state=16,
        d_conv=4,
        expand=2,
        attn_dropout=0.1,
        use_gating=True,
        attn_gate_init=-2.0,
    ):
        super().__init__()
        self.norm_m = nn.LayerNorm(d_model)
        self.mamba = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.drop_m = nn.Dropout(dropout)

        self.norm_a = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=attn_dropout, batch_first=True)
        self.drop_a = nn.Dropout(dropout)

        self.norm_f = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )
        self.drop_f = nn.Dropout(dropout)

        self.use_gating = use_gating
        if use_gating:
            self.gate = nn.Parameter(torch.tensor(float(attn_gate_init)).view(1))

    def forward(self, x, attn_mask=None, key_padding_mask=None):
        x = x + self.drop_m(self.mamba(self.norm_m(x)))

        qkv = self.norm_a(x)
        attn_out, _ = self.attn(
            qkv, qkv, qkv, attn_mask=attn_mask, key_padding_mask=key_padding_mask, need_weights=False
        )
        if self.use_gating:
            g = torch.sigmoid(self.gate)
            x = x + self.drop_a(g * attn_out)
        else:
            x = x + self.drop_a(attn_out)

        x = x + self.drop_f(self.ffn(self.norm_f(x)))
        return x


class MambaAttnEncoder(nn.Module):
    def __init__(
        self,
        d_model,
        nlayers,
        nhead,
        dim_feedforward=2048,
        dropout=0.1,
        d_state=16,
        d_conv=4,
        expand=2,
        attn_dropout=0.1,
        attn_gate_init=-2.0,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                MambaAttnEncoderLayer(
                    d_model,
                    nhead,
                    dim_feedforward,
                    dropout,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                    attn_dropout=attn_dropout,
                    use_gating=True,
                    attn_gate_init=attn_gate_init,
                )
                for _ in range(nlayers)
            ]
        )
        self.norm_out = nn.LayerNorm(d_model)

    def forward(self, x, attn_mask=None, key_padding_mask=None):
        for layer in self.layers:
            x = layer(x, attn_mask=attn_mask, key_padding_mask=key_padding_mask)
        return self.norm_out(x)


class Fusion_Mamba_encoder(nn.Module):
    def __init__(
        self,
        T,
        d_model,
        nlayers,
        nhead,
        dim_feedforward,
        dropout=0.1,
        mamba_d_state=32,
        mamba_d_conv=4,
        mamba_expand=2,
        attn_gate_init=-2.0,
    ):
        super().__init__()
        self.T = T
        self.position_v = PositionalEmbedding(d_model=512)
        self.position_a = PositionalEmbedding(d_model=512)
        self.modality = nn.Embedding(4, 512, padding_idx=0)
        self.dropout = nn.Dropout(p=dropout)

        self.temporal_model = MambaAttnEncoder(
            d_model=d_model,
            nlayers=nlayers,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            d_state=mamba_d_state,
            d_conv=mamba_d_conv,
            expand=mamba_expand,
            attn_dropout=dropout,
            attn_gate_init=attn_gate_init,
        )

    def forward(self, ref_embedding, mel_embedding, pose_embedding):
        B = pose_embedding.size(0)
        device = pose_embedding.device
        position_v_encoding = self.position_v(pose_embedding)
        position_a_encoding = self.position_a(mel_embedding)

        modality_v = self.modality(torch.full((B, self.T), 1, dtype=torch.long, device=device))
        modality_a = self.modality(torch.full((B, self.T), 2, dtype=torch.long, device=device))
        pose_tokens = pose_embedding + position_v_encoding + modality_v
        audio_tokens = mel_embedding + position_a_encoding + modality_a

        modality_r = self.modality(
            torch.full((ref_embedding.size(0), ref_embedding.size(1)), 3, dtype=torch.long, device=device)
        )
        ref_tokens = ref_embedding + modality_r

        input_tokens = torch.cat((ref_tokens, audio_tokens, pose_tokens), dim=1)
        input_tokens = self.dropout(input_tokens)

        output = self.temporal_model(input_tokens)
        return output


class Landmark_generator_mamba(nn.Module):
    def __init__(
        self,
        T,
        d_model,
        nlayers,
        nhead,
        dim_feedforward,
        dropout=0.1,
        graph_hidden=256,
        graph_depth=3,
        graph_dropout=0.05,
        mamba_d_state=32,
        mamba_d_conv=4,
        mamba_expand=2,
        head_dropout=0.05,
        residual_scale=0.25,
        use_ref_residual=True,
        attn_gate_init=-2.0,
    ):
        super(Landmark_generator_mamba, self).__init__()
        self.use_ref_residual = use_ref_residual
        self.delta_scale = nn.Parameter(torch.tensor(float(residual_scale)))
        self.mel_encoder = nn.Sequential(
            Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            Conv2d(32, 32, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(32, 32, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(32, 64, kernel_size=3, stride=(3, 1), padding=1),
            Conv2d(64, 64, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(64, 64, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(64, 128, kernel_size=3, stride=3, padding=1),
            Conv2d(128, 128, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(128, 128, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(128, 256, kernel_size=3, stride=(3, 2), padding=1),
            Conv2d(256, 256, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(256, 512, kernel_size=3, stride=1, padding=0),
            Conv2d(512, 512, kernel_size=1, stride=1, padding=0, act="Tanh"),
        )

        pose_node_mp_ids, _content_node_mp_ids = _build_pose_content_sets()
        ref_node_mp_ids = ori_sequence_idx

        self.pose_encoder = GraphLandmarkEncoder(
            node_mp_ids=pose_node_mp_ids,
            connections=FACEMESH_CONNECTION,
            in_dim=2,
            hidden=graph_hidden,
            out_dim=512,
            depth=graph_depth,
            dropout=graph_dropout,
            add_self_loops=True,
        )
        self.ref_encoder = GraphLandmarkEncoder(
            node_mp_ids=ref_node_mp_ids,
            connections=FACEMESH_CONNECTION,
            in_dim=2,
            hidden=graph_hidden,
            out_dim=512,
            depth=graph_depth,
            dropout=graph_dropout,
            add_self_loops=True,
        )

        self.fusion_Mamba = Fusion_Mamba_encoder(
            T,
            d_model,
            nlayers,
            nhead,
            dim_feedforward,
            dropout,
            mamba_d_state=mamba_d_state,
            mamba_d_conv=mamba_d_conv,
            mamba_expand=mamba_expand,
            attn_gate_init=attn_gate_init,
        )
        self.mouse_keypoint_map = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(head_dropout),
            nn.Linear(d_model, 40 * 2),
        )
        self.jaw_keypoint_map = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(head_dropout),
            nn.Linear(d_model // 2, 17 * 2),
        )

        self.apply(weight_init)
        self.Norm = nn.LayerNorm(512)

    def forward(self, T_mels, T_pose, Nl_pose, Nl_content):
        B, T, N_l = T_mels.size(0), T_mels.size(1), Nl_content.size(1)

        Nl_ref = torch.cat([Nl_pose, Nl_content], dim=3)
        Nl_ref = torch.cat([Nl_ref[i] for i in range(Nl_ref.size(0))], dim=0)

        T_mels = torch.cat([T_mels[i] for i in range(T_mels.size(0))], dim=0)
        T_pose = torch.cat([T_pose[i] for i in range(T_pose.size(0))], dim=0)

        mel_embedding = self.mel_encoder(T_mels).squeeze(-1).squeeze(-1)

        pose_embedding = self.pose_encoder(T_pose).squeeze(-1)
        ref_embedding = self.ref_encoder(Nl_ref).squeeze(-1)

        mel_embedding = self.Norm(mel_embedding)
        pose_embedding = self.Norm(pose_embedding)
        ref_embedding = self.Norm(ref_embedding)

        mel_embedding = torch.stack(torch.split(mel_embedding, T), dim=0)
        pose_embedding = torch.stack(torch.split(pose_embedding, T), dim=0)
        ref_embedding = torch.stack(torch.split(ref_embedding, N_l, dim=0), dim=0)

        output_tokens = self.fusion_Mamba(ref_embedding, mel_embedding, pose_embedding)

        lip_embedding = output_tokens[:, N_l : N_l + T, :]
        jaw_embedding = output_tokens[:, N_l + T :, :]

        output_mouse_landmark = self.mouse_keypoint_map(lip_embedding)
        output_jaw_landmark = self.jaw_keypoint_map(jaw_embedding)

        pred_delta = torch.reshape(
            torch.cat([output_jaw_landmark, output_mouse_landmark], dim=2), (B, T, -1, 2)
        )

        if self.use_ref_residual:
            ref_anchor = Nl_content.mean(dim=1).permute(0, 2, 1).unsqueeze(1)
            predict_content = ref_anchor + torch.tanh(pred_delta) * self.delta_scale.abs()
            predict_content = predict_content.clamp(0.0, 1.0)
        else:
            predict_content = pred_delta

        predict_content = torch.cat(
            [predict_content[i] for i in range(predict_content.size(0))], dim=0
        ).permute(0, 2, 1)

        return predict_content
