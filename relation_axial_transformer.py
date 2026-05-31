import torch
import torch.nn as nn


class DocREPairStructureBias(nn.Module):
    def __init__(self, dim, hidden_dim=512, dropout=0.1, gate_init=0.2):
        super().__init__()
        self.reverse_proj = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.path_proj = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Linear(dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
        )
        self.reverse_gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 1),
            nn.Sigmoid(),
        )
        self.path_gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 1),
            nn.Sigmoid(),
        )
        self.out_norm = nn.LayerNorm(dim)
        gate_init = min(max(gate_init, 1e-4), 1 - 1e-4)
        gate_bias = torch.log(torch.tensor(gate_init / (1.0 - gate_init))).item()
        nn.init.zeros_(self.reverse_gate[-2].weight)
        nn.init.constant_(self.reverse_gate[-2].bias, gate_bias)
        nn.init.zeros_(self.path_gate[-2].weight)
        nn.init.constant_(self.path_gate[-2].bias, gate_bias)

    def forward(self, x, entity_mask):
        pair_mask = entity_mask[:, :, None] & entity_mask[:, None, :]
        mask = entity_mask.to(x.dtype)
        denom = mask.sum(dim=1).clamp_min(1.0)

        reverse = x.transpose(1, 2)
        outgoing = (x * mask[:, None, :, None]).sum(dim=2) / denom[:, None, None]
        incoming = (x * mask[:, :, None, None]).sum(dim=1) / denom[:, None, None]
        outgoing = outgoing[:, :, None, :].expand_as(x)
        incoming = incoming[:, None, :, :].expand_as(x)
        path = self.path_proj(torch.cat([outgoing, incoming], dim=-1))

        reverse_delta = self.reverse_proj(reverse)
        reverse_gate = self.reverse_gate(torch.cat([x, reverse], dim=-1))
        path_gate = self.path_gate(torch.cat([x, path], dim=-1))
        out = self.out_norm(x + reverse_gate * reverse_delta + path_gate * path)
        return out * pair_mask.unsqueeze(-1).to(out.dtype)


class AxialRelationBlock(nn.Module):
    def __init__(self, dim, num_heads=4, hidden_dim=512, dropout=0.1):
        super().__init__()
        self.row_norm = nn.LayerNorm(dim)
        self.row_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.col_norm = nn.LayerNorm(dim)
        self.col_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x, entity_mask):
        bsz, ent_num, _, dim = x.shape
        key_padding = ~entity_mask.bool()

        row_x = self.row_norm(x).reshape(bsz * ent_num, ent_num, dim)
        row_key_padding = key_padding[:, None, :].expand(bsz, ent_num, ent_num).reshape(bsz * ent_num, ent_num)
        row_out, _ = self.row_attn(row_x, row_x, row_x, key_padding_mask=row_key_padding, need_weights=False)
        x = x + row_out.reshape(bsz, ent_num, ent_num, dim)

        col_x = self.col_norm(x).transpose(1, 2).reshape(bsz * ent_num, ent_num, dim)
        col_key_padding = key_padding[:, None, :].expand(bsz, ent_num, ent_num).reshape(bsz * ent_num, ent_num)
        col_out, _ = self.col_attn(col_x, col_x, col_x, key_padding_mask=col_key_padding, need_weights=False)
        x = x + col_out.reshape(bsz, ent_num, ent_num, dim).transpose(1, 2)

        x = x + self.ffn(self.ffn_norm(x))
        pair_mask = entity_mask[:, :, None] & entity_mask[:, None, :]
        return x * pair_mask.unsqueeze(-1).to(x.dtype)


class AxialRelationTransformer(nn.Module):
    def __init__(
        self,
        dim,
        num_layers=1,
        num_heads=4,
        hidden_dim=512,
        dropout=0.1,
        gate_init=0.3,
        use_attention_residual=False,
    ):
        super().__init__()
        self.use_attention_residual = use_attention_residual
        self.layers = nn.ModuleList([
            AxialRelationBlock(dim, num_heads=num_heads, hidden_dim=hidden_dim, dropout=dropout)
            for _ in range(num_layers)
        ])
        if self.use_attention_residual:
            self.depth_norm = nn.LayerNorm(dim)
            self.depth_query = nn.Parameter(torch.zeros(dim))
            self.depth_gate = nn.Sequential(
                nn.Linear(dim * 2, dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(dim, 1),
                nn.Sigmoid(),
            )
            nn.init.normal_(self.depth_query, mean=0.0, std=0.02)
            nn.init.zeros_(self.depth_gate[-2].weight)
            nn.init.constant_(self.depth_gate[-2].bias, 0.0)
        self.final_norm = nn.LayerNorm(dim)
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 1),
            nn.Sigmoid(),
        )
        gate_init = min(max(gate_init, 1e-4), 1 - 1e-4)
        nn.init.zeros_(self.gate[-2].weight)
        self.gate[-2].bias.data.fill_(torch.log(torch.tensor(gate_init / (1.0 - gate_init))).item())

    def attention_residual(self, current, states):
        candidates = torch.stack(states + [current], dim=1)
        normed = self.depth_norm(candidates)
        scores = torch.einsum("blijd,d->blij", normed, self.depth_query) / (current.size(-1) ** 0.5)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        fused = (candidates * weights).sum(dim=1)
        gate = self.depth_gate(torch.cat([current, fused], dim=-1))
        return gate * current + (1.0 - gate) * fused

    def forward(self, relation_map, entity_mask):
        if relation_map.numel() == 0:
            return relation_map
        residual = relation_map
        x = relation_map
        states = [relation_map]
        for layer in self.layers:
            x = layer(x, entity_mask)
            if self.use_attention_residual:
                x = self.attention_residual(x, states)
                states.append(x)
        x = self.final_norm(x)
        gate = self.gate(torch.cat([residual, x], dim=-1))
        return gate * residual + (1.0 - gate) * x
