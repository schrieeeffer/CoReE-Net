import torch
import torch.nn as nn
from opt_einsum import contract
from long_seq import process_long_input
from losses import balanced_loss
import torch.nn.functional as F
try:
    from allennlp.modules.matrix_attention import DotProductMatrixAttention, CosineMatrixAttention, BilinearMatrixAttention
except ModuleNotFoundError:
    class DotProductMatrixAttention(nn.Module):
        def forward(self, matrix_1, matrix_2):
            return torch.bmm(matrix_1, matrix_2.transpose(1, 2))

    class CosineMatrixAttention(nn.Module):
        def forward(self, matrix_1, matrix_2):
            matrix_1 = F.normalize(matrix_1, p=2, dim=-1)
            matrix_2 = F.normalize(matrix_2, p=2, dim=-1)
            return torch.bmm(matrix_1, matrix_2.transpose(1, 2))

    class BilinearMatrixAttention(nn.Module):
        def __init__(self, matrix_1_dim, matrix_2_dim):
            super().__init__()
            self.weight = nn.Parameter(torch.empty(matrix_1_dim, matrix_2_dim))
            nn.init.xavier_uniform_(self.weight)

        def forward(self, matrix_1, matrix_2):
            intermediate = torch.matmul(matrix_1, self.weight)
            return torch.bmm(intermediate, matrix_2.transpose(1, 2))
from element_wise import ElementWiseMatrixAttention
from attn_unet import AttentionUNet
from relation_axial_transformer import AxialRelationTransformer, DocREPairStructureBias

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-8):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        norm = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight

class DocREModel(nn.Module):
    def __init__(self, config, args, model, emb_size=768, block_size=64, num_labels=-1):
        super().__init__()
        self.config = config
        self.bert_model = model
        self.hidden_size = config.hidden_size
        self.loss_fnt = balanced_loss(pos_weight=args.pos_loss_weight)
        self.use_attnres_bert = getattr(args, "use_attnres_bert", False)
        if self.use_attnres_bert:
            self.attnres_last_k = max(1, int(getattr(args, "attnres_last_k", 4)))
            self.attnres_use_fallback_gate = getattr(args, "attnres_use_fallback_gate", False)
            fallback_init = float(getattr(args, "attnres_fallback_init", 0.7))
            fallback_init = min(max(fallback_init, 1e-4), 1 - 1e-4)
            self.bert_attnres_query = nn.Parameter(torch.zeros(config.hidden_size))
            self.bert_attnres_norm = RMSNorm(config.hidden_size)
            if self.attnres_use_fallback_gate:
                self.bert_attnres_fallback_gate = nn.Linear(config.hidden_size * 2, 1)
            nn.init.normal_(self.bert_attnres_query, mean=0.0, std=0.02)
            if self.attnres_use_fallback_gate:
                nn.init.zeros_(self.bert_attnres_fallback_gate.weight)
                self.bert_attnres_fallback_gate.bias.data.fill_(torch.log(torch.tensor(fallback_init / (1.0 - fallback_init))).item())

        self.head_extractor = nn.Linear(1 * config.hidden_size + args.unet_out_dim, emb_size)
        self.tail_extractor = nn.Linear(1 * config.hidden_size + args.unet_out_dim, emb_size)
        # self.head_extractor = nn.Linear(1 * config.hidden_size , emb_size)
        # self.tail_extractor = nn.Linear(1 * config.hidden_size , emb_size)
        self.bilinear = nn.Linear(emb_size * block_size, config.num_labels)

        self.emb_size = emb_size
        self.block_size = block_size
        self.num_labels = num_labels

        self.bertdrop = nn.Dropout(0.6)
        self.unet_in_dim = args.unet_in_dim
        self.unet_out_dim = args.unet_in_dim
        self.liner = nn.Linear(config.hidden_size, args.unet_in_dim)
        self.min_height = args.max_height
        self.channel_type = args.channel_type
        self.segmentation_net = AttentionUNet(input_channels=args.unet_in_dim,
                                              class_number=args.unet_out_dim,
                                              down_channel=args.down_dim,
                                              use_scale_attnres=getattr(args, "use_unet_scale_attnres", False))
        self.use_relation_gate = getattr(args, "use_relation_gate", False)
        self.use_relation_bias = getattr(args, "use_relation_bias", False)
        self.use_pair_interaction = getattr(args, "use_pair_interaction", False)
        self.use_pair_attnres = getattr(args, "use_pair_attnres", False)
        self.use_evidence_aware = getattr(args, "use_evidence_aware", False)
        self.use_axial_relation_transformer = getattr(args, "use_axial_relation_transformer", False)
        self.use_no_cnn_axial_relation = getattr(args, "use_no_cnn_axial_relation", False)
        self.use_no_cnn_final_pair_residual = getattr(args, "use_no_cnn_final_pair_residual", False)
        self.use_relation_aware_pair_bias = getattr(args, "use_relation_aware_pair_bias", False)
        self.use_dual_classifier = getattr(args, "use_dual_classifier", False)
        self.evidence_loss_weight = float(getattr(args, "evidence_loss_weight", 0.1))
        self.evidence_pos_weight = float(getattr(args, "evidence_pos_weight", 6.0))
        if self.use_no_cnn_axial_relation:
            self.no_cnn_pair_proj = nn.Sequential(
                nn.LayerNorm(args.unet_in_dim),
                nn.Linear(args.unet_in_dim, args.unet_out_dim),
                nn.GELU(),
                nn.Dropout(getattr(args, "axial_relation_dropout", 0.1)),
                nn.Linear(args.unet_out_dim, args.unet_out_dim),
            )
            if self.use_no_cnn_final_pair_residual:
                self.no_cnn_final_pair_gate = nn.Sequential(
                    nn.Linear(args.unet_out_dim * 2, args.unet_out_dim),
                    nn.GELU(),
                    nn.Dropout(getattr(args, "axial_relation_dropout", 0.1)),
                    nn.Linear(args.unet_out_dim, 1),
                    nn.Sigmoid(),
                )
                nn.init.zeros_(self.no_cnn_final_pair_gate[-2].weight)
                nn.init.constant_(self.no_cnn_final_pair_gate[-2].bias, 0.0)
        if self.use_axial_relation_transformer or self.use_no_cnn_axial_relation:
            self.axial_relation_transformer = AxialRelationTransformer(
                dim=args.unet_out_dim,
                num_layers=getattr(args, "axial_relation_layers", 1),
                num_heads=getattr(args, "axial_relation_heads", 4),
                hidden_dim=getattr(args, "axial_relation_hidden", args.unet_out_dim * 2),
                dropout=getattr(args, "axial_relation_dropout", 0.1),
                gate_init=getattr(args, "axial_relation_gate_init", 0.3),
                use_attention_residual=getattr(args, "axial_use_attention_residual", False),
            )
        if self.use_relation_aware_pair_bias:
            self.relation_aware_pair_bias = DocREPairStructureBias(
                dim=args.unet_out_dim,
                hidden_dim=getattr(args, "relation_aware_bias_hidden", args.unet_out_dim * 2),
                dropout=getattr(args, "relation_aware_bias_dropout", getattr(args, "axial_relation_dropout", 0.1)),
                gate_init=getattr(args, "relation_aware_bias_gate_init", 0.2),
            )
        if self.use_pair_attnres:
            self.pair_attnres_h_proj = nn.Linear(config.hidden_size, args.unet_out_dim)
            self.pair_attnres_t_proj = nn.Linear(config.hidden_size, args.unet_out_dim)
            self.pair_attnres_diff_proj = nn.Linear(config.hidden_size, args.unet_out_dim)
            self.pair_attnres_norm = nn.LayerNorm(args.unet_out_dim)
            self.pair_attnres_query = nn.Sequential(
                nn.Linear(config.hidden_size * 2 + args.unet_out_dim, args.unet_out_dim),
                nn.GELU(),
                nn.Linear(args.unet_out_dim, args.unet_out_dim)
            )
            self.pair_attnres_gate = nn.Sequential(
                nn.Linear(config.hidden_size * 2 + args.unet_out_dim * 2, args.unet_out_dim),
                nn.GELU(),
                nn.Linear(args.unet_out_dim, 1),
                nn.Sigmoid()
            )
        if self.use_evidence_aware:
            self.evidence_sent_proj = nn.Linear(config.hidden_size, args.unet_out_dim)
            self.evidence_query = nn.Sequential(
                nn.Linear(config.hidden_size * 2 + args.unet_out_dim, args.unet_out_dim),
                nn.GELU(),
                nn.Linear(args.unet_out_dim, args.unet_out_dim)
            )
            self.evidence_context_proj = nn.Linear(config.hidden_size, args.unet_out_dim)
            self.evidence_gate = nn.Sequential(
                nn.Linear(config.hidden_size * 2 + args.unet_out_dim * 2, args.unet_out_dim),
                nn.GELU(),
                nn.Linear(args.unet_out_dim, 1),
                nn.Sigmoid()
            )
        if self.use_relation_gate:
            gate_hidden = getattr(args, "relation_gate_hidden", 256)
            gate_dropout = getattr(args, "relation_gate_dropout", 0.1)
            self.relation_gate = nn.Sequential(
                nn.Linear(config.hidden_size * 2 + args.unet_out_dim, gate_hidden),
                nn.GELU(),
                nn.Dropout(gate_dropout),
                nn.Linear(gate_hidden, emb_size * 2),
                nn.Sigmoid()
            )
        if self.use_relation_bias:
            self.relation_bias = nn.Sequential(
                nn.Linear(args.unet_out_dim, args.unet_out_dim),
                nn.GELU(),
                nn.Linear(args.unet_out_dim, config.num_labels)
            )
        if self.use_pair_interaction:
            pair_heads = getattr(args, "pair_interaction_heads", 4)
            pair_hidden = getattr(args, "pair_interaction_hidden", args.unet_out_dim * 2)
            pair_dropout = getattr(args, "pair_interaction_dropout", 0.1)
            self.pair_interaction_ln1 = nn.LayerNorm(args.unet_out_dim)
            self.pair_interaction_attn = nn.MultiheadAttention(
                embed_dim=args.unet_out_dim,
                num_heads=pair_heads,
                dropout=pair_dropout,
                batch_first=True
            )
            self.pair_interaction_ln2 = nn.LayerNorm(args.unet_out_dim)
            self.pair_interaction_ffn = nn.Sequential(
                nn.Linear(args.unet_out_dim, pair_hidden),
                nn.GELU(),
                nn.Dropout(pair_dropout),
                nn.Linear(pair_hidden, args.unet_out_dim)
            )
        if self.use_dual_classifier:
            dual_hidden = getattr(args, "dual_classifier_hidden", args.unet_out_dim)
            dual_dropout = getattr(args, "dual_classifier_dropout", 0.1)
            self.direct_classifier = nn.Sequential(
                nn.Linear(args.unet_out_dim, dual_hidden),
                nn.GELU(),
                nn.Dropout(dual_dropout),
                nn.Linear(dual_hidden, config.num_labels)
            )
            self.classifier_fusion_gate = nn.Sequential(
                nn.Linear(emb_size * 2 + args.unet_out_dim, dual_hidden),
                nn.GELU(),
                nn.Dropout(dual_dropout),
                nn.Linear(dual_hidden, 1),
                nn.Sigmoid()
            )

    def fuse_bert_layers(self, hidden_states, attention_mask):
        all_layers = list(hidden_states)[1:]
        layer_count = min(self.attnres_last_k, len(all_layers))
        layers = torch.stack(all_layers[-layer_count:], dim=1)
        base = layers[:, -1]
        normed_layers = self.bert_attnres_norm(layers)
        scores = torch.einsum("blsh,h->bls", normed_layers, self.bert_attnres_query) / (self.hidden_size ** 0.5)
        if attention_mask is not None:
            token_mask = attention_mask.unsqueeze(1).bool()
            scores = scores.masked_fill(~token_mask, -1e4)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        fused = (layers * weights).sum(dim=1)
        if self.attnres_use_fallback_gate:
            gate = torch.sigmoid(self.bert_attnres_fallback_gate(torch.cat([fused, base], dim=-1)))
            fused = gate * base + (1.0 - gate) * fused
        if attention_mask is not None:
            fused = fused * attention_mask.unsqueeze(-1).to(fused.dtype)
        return fused

    def refine_pair_features(self, h_t, hts):
        if (not self.use_pair_interaction) or h_t.size(0) == 0:
            return h_t
        outputs = []
        start = 0
        for ht_index in hts:
            pair_num = len(ht_index)
            if pair_num <= 1:
                outputs.append(h_t[start:start + pair_num])
                start += pair_num
                continue
            x = h_t[start:start + pair_num].unsqueeze(0)
            attn_in = self.pair_interaction_ln1(x)
            attn_out, _ = self.pair_interaction_attn(attn_in, attn_in, attn_in, need_weights=False)
            x = x + attn_out
            x = x + self.pair_interaction_ffn(self.pair_interaction_ln2(x))
            outputs.append(x.squeeze(0))
            start += pair_num
        return torch.cat(outputs, dim=0)

    def pair_conditioned_attnres(self, h_t, hs_raw, ts_raw):
        if (not self.use_pair_attnres) or h_t.size(0) == 0:
            return h_t
        h_view = self.pair_attnres_h_proj(hs_raw)
        t_view = self.pair_attnres_t_proj(ts_raw)
        d_view = self.pair_attnres_diff_proj(torch.abs(hs_raw - ts_raw))
        candidates = torch.stack([h_t, h_view, t_view, d_view], dim=1)
        query = self.pair_attnres_query(torch.cat([hs_raw, ts_raw, h_t], dim=-1))
        scores = torch.einsum("bkd,bd->bk", self.pair_attnres_norm(candidates), query) / (h_t.size(-1) ** 0.5)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        fused = (candidates * weights).sum(dim=1)
        gate = self.pair_attnres_gate(torch.cat([hs_raw, ts_raw, h_t, fused], dim=-1))
        return gate * h_t + (1.0 - gate) * fused

    def get_sentence_representations(self, sequence_output, sent_pos):
        sentence_reps = []
        seq_len = sequence_output.size(1)
        offset = 1 if self.config.transformer_type in ["bert", "roberta"] else 0
        for b, spans in enumerate(sent_pos):
            reps = []
            for start, end in spans:
                s = max(0, min(seq_len, start + offset))
                e = max(s + 1, min(seq_len, end + offset))
                reps.append(sequence_output[b, s:e].mean(dim=0))
            if len(reps) == 0:
                reps.append(sequence_output[b, :1].mean(dim=0))
            sentence_reps.append(torch.stack(reps, dim=0))
        return sentence_reps

    def evidence_aware_refine(self, h_t, hs_raw, ts_raw, hts, sent_pos, sequence_output, evidence=None):
        zero_loss = h_t.new_tensor(0.0)
        if (not self.use_evidence_aware) or h_t.size(0) == 0 or sent_pos is None:
            return h_t, zero_loss
        sentence_reps = self.get_sentence_representations(sequence_output, sent_pos)
        outputs = []
        losses = []
        start = 0
        for doc_idx, ht_index in enumerate(hts):
            pair_num = len(ht_index)
            if pair_num == 0:
                continue
            end = start + pair_num
            pair_h = hs_raw[start:end]
            pair_t = ts_raw[start:end]
            pair_feat = h_t[start:end]
            sent_rep = sentence_reps[doc_idx]
            sent_feat = self.evidence_sent_proj(sent_rep)
            query = self.evidence_query(torch.cat([pair_h, pair_t, pair_feat], dim=-1))
            scores = torch.matmul(query, sent_feat.transpose(0, 1)) / (pair_feat.size(-1) ** 0.5)
            weights = torch.softmax(scores, dim=-1)
            context = torch.matmul(weights, sent_rep)
            context_feat = self.evidence_context_proj(context)
            gate = self.evidence_gate(torch.cat([pair_h, pair_t, pair_feat, context_feat], dim=-1))
            outputs.append(gate * pair_feat + (1.0 - gate) * context_feat)
            if evidence is not None and doc_idx < len(evidence):
                target = scores.new_zeros(scores.shape)
                for pair_idx, ev_sents in enumerate(evidence[doc_idx][:pair_num]):
                    for sent_id in ev_sents:
                        if 0 <= sent_id < target.size(1):
                            target[pair_idx, sent_id] = 1.0
                loss = F.binary_cross_entropy_with_logits(scores, target, reduction='none')
                loss = loss * torch.where(target > 0, loss.new_tensor(self.evidence_pos_weight), loss.new_tensor(1.0))
                losses.append(loss.mean())
            start = end
        if len(outputs) == 0:
            return h_t, zero_loss
        refined = torch.cat(outputs, dim=0)
        if len(losses) > 0:
            return refined, torch.stack(losses).mean() * self.evidence_loss_weight
        return refined, zero_loss


    def encode(self, input_ids, attention_mask,entity_pos):
        config = self.config
        if config.transformer_type == "bert":
            start_tokens = [config.cls_token_id]
            end_tokens = [config.sep_token_id]
        elif config.transformer_type == "roberta":
            start_tokens = [config.cls_token_id]
            end_tokens = [config.sep_token_id, config.sep_token_id]
        sequence_output, attention = process_long_input(
            self.bert_model,
            input_ids,
            attention_mask,
            start_tokens,
            end_tokens,
            output_hidden_states=self.use_attnres_bert,
            fuse_hidden_states_fn=self.fuse_bert_layers if self.use_attnres_bert else None,
        )
        return sequence_output, attention

    def get_hrt(self, sequence_output, attention, entity_pos, hts):
        offset = 1 if self.config.transformer_type in ["bert", "roberta"] else 0
        bs, h, _, c = attention.size()
        # ne = max([len(x) for x in entity_pos])  # 本次bs中的最大实体数

        hss, tss, rss = [], [], []
        entity_es = []
        entity_as = []
        for i in range(len(entity_pos)):
            entity_embs, entity_atts = [], []
            for entity_num, e in enumerate(entity_pos[i]):
                if len(e) > 1:
                    e_emb, e_att = [], []
                    for start, end in e:
                        if start + offset < c:
                            # In case the entity mention is truncated due to limited max seq length.
                            e_emb.append(sequence_output[i, start + offset])
                            e_att.append(attention[i, :, start + offset])
                    if len(e_emb) > 0:
                        e_emb = torch.logsumexp(torch.stack(e_emb, dim=0), dim=0)
                        e_att = torch.stack(e_att, dim=0).mean(0)
                    else:
                        e_emb = torch.zeros(self.config.hidden_size).to(sequence_output)
                        e_att = torch.zeros(h, c).to(attention)
                else:
                    start, end = e[0]
                    if start + offset < c:
                        e_emb = sequence_output[i, start + offset]
                        e_att = attention[i, :, start + offset]
                    else:
                        e_emb = torch.zeros(self.config.hidden_size).to(sequence_output)
                        e_att = torch.zeros(h, c).to(attention)
                entity_embs.append(e_emb)
                entity_atts.append(e_att)
            for _ in range(self.min_height-entity_num-1):
                entity_atts.append(e_att)

            entity_embs = torch.stack(entity_embs, dim=0)  # [n_e, d]
            entity_atts = torch.stack(entity_atts, dim=0)  # [n_e, h, seq_len]


            entity_es.append(entity_embs)
            entity_as.append(entity_atts)
            ht_i = torch.LongTensor(hts[i]).to(sequence_output.device)
            hs = torch.index_select(entity_embs, 0, ht_i[:, 0])
            ts = torch.index_select(entity_embs, 0, ht_i[:, 1])

            hss.append(hs)
            tss.append(ts)
        hss = torch.cat(hss, dim=0)
        tss = torch.cat(tss, dim=0)
        return hss, tss, entity_es, entity_as

    def get_mask(self, ents, bs, ne, run_device):
        ent_mask = torch.zeros(bs, ne, device=run_device)
        rel_mask = torch.zeros(bs, ne, ne, device=run_device)
        for _b in range(bs):
            ent_mask[_b, :len(ents[_b])] = 1
            rel_mask[_b, :len(ents[_b]), :len(ents[_b])] = 1
        return ent_mask, rel_mask


    def get_ht(self, rel_enco, hts):
        htss = []
        for i in range(len(hts)):
            ht_index = hts[i]
            for (h_index, t_index) in ht_index:
                htss.append(rel_enco[i,h_index,t_index])
        htss = torch.stack(htss,dim=0)
        return htss

    def get_channel_map(self, sequence_output, entity_as):
        # sequence_output = sequence_output.to('cpu')
        # attention = attention.to('cpu')
        bs,_,d = sequence_output.size()
        # ne = max([len(x) for x in entity_as])  # 本次bs中的最大实体数
        ne = self.min_height

        index_pair = []
        for i in range(ne):
            tmp = torch.cat((torch.ones((ne, 1), dtype=int) * i, torch.arange(0, ne).unsqueeze(1)), dim=-1)
            index_pair.append(tmp)
        index_pair = torch.stack(index_pair, dim=0).reshape(-1, 2).to(sequence_output.device)
        map_rss = []
        for b in range(bs):
            entity_atts = entity_as[b]
            h_att = torch.index_select(entity_atts, 0, index_pair[:, 0])
            t_att = torch.index_select(entity_atts, 0, index_pair[:, 1])
            ht_att = (h_att * t_att).mean(1)
            ht_att = ht_att / (ht_att.sum(1, keepdim=True) + 1e-5)
            rs = contract("ld,rl->rd", sequence_output[b], ht_att)
            map_rss.append(rs)
        map_rss = torch.cat(map_rss, dim=0).reshape(bs, ne, ne, d)
        return map_rss

    def forward(self,
                input_ids=None,
                attention_mask=None,
                labels=None,
                entity_pos=None,
                hts=None,
                instance_mask=None,
                return_logits=False,
                batch_indices=None,
                sent_pos=None,
                evidence=None
                ):

        sequence_output, attention = self.encode(input_ids, attention_mask,entity_pos)

        # Robust Slicing Logic for DataParallel
        # Goal: Ensure entity_pos/hts/labels match the local batch size of sequence_output
        local_bs = sequence_output.size(0)
        
        # Method 1: Use batch_indices if available and valid
        sliced = False
        if batch_indices is not None and entity_pos is not None:
            indices = batch_indices.cpu().tolist()
            # Only use indices if they look like a valid slice (length matches local_bs)
            if len(indices) == local_bs:
                try:
                    # Check if indices are within range
                    if max(indices) < len(entity_pos):
                        entity_pos = [entity_pos[i] for i in indices]
                        if hts is not None:
                            hts = [hts[i] for i in indices]
                        if labels is not None:
                            labels = [labels[i] for i in indices]
                        if sent_pos is not None:
                            sent_pos = [sent_pos[i] for i in indices]
                        if evidence is not None:
                            evidence = [evidence[i] for i in indices]
                        sliced = True
                except:
                    pass # Fallback to Method 2

        # Method 2: Fallback based on device index (assuming standard DataParallel distribution)
        if not sliced and entity_pos is not None and len(entity_pos) > local_bs:
            # This happens if batch_indices failed to scatter or wasn't passed
            device_idx = sequence_output.device.index
            # Estimate start index assuming equal splitting across available GPUs
            # This assumes GPUs are used sequentially 0, 1, 2... and batch is split evenly
            # If batch sizes are uneven, this might be slightly off, but better than crashing
            start_idx = device_idx * local_bs
            end_idx = start_idx + local_bs
            
            # Clamp to valid range
            start_idx = min(start_idx, len(entity_pos))
            end_idx = min(end_idx, len(entity_pos))
            
            entity_pos = entity_pos[start_idx:end_idx]
            if hts is not None:
                hts = hts[start_idx:end_idx]
            if labels is not None:
                labels = labels[start_idx:end_idx]
            if sent_pos is not None:
                sent_pos = sent_pos[start_idx:end_idx]
            if evidence is not None:
                evidence = evidence[start_idx:end_idx]

        bs, sequen_len, d = sequence_output.shape
        run_device = sequence_output.device.index
        ne = max([len(x) for x in entity_pos])  # 本次bs中的最大实体数
        ent_mask, rel_mask = self.get_mask(entity_pos, bs, ne, run_device)

        # get hs, ts and entity_embs >> entity_rs
        hs, ts, entity_embs, entity_as = self.get_hrt(sequence_output, attention, entity_pos, hts)


        # 获得通道map的两种不同方法
        if self.channel_type == 'context-based':
            feature_map = self.get_channel_map(sequence_output, entity_as)
            ##print('feature_map:', feature_map.shape)
            attn_input = self.liner(feature_map).permute(0, 3, 1, 2).contiguous()

        elif self.channel_type == 'similarity-based':
            ent_encode = sequence_output.new_zeros(bs, self.min_height, d)
            for _b in range(bs):
                entity_emb = entity_embs[_b]
                entity_num = entity_emb.size(0)
                ent_encode[_b, :entity_num, :] = entity_emb
            # similar0 = ElementWiseMatrixAttention()(ent_encode, ent_encode).unsqueeze(-1)
            similar1 = DotProductMatrixAttention()(ent_encode, ent_encode).unsqueeze(-1)
            similar2 = CosineMatrixAttention()(ent_encode, ent_encode).unsqueeze(-1)
            similar3 = BilinearMatrixAttention(self.emb_size, self.emb_size).to(ent_encode.device)(ent_encode, ent_encode).unsqueeze(-1)
            attn_input = torch.cat([similar1,similar2,similar3],dim=-1).permute(0, 3, 1, 2).contiguous()
        else:
            raise Exception("channel_type must be specify correctly")

        if self.use_no_cnn_axial_relation:
            raw_attn_map = self.no_cnn_pair_proj(attn_input.permute(0, 2, 3, 1).contiguous())
            attn_map = raw_attn_map
        else:
            raw_attn_map = None
            attn_map = self.segmentation_net(attn_input)
        if self.use_axial_relation_transformer or self.use_no_cnn_axial_relation:
            axial_mask = ent_mask.new_zeros(bs, attn_map.size(1))
            for _b in range(bs):
                axial_mask[_b, :len(entity_pos[_b])] = 1
            attn_map = self.axial_relation_transformer(attn_map, axial_mask.bool())
            if self.use_relation_aware_pair_bias:
                attn_map = self.relation_aware_pair_bias(attn_map, axial_mask.bool())
        if self.use_no_cnn_final_pair_residual and raw_attn_map is not None:
            final_gate = self.no_cnn_final_pair_gate(torch.cat([raw_attn_map, attn_map], dim=-1))
            attn_map = final_gate * raw_attn_map + (1.0 - final_gate) * attn_map
        h_t = self.get_ht (attn_map, hts)
        h_t = self.refine_pair_features(h_t, hts)
        h_t = self.pair_conditioned_attnres(h_t, hs, ts)
        h_t, evidence_loss = self.evidence_aware_refine(h_t, hs, ts, hts, sent_pos, sequence_output, evidence)

        hs = torch.tanh(self.head_extractor(torch.cat([hs, h_t], dim=1)))
        ts = torch.tanh(self.tail_extractor(torch.cat([ts, h_t], dim=1)))
        if self.use_relation_gate:
            gate_input = torch.cat([hs, ts, h_t], dim=1)
            gate = self.relation_gate(gate_input)
            gate_h, gate_t = torch.chunk(gate, 2, dim=-1)
            hs = hs * (1.0 + gate_h)
            ts = ts * (1.0 + gate_t)


        b1 = hs.view(-1, self.emb_size // self.block_size, self.block_size)
        b2 = ts.view(-1, self.emb_size // self.block_size, self.block_size)
        bl = (b1.unsqueeze(3) * b2.unsqueeze(2)).view(-1, self.emb_size * self.block_size)
        logits = self.bilinear(bl)
        if self.use_dual_classifier:
            gate_input = torch.cat([hs, ts, h_t], dim=1)
            fusion_gate = self.classifier_fusion_gate(gate_input)
            direct_logits = self.direct_classifier(h_t)
            logits = logits + fusion_gate * direct_logits
        if self.use_relation_bias:
            logits = logits + self.relation_bias(h_t)


        if return_logits:
            return logits
        output = (self.loss_fnt.get_label(logits, num_labels=self.num_labels))
        if labels is not None:
            labels = [torch.tensor(label) for label in labels]
            labels = torch.cat(labels, dim=0).to(logits)
            loss = self.loss_fnt(logits.float(), labels.float())
            loss = loss + evidence_loss
            output = (loss.to(sequence_output), output)
        return output
