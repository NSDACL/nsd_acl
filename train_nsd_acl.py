import argparse
import os
import os.path as osp
import random
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch_geometric.utils import add_remaining_self_loops, subgraph

from pGRACE.dataset import get_dataset
from pGRACE.functional import drop_feature, compute_nsd_edge_weights, compute_nsd_scores
from pGRACE.model import Encoder, GRACE, NSDAnomalyScoreHead, NSDPriorGuidedAugmentor
from pGRACE.utils import generate_split, get_activation, get_base_model
from simple_param.sp import SimpleParam

global_score_buffer = []
global_label_buffer = []


def _sync_legacy_param_keys(param_dict):
    key_pairs = [
        ('nsd_hop', 'isp_hop'),
        ('nsd_use_hop', 'isp_use_hop'),
        ('nsd_sep_lambda', 'isp_sep_lambda'),
        ('nsd_sep_margin', 'isp_sep_margin'),
        ('nsd_high_quantile', 'isp_high_quantile'),
    ]
    for new_key, old_key in key_pairs:
        if new_key not in param_dict and old_key in param_dict:
            param_dict[new_key] = param_dict[old_key]
        if old_key not in param_dict and new_key in param_dict:
            param_dict[old_key] = param_dict[new_key]
    return param_dict


def resolve_cl_batch_size(args, sample_size=None):
    if getattr(args, 'cl_batch_size', None) is not None and args.cl_batch_size > 0:
        return int(args.cl_batch_size)
    dataset_name = str(args.dataset).lower()
    if dataset_name == 'coauthor-phy':
        return 1024
    if dataset_name == 'reddit':
        return 64
    if dataset_name == 'dgraphfin':
        return 64
    if dataset_name == 'yelp':
        return 128
    if dataset_name == 'elliptic':
        return 128
    if sample_size is not None and sample_size > 50000:
        return 256
    return None


def resolve_train_sample_size(args, num_nodes):
    if getattr(args, 'train_node_sample_size', None) is not None and args.train_node_sample_size > 0:
        return int(min(args.train_node_sample_size, num_nodes))
    if getattr(args, 'train_node_sample_ratio', None) is not None and args.train_node_sample_ratio > 0:
        return int(max(1, min(num_nodes, round(num_nodes * args.train_node_sample_ratio))))
    dataset_name = str(args.dataset).lower()
    if dataset_name == 'reddit':
        return int(min(num_nodes, 20000))
    if dataset_name == 'dgraphfin':
        return int(min(num_nodes, 30000))
    if dataset_name == 'yelp':
        return int(min(num_nodes, 50000))
    if dataset_name == 'elliptic':
        return int(min(num_nodes, 30000))
    if dataset_name == 'tsocial':
        return int(min(num_nodes, 30000))
    return num_nodes


def resolve_eval_sample_size(args, num_nodes):
    dataset_name = str(args.dataset).lower()
    if dataset_name == 'tsocial':
        return int(min(num_nodes, 30000))
    return num_nodes


def find_best_f1_threshold(score, y, eval_mask, num_steps=400):
    y_np = y.detach().cpu().numpy()
    eval_mask_np = eval_mask.detach().cpu().numpy()
    score_np = score.detach().cpu().numpy()

    y_true = y_np[eval_mask_np].astype(np.int64)
    if not set(np.unique(y_true)).issubset({0, 1}):
        raise ValueError('Labels must be binary {0,1} for threshold search.')
    y_score = score_np[eval_mask_np]

    if y_true.size == 0 or np.unique(y_true).size < 2:
        return 0.5, 0.0

    s_min = float(np.min(y_score))
    s_max = float(np.max(y_score))
    if s_min == s_max:
        y_pred = (y_score >= s_min).astype(np.int64)
        return s_min, f1_score(y_true, y_pred, zero_division=0)

    thresholds = np.linspace(s_min, s_max, int(num_steps))
    best_thr = float(thresholds[0])
    best_f1 = -1.0
    for thr in thresholds:
        y_pred = (y_score >= thr).astype(np.int64)
        cur_f1 = f1_score(y_true, y_pred, zero_division=0)
        if cur_f1 > best_f1:
            best_f1 = cur_f1
            best_thr = float(thr)
    return best_thr, float(best_f1)


def eval_auc_ap_f1_from_score(score, y, eval_mask, threshold=None):
    y_np = y.detach().cpu().numpy()
    eval_mask_np = eval_mask.detach().cpu().numpy()
    score_np = score.detach().cpu().numpy()

    y_true = y_np[eval_mask_np].astype(np.int64)
    if not set(np.unique(y_true)).issubset({0, 1}):
        raise ValueError('Labels must be binary {0,1} for evaluation.')
    y_score = score_np[eval_mask_np]

    unique_labels = np.unique(y_true)
    if unique_labels.size < 2:
        return {
            'auc': 0.5,
            'ap': 0.0,
            'f1': 0.0,
        }

    auc = roc_auc_score(y_true, y_score)
    ap = average_precision_score(y_true, y_score)

    threshold = 0.5 if threshold is None else float(threshold)
    y_pred = (y_score >= threshold).astype(np.int64)

    f1 = f1_score(y_true, y_pred, zero_division=0)

    return {
        'auc': auc,
        'ap': ap,
        'f1': f1,
    }


def sample_edge_index_with_keep_prob(
    edge_index,
    keep_prob,
    num_nodes,
    fallback_edge_index,
    deterministic=False,
    target_keep_ratio=None,
):
    num_edges = keep_prob.numel()
    if num_edges == 0:
        sampled_edge_index, _ = add_remaining_self_loops(fallback_edge_index, num_nodes=num_nodes)
        return sampled_edge_index
    if deterministic:
        keep_ratio = float(keep_prob.mean().item()) if target_keep_ratio is None else float(target_keep_ratio)
        keep_ratio = max(0.0, min(1.0, keep_ratio))
        k = int(round(keep_ratio * float(num_edges)))
        k = max(1, min(num_edges, k))
        topk_idx = torch.topk(keep_prob, k=k, largest=True).indices
        keep_mask = torch.zeros(num_edges, dtype=torch.bool, device=keep_prob.device)
        keep_mask[topk_idx] = True
    else:
        keep_mask = torch.bernoulli(keep_prob).to(torch.bool)
    sampled_edge_index = edge_index[:, keep_mask]
    if sampled_edge_index.size(1) == 0:
        sampled_edge_index, _ = add_remaining_self_loops(fallback_edge_index, num_nodes=num_nodes)
        return sampled_edge_index
    sampled_edge_index, _ = add_remaining_self_loops(sampled_edge_index, num_nodes=num_nodes)
    return sampled_edge_index


def compute_nsd_targets_from_subgraph(edge_index, x, hop, use_hop):
    nsd_node_scores_local = compute_nsd_scores(
        edge_index,
        x,
        hop=hop,
        use_hop=use_hop,
    )
    nsd_edge_weights_local = compute_nsd_edge_weights(
        edge_index,
        x,
        hop=hop,
        use_hop=use_hop,
        edge_aggr='sum',
    )
    nsd_node_norm_local = (nsd_node_scores_local - nsd_node_scores_local.min()) / (
        nsd_node_scores_local.max() - nsd_node_scores_local.min() + 1e-12
    )
    nsd_edge_norm_local = (nsd_edge_weights_local - nsd_edge_weights_local.min()) / (
        nsd_edge_weights_local.max() - nsd_edge_weights_local.min() + 1e-12
    )
    nsd_node_target_normal_local = 1.0 - nsd_node_norm_local
    nsd_node_target_abnormal_local = nsd_node_norm_local
    nsd_edge_target_normal_local = 1.0 - nsd_edge_norm_local
    nsd_edge_target_abnormal_local = nsd_edge_norm_local
    return (
        nsd_node_scores_local,
        nsd_edge_weights_local,
        nsd_node_norm_local,
        nsd_node_target_normal_local,
        nsd_node_target_abnormal_local,
        nsd_edge_target_normal_local,
        nsd_edge_target_abnormal_local,
    )


def train(epoch):
    model.train()
    augmentor.train()
    score_head.train()
    optimizer.zero_grad()

    sample_size = resolve_train_sample_size(args, data.num_nodes)
    dataset_name = str(args.dataset).lower()
    device = next(model.parameters()).device
    use_tsocial_subgraph = dataset_name == 'tsocial'

    loss_nsd_scores = nsd_node_scores
    loss_nsd_scores_norm = nsd_node_norm

    if use_tsocial_subgraph:
        node_idx = torch.randperm(data.num_nodes)[:sample_size]
        base_edge_index, _ = subgraph(
            node_idx,
            data.edge_index,
            relabel_nodes=True,
            num_nodes=data.num_nodes,
        )
        base_x = data.x[node_idx]
        base_x = base_x.to(device, non_blocking=True)
        base_edge_index = base_edge_index.to(device, non_blocking=True)
        (
            base_nsd_node_scores,
            base_nsd_edge_weights,
            base_nsd_node_norm,
            base_nsd_node_target_normal,
            base_nsd_node_target_abnormal,
            base_nsd_edge_target_normal,
            base_nsd_edge_target_abnormal,
        ) = compute_nsd_targets_from_subgraph(
            base_edge_index,
            base_x,
            hop=param['nsd_hop'],
            use_hop=param['nsd_use_hop'],
        )
        base_nsd_node_scores = base_nsd_node_scores.detach()
        base_nsd_edge_weights = base_nsd_edge_weights.detach()
        base_nsd_node_norm = base_nsd_node_norm.detach()
        base_nsd_node_target_normal = base_nsd_node_target_normal.detach()
        base_nsd_node_target_abnormal = base_nsd_node_target_abnormal.detach()
        base_nsd_edge_target_normal = base_nsd_edge_target_normal.detach()
        base_nsd_edge_target_abnormal = base_nsd_edge_target_abnormal.detach()
        loss_nsd_scores = base_nsd_node_scores
        loss_nsd_scores_norm = base_nsd_node_norm
    else:
        base_edge_index = data.edge_index
        base_nsd_edge_weights = nsd_edge_weights
        base_nsd_edge_target_normal = nsd_edge_target_normal
        base_nsd_edge_target_abnormal = nsd_edge_target_abnormal
        base_x = data.x
        base_nsd_node_scores = nsd_node_scores
        base_nsd_node_norm = nsd_node_norm
        base_nsd_node_target_normal = nsd_node_target_normal
        base_nsd_node_target_abnormal = nsd_node_target_abnormal

    learned_node_gate_normal, learned_node_gate_abnormal = augmentor.forward_node(
        base_x,
        base_nsd_node_scores
    )
    learned_edge_keep_prob_normal, learned_edge_keep_prob_abnormal = augmentor.forward_edge(
        base_edge_index,
        base_nsd_edge_weights,
        base_nsd_node_scores
    )

    node_prior_loss = (
        F.mse_loss(learned_node_gate_normal.squeeze(-1), base_nsd_node_target_normal)
        + F.mse_loss(learned_node_gate_abnormal.squeeze(-1), base_nsd_node_target_abnormal)
    )
    edge_prior_loss = (
        F.mse_loss(learned_edge_keep_prob_normal, base_nsd_edge_target_normal)
        + F.mse_loss(learned_edge_keep_prob_abnormal, base_nsd_edge_target_abnormal)
    )
    prior_loss = node_prior_loss + edge_prior_loss

    warmup_epochs = int(param['aug_warmup_epochs'])
    if warmup_epochs > 0:
        alpha = min(1.0, (epoch / warmup_epochs) ** 2)
    else:
        alpha = 1.0

    beta = float(param.get('aug_mix_beta', 0.7))
    mix_alpha = beta * alpha

    node_gate_normal = mix_alpha * learned_node_gate_normal + (1.0 - mix_alpha) * base_nsd_node_target_normal.unsqueeze(-1)
    node_gate_abnormal = mix_alpha * learned_node_gate_abnormal + (1.0 - mix_alpha) * base_nsd_node_target_abnormal.unsqueeze(-1)
    edge_keep_prob_normal = mix_alpha * learned_edge_keep_prob_normal + (1.0 - mix_alpha) * base_nsd_edge_target_normal
    edge_keep_prob_abnormal = mix_alpha * learned_edge_keep_prob_abnormal + (1.0 - mix_alpha) * base_nsd_edge_target_abnormal

    prob_min = float(param['aug_prob_min'])
    prob_max = float(param['aug_prob_max'])
    node_gate_normal = node_gate_normal.clamp(min=prob_min, max=prob_max)
    node_gate_abnormal = node_gate_abnormal.clamp(min=prob_min, max=prob_max)
    edge_keep_prob_normal = edge_keep_prob_normal.clamp(min=prob_min, max=prob_max)
    edge_keep_prob_abnormal = edge_keep_prob_abnormal.clamp(min=prob_min, max=prob_max)

    edge_index_1 = sample_edge_index_with_keep_prob(
        base_edge_index,
        edge_keep_prob_normal,
        base_x.size(0),
        base_edge_index,
    )
    edge_index_2 = sample_edge_index_with_keep_prob(
        base_edge_index,
        edge_keep_prob_abnormal,
        base_x.size(0),
        base_edge_index,
    )

    x_1 = drop_feature(base_x, param['drop_feature_rate_1'])
    x_2 = drop_feature(base_x, param['drop_feature_rate_2'])
    x_1 = x_1 * node_gate_normal
    x_2 = x_2 * node_gate_abnormal

    if (not use_tsocial_subgraph) and sample_size < data.num_nodes:
        node_idx = torch.randperm(data.num_nodes, device=data.x.device)[:sample_size]
        edge_index_1, _ = subgraph(node_idx, edge_index_1, relabel_nodes=True, num_nodes=data.num_nodes)
        edge_index_2, _ = subgraph(node_idx, edge_index_2, relabel_nodes=True, num_nodes=data.num_nodes)
        x_1 = x_1[node_idx]
        x_2 = x_2[node_idx]
        loss_nsd_scores = loss_nsd_scores[node_idx]
        loss_nsd_scores_norm = loss_nsd_scores_norm[node_idx]

    z1 = model(x_1, edge_index_1)
    z2 = model(x_2, edge_index_2)

    prior_score = loss_nsd_scores.to(z1.device, dtype=z1.dtype)

    if dataset_name == 'tsocial':
        tsocial_thr = param.get('tsocial_high_score_threshold', None)
        if tsocial_thr is not None:
            prior_q = torch.tensor(float(tsocial_thr), device=prior_score.device, dtype=prior_score.dtype)
        else:
            prior_q = prior_score.mean()
    else:
        prior_q = torch.quantile(prior_score, float(param['nsd_high_quantile']))
    prior_high_mask = prior_score >= prior_q
    prior_low_mask = ~prior_high_mask

    raw_score = score_head(z1, z2, loss_nsd_scores_norm)
    raw_score = raw_score.clamp(min=-5, max=5)
    anomaly_score = torch.sigmoid(raw_score)

    rank_group_source = str(param.get('rank_group_source', 'score')).lower()
    if rank_group_source not in ('score', 'prior'):
        rank_group_source = 'score'
    if rank_group_source == 'prior':
        rank_high_mask = prior_high_mask
        rank_low_mask = prior_low_mask
    else:
        group_score = raw_score.detach().view(-1)
        if dataset_name == 'tsocial':
            ts_q = float(param.get('tsocial_score_quantile', 0.7))
            ts_q = max(0.0, min(1.0, ts_q))
            rank_q = torch.quantile(group_score, ts_q)
        else:
            rank_q = torch.quantile(group_score, float(param['nsd_high_quantile']))
        rank_high_mask = group_score >= rank_q
        rank_low_mask = ~rank_high_mask

    if bool(prior_low_mask.any()):
        z1_low = z1[prior_low_mask]
        z2_low = z2[prior_low_mask]
        cl_batch_size = resolve_cl_batch_size(args, sample_size=sample_size)
        if cl_batch_size is not None:
            cl_batch_size = min(cl_batch_size, z1_low.size(0))
        low_pos_loss = model.loss(z1_low, z2_low, batch_size=cl_batch_size, node_weight=None)
    else:
        low_pos_loss = torch.zeros((), device=z1.device, dtype=z1.dtype)

    tsocial_disable_high_sep = dataset_name == 'tsocial' and bool(param.get('tsocial_disable_high_sep', True))
    if tsocial_disable_high_sep:
        high_sep_loss = torch.zeros((), device=z1.device, dtype=z1.dtype)
    else:
        if bool(prior_high_mask.any()):
            z1_high = z1[prior_high_mask]
            z2_high = z2[prior_high_mask]
            p1_high = F.normalize(model.projection(z1_high), dim=-1)
            p2_high = F.normalize(model.projection(z2_high), dim=-1)
            sim_high = (p1_high * p2_high).sum(dim=-1)
            high_sep_loss = F.relu(sim_high - float(param['nsd_sep_margin'])).mean()
        else:
            high_sep_loss = torch.zeros((), device=z1.device, dtype=z1.dtype)

    if bool(rank_high_mask.any()):
        score_high = raw_score[rank_high_mask]
        score_high_mean = score_high.mean()
    else:
        score_high_mean = torch.zeros((), device=z1.device, dtype=z1.dtype)
    if bool(rank_low_mask.any()):
        score_low = raw_score[rank_low_mask]
        score_low_mean = score_low.mean()
    else:
        score_low_mean = torch.zeros((), device=z1.device, dtype=z1.dtype)

    if dataset_name == 'tsocial':
        hist_scores = torch.cat(global_score_buffer, dim=0).to(z1.device) if len(global_score_buffer) > 0 else None
        hist_group_scores = torch.cat(global_label_buffer, dim=0).to(z1.device) if len(global_label_buffer) > 0 else None
        cur_scores = raw_score.view(-1)
        if rank_group_source == 'prior':
            cur_group_score = prior_high_mask.detach().to(raw_score.dtype).view(-1)
        else:
            cur_group_score = raw_score.detach().view(-1)

        if hist_scores is None:
            all_scores = cur_scores
            all_group_scores = cur_group_score
        else:
            all_scores = torch.cat([hist_scores, cur_scores], dim=0)
            all_group_scores = torch.cat([hist_group_scores, cur_group_score], dim=0)

        if rank_group_source == 'prior':
            global_rank_high_mask = all_group_scores >= 0.5
            global_rank_low_mask = ~global_rank_high_mask
        else:
            ts_q = float(param.get('tsocial_score_quantile', 0.7))
            ts_q = max(0.0, min(1.0, ts_q))
            global_rank_q = torch.quantile(all_group_scores, ts_q)
            global_rank_high_mask = all_group_scores >= global_rank_q
            global_rank_low_mask = ~global_rank_high_mask

        if bool(global_rank_high_mask.any()) and bool(global_rank_low_mask.any()):
            global_score_high = all_scores[global_rank_high_mask]
            global_score_low = all_scores[global_rank_low_mask]
            use_hard_pair_mining = bool(param.get('use_hard_pair_mining', True))
            if use_hard_pair_mining:
                max_high = min(int(global_score_high.numel()), 2048)
                max_low = min(int(global_score_low.numel()), 2048)
                if max_high > 0 and max_low > 0:
                    if int(global_score_high.numel()) > max_high:
                        high_idx = torch.randperm(int(global_score_high.numel()), device=global_score_high.device)[:max_high]
                        score_high_sample = global_score_high[high_idx]
                    else:
                        score_high_sample = global_score_high
                    if int(global_score_low.numel()) > max_low:
                        low_idx = torch.randperm(int(global_score_low.numel()), device=global_score_low.device)[:max_low]
                        score_low_sample = global_score_low[low_idx]
                    else:
                        score_low_sample = global_score_low
                else:
                    score_high_sample = global_score_high
                    score_low_sample = global_score_low
                pair_diff = score_high_sample.unsqueeze(1) - score_low_sample.unsqueeze(0)
                pair_diff = pair_diff.reshape(-1)
                if pair_diff.numel() > 0:
                    hard_k = int(param.get('hard_pair_k', 1024))
                    hard_k = min(hard_k, 512)
                    hard_k = max(1, min(hard_k, int(pair_diff.numel())))
                    if pair_diff.numel() > 0 and hard_k > 0 and hard_k <= int(pair_diff.numel()):
                        pair_diff = torch.topk(pair_diff, k=hard_k, largest=False).values
                        pairwise_score_rank_loss = F.relu(float(param['score_margin']) - pair_diff).mean()
                        score_rank_loss = pairwise_score_rank_loss
                    else:
                        pairwise_score_rank_loss = torch.zeros((), device=z1.device, dtype=z1.dtype)
                        score_rank_loss = pairwise_score_rank_loss
                else:
                    pairwise_score_rank_loss = torch.zeros((), device=z1.device, dtype=z1.dtype)
                    score_rank_loss = pairwise_score_rank_loss
            else:
                sample_k = int(param.get('score_pair_sample_size', 512))
                sample_k = max(1, sample_k)
                high_sample_n = min(int(global_score_high.numel()), sample_k)
                low_sample_n = min(int(global_score_low.numel()), sample_k)
                if high_sample_n > 0 and low_sample_n > 0:
                    if int(global_score_high.numel()) > high_sample_n:
                        score_high_sample = torch.topk(global_score_high, k=high_sample_n, largest=True).values
                    else:
                        score_high_sample = global_score_high
                    if int(global_score_low.numel()) > low_sample_n:
                        score_low_sample = torch.topk(global_score_low, k=low_sample_n, largest=False).values
                    else:
                        score_low_sample = global_score_low
                    pair_diff = score_high_sample.unsqueeze(1) - score_low_sample.unsqueeze(0)
                    pair_diff = pair_diff.reshape(-1)
                    pairwise_score_rank_loss = F.relu(float(param['score_margin']) - pair_diff).mean()
                    score_rank_loss = pairwise_score_rank_loss
                else:
                    pairwise_score_rank_loss = torch.zeros((), device=z1.device, dtype=z1.dtype)
                    score_rank_loss = pairwise_score_rank_loss
        else:
            pairwise_score_rank_loss = torch.zeros((), device=z1.device, dtype=z1.dtype)
            score_rank_loss = torch.zeros((), device=z1.device, dtype=z1.dtype)

        global_score_buffer.append(cur_scores.detach().cpu())
        global_label_buffer.append(cur_group_score.detach().cpu())
        if len(global_score_buffer) > 8:
            global_score_buffer.pop(0)
        if len(global_label_buffer) > 8:
            global_label_buffer.pop(0)
    else:
        if bool(rank_high_mask.any()) and bool(rank_low_mask.any()):
            use_hard_pair_mining = bool(param.get('use_hard_pair_mining', True))
            if use_hard_pair_mining:
                score_high_sample = score_high
                score_low_sample = score_low
                pair_diff = score_high_sample.unsqueeze(1) - score_low_sample.unsqueeze(0)
                pair_diff = pair_diff.reshape(-1)
                if pair_diff.numel() > 0:
                    hard_k = int(param.get('hard_pair_k', 1024))
                    hard_k = max(1, min(hard_k, int(pair_diff.numel())))
                    if pair_diff.numel() > 0 and hard_k > 0 and hard_k <= int(pair_diff.numel()):
                        pair_diff = torch.topk(pair_diff, k=hard_k, largest=False).values
                        pairwise_score_rank_loss = F.relu(float(param['score_margin']) - pair_diff).mean()
                        score_rank_loss = pairwise_score_rank_loss
                    else:
                        pairwise_score_rank_loss = torch.zeros((), device=z1.device, dtype=z1.dtype)
                        score_rank_loss = pairwise_score_rank_loss
                else:
                    pairwise_score_rank_loss = torch.zeros((), device=z1.device, dtype=z1.dtype)
                    score_rank_loss = pairwise_score_rank_loss
            else:
                sample_k = int(param.get('score_pair_sample_size', 512))
                sample_k = max(1, sample_k)
                high_sample_n = min(int(score_high.numel()), sample_k)
                low_sample_n = min(int(score_low.numel()), sample_k)
                if high_sample_n > 0 and low_sample_n > 0:
                    if int(score_high.numel()) > high_sample_n:
                        score_high_sample = torch.topk(score_high, k=high_sample_n, largest=True).values
                    else:
                        score_high_sample = score_high
                    if int(score_low.numel()) > low_sample_n:
                        score_low_sample = torch.topk(score_low, k=low_sample_n, largest=False).values
                    else:
                        score_low_sample = score_low
                    pair_diff = score_high_sample.unsqueeze(1) - score_low_sample.unsqueeze(0)
                    pair_diff = pair_diff.reshape(-1)
                    pairwise_score_rank_loss = F.relu(float(param['score_margin']) - pair_diff).mean()
                    score_rank_loss = pairwise_score_rank_loss
                else:
                    pairwise_score_rank_loss = torch.zeros((), device=z1.device, dtype=z1.dtype)
                    score_rank_loss = pairwise_score_rank_loss
        else:
            pairwise_score_rank_loss = torch.zeros((), device=z1.device, dtype=z1.dtype)
            score_rank_loss = torch.zeros((), device=z1.device, dtype=z1.dtype)
    score_low_reg = F.relu(score_low_mean - float(param['score_low_target'])) if bool(rank_low_mask.any()) else torch.zeros((), device=z1.device, dtype=z1.dtype)
    score_high_reg = F.relu(float(param['score_high_target']) - score_high_mean) if bool(rank_high_mask.any()) else torch.zeros((), device=z1.device, dtype=z1.dtype)
    score_loss = (
        score_rank_loss
        + float(param['score_low_reg_lambda']) * score_low_reg
        + float(param['score_high_reg_lambda']) * score_high_reg
    )
    loss = (
        float(param['low_pos_lambda']) * low_pos_loss
        + float(param['nsd_sep_lambda']) * high_sep_loss
        + float(param['aug_prior_lambda']) * prior_loss
        + float(param['score_loss_lambda']) * score_loss
    )

    loss.backward()
    optimizer.step()

    return {
        'loss': float(loss.item()),
        'low_pos_loss': float(low_pos_loss.item()),
        'high_sep_loss': float(high_sep_loss.item()),
        'prior_loss': float(prior_loss.item()),
        'score_loss': float(score_loss.item()),
        'pairwise_score_rank_loss': float(pairwise_score_rank_loss.item()),
        'score_high_mean': float(score_high_mean.item()),
        'score_low_mean': float(score_low_mean.item()),
    }


def get_score_and_label(eval_split='test'):
    model.eval()
    augmentor.eval()
    score_head.eval()
    prob_min = float(param['aug_prob_min'])
    prob_max = float(param['aug_prob_max'])
    _, val_mask, test_mask = split
    eval_mask_full = val_mask if eval_split == 'val' else test_mask
    dataset_name = str(args.dataset).lower()
    use_tsocial_chunked_eval = dataset_name == 'tsocial'
    device = next(model.parameters()).device

    with torch.no_grad():
        if not use_tsocial_chunked_eval:
            edge_eval_base = data.edge_index
            nsd_edge_weights_eval = nsd_edge_weights
            x_eval = data.x
            nsd_node_scores_eval = nsd_node_scores
            nsd_node_scores_norm_eval = nsd_node_norm
            node_gate_normal, node_gate_abnormal = augmentor.forward_node(x_eval, nsd_node_scores_eval)
            edge_keep_prob_normal, edge_keep_prob_abnormal = augmentor.forward_edge(
                edge_eval_base,
                nsd_edge_weights_eval,
                nsd_node_scores_eval,
            )

            node_gate_normal = node_gate_normal.clamp(min=prob_min, max=prob_max)
            node_gate_abnormal = node_gate_abnormal.clamp(min=prob_min, max=prob_max)
            edge_keep_prob_normal = edge_keep_prob_normal.clamp(min=prob_min, max=prob_max)
            edge_keep_prob_abnormal = edge_keep_prob_abnormal.clamp(min=prob_min, max=prob_max)

            x_eval_1 = x_eval * node_gate_normal
            x_eval_2 = x_eval * node_gate_abnormal
            edge_eval_1 = sample_edge_index_with_keep_prob(
                edge_eval_base,
                edge_keep_prob_normal,
                x_eval.size(0),
                edge_eval_base,
                deterministic=True,
                target_keep_ratio=None,
            )
            edge_eval_2 = sample_edge_index_with_keep_prob(
                edge_eval_base,
                edge_keep_prob_abnormal,
                x_eval.size(0),
                edge_eval_base,
                deterministic=True,
                target_keep_ratio=None,
            )

            z1 = model(x_eval_1, edge_eval_1)
            z2 = model(x_eval_2, edge_eval_2)
            score = torch.sigmoid(score_head(z1, z2, nsd_node_scores_norm_eval))
        else:
            eval_chunk_size = int(resolve_eval_sample_size(args, data.num_nodes))
            eval_chunk_size = max(1, min(eval_chunk_size, int(data.num_nodes)))
            full_score = torch.zeros(data.num_nodes, dtype=torch.float32)
            all_node_idx = torch.arange(data.num_nodes)

            for start in range(0, int(data.num_nodes), eval_chunk_size):
                end = min(start + eval_chunk_size, int(data.num_nodes))
                node_idx = all_node_idx[start:end]
                edge_eval_base, _ = subgraph(
                    node_idx,
                    data.edge_index,
                    relabel_nodes=True,
                    num_nodes=data.num_nodes,
                )
                x_eval = data.x[node_idx]
                x_eval = x_eval.to(device, non_blocking=True)
                edge_eval_base = edge_eval_base.to(device, non_blocking=True)
                (
                    nsd_node_scores_eval,
                    nsd_edge_weights_eval,
                    nsd_node_scores_norm_eval,
                    _,
                    _,
                    _,
                    _,
                ) = compute_nsd_targets_from_subgraph(
                    edge_eval_base,
                    x_eval,
                    hop=param['nsd_hop'],
                    use_hop=param['nsd_use_hop'],
                )

                node_gate_normal, node_gate_abnormal = augmentor.forward_node(x_eval, nsd_node_scores_eval)
                edge_keep_prob_normal, edge_keep_prob_abnormal = augmentor.forward_edge(
                    edge_eval_base,
                    nsd_edge_weights_eval,
                    nsd_node_scores_eval,
                )

                node_gate_normal = node_gate_normal.clamp(min=prob_min, max=prob_max)
                node_gate_abnormal = node_gate_abnormal.clamp(min=prob_min, max=prob_max)
                edge_keep_prob_normal = edge_keep_prob_normal.clamp(min=prob_min, max=prob_max)
                edge_keep_prob_abnormal = edge_keep_prob_abnormal.clamp(min=prob_min, max=prob_max)

                x_eval_1 = x_eval * node_gate_normal
                x_eval_2 = x_eval * node_gate_abnormal
                edge_eval_1 = sample_edge_index_with_keep_prob(
                    edge_eval_base,
                    edge_keep_prob_normal,
                    x_eval.size(0),
                    edge_eval_base,
                    deterministic=True,
                    target_keep_ratio=None,
                )
                edge_eval_2 = sample_edge_index_with_keep_prob(
                    edge_eval_base,
                    edge_keep_prob_abnormal,
                    x_eval.size(0),
                    edge_eval_base,
                    deterministic=True,
                    target_keep_ratio=None,
                )

                z1 = model(x_eval_1, edge_eval_1)
                z2 = model(x_eval_2, edge_eval_2)
                score_chunk = torch.sigmoid(score_head(z1, z2, nsd_node_scores_norm_eval))
                full_score[node_idx] = score_chunk.detach().cpu().view(-1)
            score = full_score
    score = torch.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0)

    eval_mask = eval_mask_full
    y_eval = data.y
    return score, y_eval, eval_mask


def test(eval_split='test', threshold=None):
    score, y_eval, eval_mask = get_score_and_label(eval_split=eval_split)
    return eval_auc_ap_f1_from_score(score, y_eval, eval_mask, threshold=threshold)


def set_random_seed(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def load_or_create_fixed_split(data_obj, args_obj, out_dir, legacy_out_dirs=None, legacy_split_files=None):
    legacy_out_dirs = [] if legacy_out_dirs is None else list(legacy_out_dirs)
    legacy_split_files = [] if legacy_split_files is None else list(legacy_split_files)
    splits_dir = os.path.join(out_dir, 'splits')
    os.makedirs(splits_dir, exist_ok=True)
    fixed_split_file = os.path.join(splits_dir, f'{args_obj.dataset}_fixed_split.pt')

    legacy_split_files = legacy_split_files + [
        os.path.join(legacy_dir, 'splits', f'{args_obj.dataset}_fixed_split.pt') for legacy_dir in legacy_out_dirs
    ]

    if args_obj.load_split:
        split_obj = torch.load(args_obj.load_split, map_location='cpu')
        torch.save(split_obj, fixed_split_file)
    elif os.path.exists(fixed_split_file):
        split_obj = torch.load(fixed_split_file, map_location='cpu')
    else:
        legacy_hit = next((p for p in legacy_split_files if os.path.exists(p)), None)
        if legacy_hit is not None:
            split_obj = torch.load(legacy_hit, map_location='cpu')
            torch.save(split_obj, fixed_split_file)
        else:
            split_obj = generate_split(data_obj.num_nodes, train_ratio=0.1, val_ratio=0.1)
            torch.save(split_obj, fixed_split_file)

    if args_obj.save_split:
        torch.save(split_obj, args_obj.save_split)

    return split_obj, fixed_split_file


def run_once(seed, args_obj, param_obj, dataset_obj, data_cpu, split_obj, out_dir, run_tag):
    global args, param, data, split, model, augmentor, score_head, optimizer
    global nsd_node_scores, nsd_edge_weights, nsd_node_norm, nsd_node_target_normal, nsd_node_target_abnormal
    global nsd_edge_target_normal, nsd_edge_target_abnormal
    global global_score_buffer, global_label_buffer

    args = args_obj
    param = param_obj
    set_random_seed(seed)
    global_score_buffer = []
    global_label_buffer = []

    device = torch.device(args.device)
    if str(args.dataset).lower() == 'tsocial':
        data = data_cpu
    else:
        data = data_cpu.to(device)
    split = split_obj
    train_mask, val_mask, test_mask = split

    in_channels = data.num_features

    encoder = Encoder(
        in_channels,
        param['num_hidden'],
        get_activation(param['activation']),
        base_model=get_base_model(param['base_model']),
        k=param['num_layers']
    ).to(device)

    model = GRACE(
        encoder,
        param['num_hidden'],
        param['num_proj_hidden'],
        param['tau']
    ).to(device)
    augmentor = NSDPriorGuidedAugmentor(
        in_channels=in_channels,
        hidden_dim=int(param['aug_hidden_dim']),
    ).to(device)
    score_head = NSDAnomalyScoreHead(
        hidden_dim=param['num_hidden'],
        score_hidden_dim=int(param['score_head_hidden_dim']),
    ).to(device)

    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(augmentor.parameters()) + list(score_head.parameters()),
        lr=param['learning_rate'],
        weight_decay=param['weight_decay']
    )

    if str(args.dataset).lower() == 'tsocial':
        nsd_node_scores = None
        nsd_edge_weights = None
        nsd_node_norm = None
        nsd_node_target_normal = None
        nsd_node_target_abnormal = None
        nsd_edge_target_normal = None
        nsd_edge_target_abnormal = None
    else:
        nsd_node_scores = compute_nsd_scores(
            data.edge_index,
            data.x,
            hop=param['nsd_hop'],
            use_hop=param['nsd_use_hop']
        ).to(device)
        nsd_edge_weights = compute_nsd_edge_weights(
            data.edge_index,
            data.x,
            hop=param['nsd_hop'],
            use_hop=param['nsd_use_hop'],
            edge_aggr='sum'
        ).to(device)
        nsd_node_norm = (nsd_node_scores - nsd_node_scores.min()) / (nsd_node_scores.max() - nsd_node_scores.min() + 1e-12)
        nsd_edge_norm = (nsd_edge_weights - nsd_edge_weights.min()) / (nsd_edge_weights.max() - nsd_edge_weights.min() + 1e-12)
        nsd_node_target_normal = 1.0 - nsd_node_norm
        nsd_node_target_abnormal = nsd_node_norm
        nsd_edge_target_normal = 1.0 - nsd_edge_norm
        nsd_edge_target_abnormal = nsd_edge_norm

    print(f"Run seed={seed} | Split sizes | train={int(train_mask.sum())}, val={int(val_mask.sum())}, test={int(test_mask.sum())}")
    default_sample_size = resolve_train_sample_size(args, data.num_nodes)
    print(f"Run seed={seed} | Contrastive loss batch size: {resolve_cl_batch_size(args, sample_size=default_sample_size)}")
    print(f"Run seed={seed} | Train node sample size: {default_sample_size} / {data.num_nodes}")
    print(
        f"Run seed={seed} | Key hyperparams | lr={param['learning_rate']}, "
        f"low_pos_lambda={param['low_pos_lambda']}, "
        f"score_loss_lambda={param['score_loss_lambda']}, "
        f"score_margin={param['score_margin']}, "
        f"nsd_sep_margin={param['nsd_sep_margin']}, "
        f"nsd_sep_lambda={param['nsd_sep_lambda']}, "
        f"nsd_high_quantile={param['nsd_high_quantile']},"
        f"rank_group_source={param.get('rank_group_source', 'score')}, "
        f"use_hard_pair_mining={param.get('use_hard_pair_mining', True)}, "
        f"base_model={param['base_model']}"
    )
    if str(args.dataset).lower() == 'tsocial':
        tsocial_thr = param.get('tsocial_high_score_threshold', None)
        if tsocial_thr is not None:
            print(f"Tsocial high-score threshold mode: fixed({float(tsocial_thr):.4f})")
        else:
            print("Tsocial high-score threshold mode: mean")
        print(f"Tsocial high-sep enabled: {not bool(param.get('tsocial_disable_high_sep', True))}")

    results_file = os.path.join(out_dir, f"results_{args.dataset}_seed{seed}_{run_tag}.csv")
    best_model_file = os.path.join(out_dir, f"best_model_{args.dataset}_seed{seed}_{run_tag}.pt")
    seed_summary_file = os.path.join(out_dir, f"summary_{args.dataset}_seed{seed}_{run_tag}.csv")

    log = args.verbose.split(',')
    eval_interval = max(1, int(args.eval_interval))
    early_stop_patience = max(0, int(args.early_stop_patience))
    no_improve_evals = 0

    val_results = []
    best_val_ap = float('-inf')
    best_val_metrics = None
    best_val_epoch = None

    for epoch in range(1, param['num_epochs'] + 1):
        train_out = train(epoch)
        loss = train_out['loss']
        if 'train' in log:
            print(f'(T) | Seed={seed}, Epoch={epoch:03d}, loss={loss:.4f}')

        if epoch % eval_interval == 0:
            metrics = test(eval_split='val')
            auc = metrics['auc']
            ap = metrics['ap']
            f1 = metrics['f1']

            val_results.append((epoch, auc, ap, f1))

            if ap > best_val_ap:
                best_val_ap = ap
                best_val_metrics = metrics
                best_val_epoch = epoch
                no_improve_evals = 0
                torch.save(
                    {
                        'model_state_dict': model.state_dict(),
                        'augmentor_state_dict': augmentor.state_dict(),
                        'score_head_state_dict': score_head.state_dict(),
                    },
                    best_model_file
                )
                print(f"Best Val(AP-selected) | Seed={seed}, Epoch={epoch:04d}, AUC={auc:.4f}, AP={ap:.4f}, F1={f1:.4f}")
            else:
                no_improve_evals += 1

            if 'eval' in log:
                print(f"(E) | Seed={seed}, Epoch={epoch:04d}, VAL AUC={auc:.4f}, VAL AP={ap:.4f}, VAL F1={f1:.4f}")
                print(
                    f"(L) | low_pos={train_out['low_pos_loss']:.4f}, high_sep={train_out['high_sep_loss']:.4f}, "
                    f"prior={train_out['prior_loss']:.4f}, score={train_out['score_loss']:.4f}, "
                    f"pairwise_rank={train_out['pairwise_score_rank_loss']:.4f}, "
                    f"score_high_mean={train_out['score_high_mean']:.4f}, score_low_mean={train_out['score_low_mean']:.4f}"
                )

            if early_stop_patience > 0 and no_improve_evals >= early_stop_patience:
                if 'eval' in log or 'final' in log:
                    print(f"Early Stop | Seed={seed}, Epoch={epoch:04d}, patience={early_stop_patience}")
                break

    if best_val_epoch is None:
        metrics = test(eval_split='val')
        auc = metrics['auc']
        ap = metrics['ap']
        f1 = metrics['f1']
        best_val_ap = ap
        best_val_metrics = metrics
        best_val_epoch = epoch
        val_results.append((best_val_epoch, auc, ap, f1))
        torch.save(
            {
                'model_state_dict': model.state_dict(),
                'augmentor_state_dict': augmentor.state_dict(),
                'score_head_state_dict': score_head.state_dict(),
            },
            best_model_file
        )

    checkpoint = torch.load(best_model_file, map_location=device)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        if 'augmentor_state_dict' in checkpoint:
            augmentor.load_state_dict(checkpoint['augmentor_state_dict'])
        if 'score_head_state_dict' in checkpoint:
            score_head.load_state_dict(checkpoint['score_head_state_dict'])
    else:
        model.load_state_dict(checkpoint)

    val_score, val_y, val_mask = get_score_and_label(eval_split='val')
    best_thr, best_val_f1 = find_best_f1_threshold(val_score, val_y, val_mask)
    test_score, test_y, test_mask = get_score_and_label(eval_split='test')
    final_test_metrics = eval_auc_ap_f1_from_score(test_score, test_y, test_mask, threshold=best_thr)
    test_score_np = test_score.detach().cpu().numpy()
    test_mask_np = test_mask.detach().cpu().numpy()
    test_label_np = test_y.detach().cpu().numpy()
    test_score_eval = test_score_np[test_mask_np]
    test_label_eval = test_label_np[test_mask_np].astype(np.int64)

    if 'final' in log:
        print(
            f"Best Val | Seed={seed}, Epoch={best_val_epoch:04d}, "
            f"AUC={best_val_metrics['auc']:.4f}, AP={best_val_metrics['ap']:.4f}, F1={best_val_metrics['f1']:.4f}"
        )
        print(f"Best Threshold From Val | Seed={seed}, threshold={best_thr:.6f}, val_f1={best_val_f1:.4f}")
        print(
            f"Final Test | Seed={seed}, AUC={final_test_metrics['auc']:.4f}, "
            f"AP={final_test_metrics['ap']:.4f}, F1={final_test_metrics['f1']:.4f}"
        )

    with open(results_file, 'w') as f:
        f.write('val_epoch,auc,ap,f1\n')
        for r in val_results:
            f.write(f'{r[0]},{r[1]},{r[2]},{r[3]}\n')
        f.write('\n')
        f.write('summary,key,value\n')
        f.write(f'best_val,best_val_epoch,{best_val_epoch}\n')
        f.write(f'best_val,best_val_auc,{best_val_metrics["auc"]}\n')
        f.write(f'best_val,best_val_ap,{best_val_metrics["ap"]}\n')
        f.write(f'best_val,best_val_f1,{best_val_metrics["f1"]}\n')
        f.write(f'final_test,final_test_threshold,{best_thr}\n')
        f.write(f'final_test,final_test_auc,{final_test_metrics["auc"]}\n')
        f.write(f'final_test,final_test_ap,{final_test_metrics["ap"]}\n')
        f.write(f'final_test,final_test_f1,{final_test_metrics["f1"]}\n')

    with open(seed_summary_file, 'w') as f:
        f.write('dataset,seed,best_val_epoch,best_val_auc,best_val_ap,best_val_f1,final_test_threshold,final_test_auc,final_test_ap,final_test_f1\n')
        f.write(
            f"{args.dataset},{seed},{best_val_epoch},{best_val_metrics['auc']},{best_val_metrics['ap']},{best_val_metrics['f1']},"
            f"{best_thr},{final_test_metrics['auc']},{final_test_metrics['ap']},{final_test_metrics['f1']}\n"
        )

    return {
        'dataset': args.dataset,
        'seed': seed,
        'best_val_epoch': best_val_epoch,
        'best_val_auc': float(best_val_metrics['auc']),
        'best_val_ap': float(best_val_metrics['ap']),
        'best_val_f1': float(best_val_metrics['f1']),
        'final_test_threshold': float(best_thr),
        'final_test_auc': float(final_test_metrics['auc']),
        'final_test_ap': float(final_test_metrics['ap']),
        'final_test_f1': float(final_test_metrics['f1']),
        'results_file': results_file,
        'best_model_file': best_model_file,
        'seed_summary_file': seed_summary_file,
        'score': test_score_eval,
        'label': test_label_eval,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', type=str, default='cuda:1')
    parser.add_argument('--dataset', type=str, default='tfinance')
    parser.add_argument('--param', type=str, default='local:tfinance.json')
    parser.add_argument('--verbose', type=str, default='train,eval,final')
    parser.add_argument('--save_split', type=str, nargs='?')
    parser.add_argument('--load_split', type=str, nargs='?')
    parser.add_argument('--cl_batch_size', type=int, default=None)
    parser.add_argument('--train_node_sample_ratio', type=float, default=None)
    parser.add_argument('--train_node_sample_size', type=int, default=None)
    parser.add_argument('--eval_interval', type=int, default=20)
    parser.add_argument('--early_stop_patience', type=int, default=5)
    parser.add_argument('--drop_scheme', type=str, default='isp')
    parser.add_argument('--nsd_hop', '--isp_hop', dest='nsd_hop', type=int, default=5)
    parser.add_argument('--nsd_use_hop', '--isp_use_hop', dest='nsd_use_hop', type=str, default='last')
    args = parser.parse_args()

    default_param = {
        'learning_rate': 0.001,
        'num_hidden': 256,
        'num_proj_hidden': 32,
        'activation': 'prelu',
        'base_model': 'GCNConv',
        'num_layers': 2,
        'drop_edge_rate_1': 0.3,
        'drop_edge_rate_2': 0.4,
        'drop_feature_rate_1': 0.0,
        'drop_feature_rate_2': 0.0,
        'tau': 0.4,
        'num_epochs': 1000,
        'weight_decay': 1e-5,
        'drop_scheme': 'isp',
        'nsd_hop': 5,
        'nsd_use_hop': 'last',
        'isp_gamma': 2.0,
        'isp_pos_align_min': 0.2,
        'isp_pos_align_max': 1.0,
        'nsd_sep_lambda': 0.1,
        'nsd_sep_margin': 0.0,
        'nsd_high_quantile': 0.8,
        'aug_prior_lambda': 2,
        'aug_hidden_dim': 64,
        'aug_warmup_epochs': 100,
        'aug_prob_min': 0.05,
        'aug_prob_max': 0.95,
        'score_head_hidden_dim': 64,
        'score_loss_lambda': 0.6,
        'score_margin': 0.2,
        'score_pair_sample_size': 512,
        'hard_pair_k': 256,
        'rank_group_source': 'score',
        'use_hard_pair_mining': True,
        'score_low_reg_lambda': 0.2,
        'score_low_target': 0.2,
        'score_high_target': 0.8,
        'score_high_reg_lambda': 0.1,
        'low_pos_lambda': 0.05,
        'tsocial_score_quantile': 0.7,
        'tsocial_high_score_threshold': 0.8,
        'tsocial_disable_high_sep': True,
    }

    sp = SimpleParam(default=default_param)
    param = sp(source=args.param, preprocess='nni')
    param = _sync_legacy_param_keys(param)
    param['drop_scheme'] = args.drop_scheme
    param['nsd_hop'] = args.nsd_hop
    param['nsd_use_hop'] = args.nsd_use_hop
    param = _sync_legacy_param_keys(param)

    if str(param['drop_scheme']).lower() not in ('isp', 'nsd'):
        raise ValueError("train_nsd_acl.py only supports --drop_scheme isp/nsd (alias)")

    repo_root = osp.dirname(osp.abspath(__file__))
    dataset_root = osp.join(repo_root, 'datasets', args.dataset)
    print(f"path: {dataset_root}")
    dataset = get_dataset(dataset_root, args.dataset)

    out_dir = os.path.join(repo_root, 'runs', 'nsd_acl', str(args.dataset))
    os.makedirs(out_dir, exist_ok=True)

    data_cpu = dataset[0]
    legacy_split_files = [
        os.path.join(repo_root, 'splits', f'{args.dataset}_fixed_split.pt'),
    ]
    split, fixed_split_file = load_or_create_fixed_split(data_cpu, args, out_dir, legacy_split_files=legacy_split_files)
    print(f"Using fixed split file: {fixed_split_file}")

    fixed_seeds = [int(x) for x in param.get('fixed_seeds', [5, 10, 15])]
    run_tag = datetime.now().strftime('%m%d_%H%M%S')
    run_summaries = []
    all_scores = []
    ref_label = None

    for seed in fixed_seeds:
        try:
            run_summary = run_once(seed, args, param, dataset, data_cpu, split, out_dir, run_tag)
            score = run_summary['score']
            label = run_summary['label']
            if ref_label is None:
                ref_label = label
            else:
                assert np.array_equal(ref_label, label), f"Label order mismatch across seeds: seed={seed}"
            all_scores.append(score)
            run_summaries.append(run_summary)
        except Exception as e:
            print(f"Run failed | dataset={args.dataset}, seed={seed}, error={repr(e)}")

    if len(run_summaries) == 0:
        raise RuntimeError(f"All runs failed for dataset={args.dataset}, seeds={fixed_seeds}")
    successful_seeds = [x['seed'] for x in run_summaries]

    auc_values = np.array([x['final_test_auc'] for x in run_summaries], dtype=np.float64)
    ap_values = np.array([x['final_test_ap'] for x in run_summaries], dtype=np.float64)
    f1_values = np.array([x['final_test_f1'] for x in run_summaries], dtype=np.float64)
    auc_mean = float(np.mean(auc_values))
    ap_mean = float(np.mean(ap_values))
    f1_mean = float(np.mean(f1_values))
    if len(run_summaries) >= 2:
        auc_std = float(np.std(auc_values, ddof=1))
        ap_std = float(np.std(ap_values, ddof=1))
        f1_std = float(np.std(f1_values, ddof=1))
    else:
        auc_std = 0.0
        ap_std = 0.0
        f1_std = 0.0

    eval_auc_mean = float('nan')
    eval_auc_std = float('nan')
    eval_ap_mean = float('nan')
    eval_ap_std = float('nan')
    ensemble_auc = float('nan')
    ensemble_ap = float('nan')
    weighted_ensemble_auc = float('nan')
    weighted_ensemble_ap = float('nan')
    if len(all_scores) > 0 and ref_label is not None:
        score_stack = np.stack(all_scores, axis=0)
        auc_list = []
        ap_list = []
        for i in range(len(all_scores)):
            auc = roc_auc_score(ref_label, all_scores[i])
            ap = average_precision_score(ref_label, all_scores[i])
            auc_list.append(auc)
            ap_list.append(ap)
        auc_arr = np.array(auc_list, dtype=np.float64)
        ap_arr = np.array(ap_list, dtype=np.float64)
        eval_auc_mean = float(np.mean(auc_arr))
        eval_ap_mean = float(np.mean(ap_arr))
        if len(auc_arr) >= 2:
            eval_auc_std = float(np.std(auc_arr, ddof=1))
            eval_ap_std = float(np.std(ap_arr, ddof=1))
        else:
            eval_auc_std = 0.0
            eval_ap_std = 0.0

        ensemble_score = np.mean(score_stack, axis=0)
        ensemble_auc = roc_auc_score(ref_label, ensemble_score)
        ensemble_ap = average_precision_score(ref_label, ensemble_score)

        val_ap_values = np.array([x['best_val_ap'] for x in run_summaries], dtype=np.float64)
        weights = val_ap_values / (val_ap_values.sum() + 1e-12)
        weighted_ensemble_score = np.sum(weights[:, None] * score_stack, axis=0)
        weighted_ensemble_auc = roc_auc_score(ref_label, weighted_ensemble_score)
        weighted_ensemble_ap = average_precision_score(ref_label, weighted_ensemble_score)

    summary5_file = os.path.join(out_dir, f"summary5_{args.dataset}_{run_tag}.csv")
    with open(summary5_file, 'w') as f:
        f.write('dataset,runs,seeds,auc_mean,auc_std,ap_mean,ap_std,f1_mean,f1_std,auc_mean_std,ap_mean_std,f1_mean_std\n')
        f.write(
            f"{args.dataset},{len(run_summaries)},\"{successful_seeds}\",{auc_mean},{auc_std},{ap_mean},{ap_std},{f1_mean},{f1_std},"
            f"\"{auc_mean:.4f}±{auc_std:.4f}\",\"{ap_mean:.4f}±{ap_std:.4f}\",\"{f1_mean:.4f}±{f1_std:.4f}\"\n"
        )
        f.write(f'eval_score_mean_std,auc,{eval_auc_mean:.6f}±{eval_auc_std:.6f}\n')
        f.write(f'eval_score_mean_std,ap,{eval_ap_mean:.6f}±{eval_ap_std:.6f}\n')
        f.write(f'ensemble,auc,{ensemble_auc}\n')
        f.write(f'ensemble,ap,{ensemble_ap}\n')

    print(
        f"Summary({len(run_summaries)} seeds) | dataset={args.dataset}, seeds={successful_seeds}, "
        f"AUC={auc_mean:.4f}±{auc_std:.4f}, AP={ap_mean:.4f}±{ap_std:.4f}, F1={f1_mean:.4f}±{f1_std:.4f}"
    )
    print(f"Eval Score Mean±Std (seeds={successful_seeds}) | AUC={eval_auc_mean:.4f}±{eval_auc_std:.4f}, AP={eval_ap_mean:.4f}±{eval_ap_std:.4f}")
    print(f"Ensemble (seeds={successful_seeds}) | AUC={ensemble_auc:.4f}, AP={ensemble_ap:.4f}")
    print(f"Weighted Ensemble (seeds={successful_seeds}) | AUC={weighted_ensemble_auc:.4f}, AP={weighted_ensemble_ap:.4f}")
    print(f"Summary file saved to: {summary5_file}")
