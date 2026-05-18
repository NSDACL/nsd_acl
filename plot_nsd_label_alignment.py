import argparse
import os

import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, roc_auc_score

from pGRACE.dataset import get_dataset
from pGRACE.functional import compute_nsd_scores


def normalize_score(score):
    return (score - score.min()) / (score.max() - score.min() + 1e-12)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--data_root", type=str, default="./datasets")
    parser.add_argument("--nsd_hop", "--isp_hop", dest="nsd_hop", type=int, default=5)
    parser.add_argument("--nsd_use_hop", "--isp_use_hop", dest="nsd_use_hop", type=str, default="last")
    parser.add_argument("--out_dir", type=str, default="./nsd_label_alignment")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    path = os.path.join(args.data_root, args.dataset)
    dataset = get_dataset(path, args.dataset)
    data = dataset[0].to(args.device)

    y = data.y.view(-1).long()
    assert set(torch.unique(y).detach().cpu().tolist()).issubset({0, 1}), "This script assumes binary labels: 0=normal, 1=abnormal."

    nsd = compute_nsd_scores(
        data.edge_index,
        data.x,
        hop=args.nsd_hop,
        use_hop=args.nsd_use_hop,
    )

    nsd = normalize_score(nsd).detach().cpu().numpy()
    y_np = y.detach().cpu().numpy()

    normal_scores = nsd[y_np == 0]
    abnormal_scores = nsd[y_np == 1]

    auc = roc_auc_score(y_np, nsd)
    ap = average_precision_score(y_np, nsd)

    print(f"[{args.dataset}] NSD-label alignment")
    print(f"AUC = {auc:.4f}")
    print(f"AP  = {ap:.4f}")
    print(f"normal mean   = {normal_scores.mean():.4f}")
    print(f"abnormal mean = {abnormal_scores.mean():.4f}")

    plt.figure(figsize=(8, 5))
    plt.hist(normal_scores, bins=80, alpha=0.55, density=True, label="Normal nodes")
    plt.hist(abnormal_scores, bins=80, alpha=0.55, density=True, label="Abnormal nodes")

    plt.xlabel("Normalized NSD score")
    plt.ylabel("Density")
    plt.title(f"NSD Score Distribution on {args.dataset}\nAUC={auc:.4f}, AP={ap:.4f}")
    plt.legend()
    plt.tight_layout()

    save_path = os.path.join(args.out_dir, f"{args.dataset}_nsd_label_alignment.png")
    plt.savefig(save_path, dpi=300)
    print(f"Saved figure to: {save_path}")


if __name__ == "__main__":
    main()
