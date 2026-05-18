import argparse
import os
import numpy as np
import torch

from sklearn.metrics import roc_auc_score, average_precision_score

from pGRACE.dataset import get_dataset
from pGRACE.functional import smoothgnn_isp_scores


def normalize_score(score: torch.Tensor) -> torch.Tensor:
    return (score - score.min()) / (score.max() - score.min() + 1e-12)


@torch.no_grad()
def evaluate_dataset(dataset_name, data_root, device, isp_hop=5, isp_use_hop="last"):
    path = os.path.join(data_root, dataset_name)
    dataset = get_dataset(path, dataset_name)
    data = dataset[0].to(device)

    y = data.y.view(-1).long()
    unique_labels = torch.unique(y).detach().cpu().tolist()
    if not set(unique_labels).issubset({0, 1}):
        raise ValueError(f"{dataset_name}: labels must be binary 0/1, got {unique_labels}")

    # Original NSD.
    nsd = smoothgnn_isp_scores(
        data.edge_index,
        data.x,
        hop=isp_hop,
        use_hop=isp_use_hop,
    )
    nsd = normalize_score(nsd)

    # ===== flipped prior =====
    flipped = 1.0 - nsd

    y_np = y.detach().cpu().numpy().astype(np.int64)
    score_np = flipped.detach().cpu().numpy()

    if len(np.unique(y_np)) < 2:
        return {
            "dataset": dataset_name,
            "auc": np.nan,
            "ap": np.nan,
            "normal_mean": np.nan,
            "abnormal_mean": np.nan,
            "gap": np.nan,
        }

    auc = roc_auc_score(y_np, score_np)
    ap = average_precision_score(y_np, score_np)

    normal_mean = float(score_np[y_np == 0].mean())
    abnormal_mean = float(score_np[y_np == 1].mean())
    gap = abnormal_mean - normal_mean

    return {
        "dataset": dataset_name,
        "auc": float(auc),
        "ap": float(ap),
        "normal_mean": normal_mean,
        "abnormal_mean": abnormal_mean,
        "gap": gap,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--data_root", type=str, default="./datasets")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--isp_hop", type=int, default=5)
    parser.add_argument("--isp_use_hop", type=str, default="last")
    parser.add_argument("--out_csv", type=str, default="flipped_prior.csv")
    args = parser.parse_args()

    device = torch.device(args.device)

    rows = []
    for dataset_name in args.datasets:
        print(f"Evaluating FLIPPED prior on {dataset_name}...")
        result = evaluate_dataset(
            dataset_name=dataset_name,
            data_root=args.data_root,
            device=device,
            isp_hop=args.isp_hop,
            isp_use_hop=args.isp_use_hop,
        )
        rows.append(result)
        print(
            f"{result['dataset']} | "
            f"AUC={result['auc']:.4f}, "
            f"AP={result['ap']:.4f}, "
            f"normal_mean={result['normal_mean']:.4f}, "
            f"abnormal_mean={result['abnormal_mean']:.4f}, "
            f"gap={result['gap']:.4f}"
        )

    with open(args.out_csv, "w") as f:
        f.write("dataset,auc,ap,normal_mean,abnormal_mean,gap\n")
        for r in rows:
            f.write(
                f"{r['dataset']},"
                f"{r['auc']},"
                f"{r['ap']},"
                f"{r['normal_mean']},"
                f"{r['abnormal_mean']},"
                f"{r['gap']}\n"
            )

    print(f"Saved to {args.out_csv}")


if __name__ == "__main__":
    main()

# nohup python analyze_flipped_prior.py --datasets tfinance DGraphFin Elliptic Reddit Amazon Yelp Questions Tolokers Tsocial --device cuda:5 --out_csv flipped_prior.csv > ./NSD_prior/flipped_prior.log 2>&1 &
