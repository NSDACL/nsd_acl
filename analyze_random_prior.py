import argparse
import os
import numpy as np
import torch

from sklearn.metrics import roc_auc_score, average_precision_score

from pGRACE.dataset import get_dataset


@torch.no_grad()
def evaluate_dataset(dataset_name, data_root, device):
    path = os.path.join(data_root, dataset_name)
    dataset = get_dataset(path, dataset_name)
    data = dataset[0].to(device)

    y = data.y.view(-1).long()
    unique_labels = torch.unique(y).detach().cpu().tolist()
    if not set(unique_labels).issubset({0, 1}):
        raise ValueError(f"{dataset_name}: labels must be binary 0/1, got {unique_labels}")

    # Random prior baseline.
    random_score = torch.rand(data.num_nodes, device=device)

    y_np = y.detach().cpu().numpy().astype(np.int64)
    score_np = random_score.detach().cpu().numpy()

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
    parser.add_argument("--out_csv", type=str, default="random_prior.csv")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    # Fix randomness for reproducibility.
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(args.device)

    rows = []
    for dataset_name in args.datasets:
        print(f"Evaluating RANDOM prior on {dataset_name}...")
        result = evaluate_dataset(
            dataset_name=dataset_name,
            data_root=args.data_root,
            device=device,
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
