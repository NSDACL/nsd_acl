import argparse
import os
import os.path as osp

import torch

from pGRACE.dataset import get_dataset
from pGRACE.functional import compute_nsd_scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="Tsocial")
    parser.add_argument("--data_root", type=str, default="./datasets/Tsocial")
    parser.add_argument("--out", type=str, default="./cache/tsocial_global_nsd.pt")
    parser.add_argument("--hop", type=int, default=5)
    parser.add_argument("--use_hop", type=str, default="last", choices=["last", "mean"])
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    os.makedirs(osp.dirname(args.out), exist_ok=True)

    print(f"[Load] dataset={args.dataset}")
    dataset = get_dataset(args.data_root, args.dataset)
    data = dataset[0]

    data.x = data.x.float().to(args.device)
    data.edge_index = data.edge_index.to(args.device)

    print(f"[Data] nodes={data.num_nodes}, edges={data.edge_index.size(1)}, feat_dim={data.x.size(1)}")
    print(f"[Compute] global NSD | hop={args.hop}, use_hop={args.use_hop}, device={args.device}")

    with torch.no_grad():
        nsd = compute_nsd_scores(
            data.edge_index,
            data.x,
            hop=args.hop,
            use_hop=args.use_hop,
        ).detach().cpu().float()

    nsd_norm = (nsd - nsd.min()) / (nsd.max() - nsd.min() + 1e-12)

    payload = {
        "dataset": args.dataset,
        "num_nodes": int(data.num_nodes),
        "hop": int(args.hop),
        "use_hop": args.use_hop,
        "nsd": nsd,
        "nsd_norm": nsd_norm,
        "node_target_normal": 1.0 - nsd_norm,
        "node_target_abnormal": nsd_norm,
    }

    torch.save(payload, args.out)

    print(f"[Save] {args.out}")
    print(
        f"[Stats] nsd min={nsd.min().item():.6f}, "
        f"max={nsd.max().item():.6f}, "
        f"mean={nsd.mean().item():.6f}"
    )


if __name__ == "__main__":
    main()
    
