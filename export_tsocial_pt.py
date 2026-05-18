import argparse

import dgl
import torch
from torch_geometric.data import Data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, type=str)
    parser.add_argument('--output', required=True, type=str)
    args = parser.parse_args()

    graphs, _ = dgl.load_graphs(args.input)
    g = graphs[0]
    edge_index = torch.stack(g.edges(), dim=0).long()
    x = g.ndata['feature'].float()
    y = g.ndata['label']
    if y.dim() == 2 and y.size(1) == 2:
        y = y.argmax(dim=1)
    y = y.long()
    data = Data(x=x, edge_index=edge_index, y=y)
    torch.save({'x': data.x, 'edge_index': data.edge_index, 'y': data.y}, args.output)
    print(f'saved: {args.output}')
    print(f'x: {tuple(data.x.shape)} edge_index: {tuple(data.edge_index.shape)} y: {tuple(data.y.shape)}')


if __name__ == '__main__':
    main()
