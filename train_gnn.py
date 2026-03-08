import argparse
import os

import torch
import torch.nn.functional as F

from torch_geometric.datasets import Planetoid
import torch_geometric.transforms as T
from torch_geometric.nn import GCNConv

from logger import Logger


class GCN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers,
                 dropout):
        super(GCN, self).__init__()

        self.convs = torch.nn.ModuleList()
        self.convs.append(GCNConv(in_channels, hidden_channels, cached=True))
        for _ in range(num_layers - 2):
            self.convs.append(
                GCNConv(hidden_channels, hidden_channels, cached=True))
        self.convs.append(GCNConv(hidden_channels, out_channels, cached=True))

        self.dropout = dropout

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()

    def forward(self, x, edge_index):
        for conv in self.convs[:-1]:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.convs[-1](x, edge_index)
        return x.log_softmax(dim=-1)


def train(model, data, train_idx, optimizer):
    model.train()

    optimizer.zero_grad()
    out = model(data.x, data.edge_index)[train_idx]
    loss = F.nll_loss(out, data.y[train_idx])
    loss.backward()
    optimizer.step()

    return loss.item()


@torch.no_grad()
def test(model, data, split_idx):
    model.eval()

    out = model(data.x, data.edge_index)
    y_pred = out.argmax(dim=-1)

    train_acc = (y_pred[split_idx['train']] == data.y[split_idx['train']]).float().mean().item()
    valid_acc = (y_pred[split_idx['valid']] == data.y[split_idx['valid']]).float().mean().item()
    test_acc = (y_pred[split_idx['test']] == data.y[split_idx['test']]).float().mean().item()

    return train_acc, valid_acc, test_acc


def save_path(args, run, base_dir="models"):
    os.makedirs(base_dir, exist_ok=True)
    model = "gcn"

    while True:
        name = f"{model}_l{args.num_layers}_h{args.hidden_channels}_dr{args.dropout}_lr{args.lr}_wd{args.weight_decay}_e{args.epochs}_r{run}.pt"
        path = os.path.join(base_dir, name)
        if not os.path.exists(path):
            return path
        run += 1


def main():
    parser = argparse.ArgumentParser(description='Cora (GCN)')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--log_steps', type=int, default=1)
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--hidden_channels', type=int, default=64)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--runs', type=int, default=1)
    args = parser.parse_args()
    print(args)

    device = f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device)

    dataset = Planetoid(
        root="data/Planetoid",
        name="Cora",
        transform=T.NormalizeFeatures(),
    )

    data = dataset[0]
    data = data.to(device)

    split_idx = {
        'train': data.train_mask.nonzero(as_tuple=False).view(-1),
        'valid': data.val_mask.nonzero(as_tuple=False).view(-1),
        'test': data.test_mask.nonzero(as_tuple=False).view(-1),
    }
    train_idx = split_idx['train'].to(device)

    model = GCN(data.num_features, args.hidden_channels,
                dataset.num_classes, args.num_layers,
                args.dropout).to(device)

    logger = Logger(args.runs, args)

    for run in range(args.runs):
        model.reset_parameters()
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        for epoch in range(1, 1 + args.epochs):
            loss = train(model, data, train_idx, optimizer)
            result = test(model, data, split_idx)
            logger.add_result(run, result)

            if epoch % args.log_steps == 0:
                train_acc, valid_acc, test_acc = result
                print(f'Run: {run + 1:02d}, '
                      f'Epoch: {epoch:02d}, '
                      f'Loss: {loss:.4f}, '
                      f'Train: {100 * train_acc:.2f}%, '
                      f'Valid: {100 * valid_acc:.2f}% '
                      f'Test: {100 * test_acc:.2f}%')

        logger.print_statistics(run)
        torch.save(model.state_dict(), save_path(args, run))
    logger.print_statistics()


if __name__ == "__main__":
    main()
