import os
import re
import torch
import torch.nn.functional as F
import torch_geometric.transforms as T

from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCNConv


class GCN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, dropout):
        super(GCN, self).__init__()

        self.convs = torch.nn.ModuleList()
        self.convs.append(GCNConv(in_channels, hidden_channels, cached=True))
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_channels, hidden_channels, cached=True))
        self.convs.append(GCNConv(hidden_channels, out_channels, cached=True))

        self.dropout = dropout

    def forward(self, x, edge_index, act_dir=None):
        if act_dir is not None:
            os.makedirs(act_dir, exist_ok=True)

        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            x = F.relu(x)

            if act_dir is not None:
                torch.save(
                    x.detach().cpu(),
                    os.path.join(act_dir, f"layer_{i}_postrelu.pt")
                )

        x = self.convs[-1](x, edge_index)
        return x.log_softmax(dim=-1)


def parse_ckpt(ckpt_path):
    name = os.path.basename(ckpt_path)
    match = re.search(r"gcn_l(\d+)_h(\d+).*dr([0-9.]+).*lr([0-9.]+).*wd([0-9.e-]+).*e(\d+)", name)

    if match is None:
        raise ValueError(f"Invalid checkpoint name: {name}")

    num_layers = int(match.group(1))
    hidden_channels = int(match.group(2))
    dropout = float(match.group(3))

    return num_layers, hidden_channels, dropout


def activation_save_path(ckpt_path, base_dir="activations"):
    os.makedirs(base_dir, exist_ok=True)

    stem = os.path.splitext(os.path.basename(ckpt_path))[0]
    return os.path.join(base_dir, stem)


def load_gcn(ckpt_path):
    dataset = Planetoid(
        root="data/Planetoid",
        name="Cora",
        transform=T.NormalizeFeatures(),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = dataset[0].to(device)

    num_layers, hidden_channels, dropout = parse_ckpt(ckpt_path)

    model = GCN(
        in_channels=data.num_features,
        hidden_channels=hidden_channels,
        out_channels=dataset.num_classes,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)

    state_dict = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    for p in model.parameters():
        p.requires_grad = False

    return model, data


if __name__ == "__main__":
    ckpt_path = "models/gcn_l2_h64_dr0.5_lr0.01_wd0.0005_e200_r0.pt"
    model, data = load_gcn(ckpt_path)
    act_dir = activation_save_path(ckpt_path)

    with torch.no_grad():
        _ = model(data.x, data.edge_index, act_dir)

    print(f"Saved activations to: {act_dir}")
