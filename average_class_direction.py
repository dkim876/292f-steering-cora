import json
import os

import torch
import torch_geometric.transforms as T
from torch_geometric.datasets import Planetoid


ACTS_PATH = "activations/gcn_l2_h64_dr0.5_lr0.01_wd0.0005_e200_r0/layer_0_postrelu.pt"
OUTPUT_FILENAME = "average_class_direction.json"
EPS = 1e-12

CORA_CLASS_NAMES = {
    0: "Case_Based",
    1: "Genetic_Algorithms",
    2: "Neural_Networks",
    3: "Probabilistic_Methods",
    4: "Reinforcement_Learning",
    5: "Rule_Learning",
    6: "Theory",
}


def to_float_list(x: torch.Tensor):
    return [float(v) for v in x.detach().cpu().tolist()]


def load_labels() -> torch.Tensor:
    dataset = Planetoid(
        root="data/Planetoid",
        name="Cora",
        transform=T.NormalizeFeatures(),
    )
    return dataset[0].y.cpu()


def output_path_from_acts(acts_path: str) -> str:
    acts_path_norm = os.path.normpath(acts_path)
    model_name = os.path.basename(os.path.dirname(acts_path_norm)) or "unknown_model"
    out_dir = os.path.join("evaluations", model_name)
    os.makedirs(out_dir, exist_ok=True)
    return os.path.join(out_dir, OUTPUT_FILENAME)


@torch.no_grad()
def compute_class_stats(x: torch.Tensor, labels: torch.Tensor, global_mean: torch.Tensor) -> list[dict]:
    if x.dim() != 2:
        raise ValueError(f"Expected activations with shape [N, D], got {tuple(x.shape)}")
    if labels.dim() != 1:
        raise ValueError(f"Expected labels with shape [N], got {tuple(labels.shape)}")
    if x.size(0) != labels.numel():
        raise ValueError(
            f"Activation rows ({x.size(0)}) do not match labels ({labels.numel()})"
        )

    per_class = []

    for class_idx in range(len(CORA_CLASS_NAMES)):
        class_mask = labels == class_idx
        n_nodes = int(class_mask.sum().item())
        if n_nodes == 0:
            raise ValueError(f"No nodes found for class {class_idx}")

        class_x = x[class_mask]
        mu_k = class_x.mean(dim=0)

        centered_direction = mu_k - global_mean
        centered_direction_norm = float(centered_direction.norm().item())
        normalized_centered_direction = (
            centered_direction / centered_direction_norm
            if centered_direction_norm > EPS
            else torch.zeros_like(centered_direction)
        )

        per_class.append(
            {
                "class_idx": class_idx,
                "class_name": CORA_CLASS_NAMES.get(class_idx, f"class_{class_idx}"),
                "n_nodes": n_nodes,
                "mu_k": to_float_list(mu_k),
                "centered_direction": to_float_list(centered_direction),
                "normalized_centered_direction": to_float_list(normalized_centered_direction),
            }
        )

    return per_class


def main():
    print(f"Loading activations: {ACTS_PATH}")
    x = torch.load(ACTS_PATH, map_location="cpu")
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"Expected tensor in {ACTS_PATH}, got {type(x)}")
    x = x.to(dtype=torch.float32)
    print(f"Loaded activations: {tuple(x.shape)}")

    print("Loading labels: Cora")
    labels = load_labels()
    print(f"Loaded labels: {tuple(labels.shape)}")

    global_mean = x.mean(dim=0)
    per_class = compute_class_stats(x, labels, global_mean)

    payload = {
        "config": {
            "acts_path": ACTS_PATH,
            "class_names": {str(k): v for k, v in CORA_CLASS_NAMES.items()},
            "num_nodes": int(x.size(0)),
            "hidden_dim": int(x.size(1)),
        },
        "global_mean_activation": to_float_list(global_mean),
        "per_class": per_class,
    }

    out_path = output_path_from_acts(ACTS_PATH)
    with open(out_path, "w", encoding="utf-8") as file_obj:
        json.dump(payload, file_obj, indent=2)

    print(f"\nSaved -> {out_path}")
    for row in per_class:
        print(f"  {row['class_name']}: n={row['n_nodes']}")


if __name__ == "__main__":
    main()
    