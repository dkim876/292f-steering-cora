import json
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

ACTS_PATH = "activations/gcn_l2_h64_dr0.5_lr0.01_wd0.0005_e200_r0/layer_0_postrelu.pt"
SAE_PATH  = "saes/gcn_l2_h64_dr0.5_lr0.01_wd0.0005_e200_r0/sae_layer_0_R2_alpha0.0005_lr0.0001_bs256_e1000_r0.pt"

TOPK      = 100
THRESHOLD = 1.0
OUTPUT_FILENAME = f"top_{TOPK}_explanation.json"

CORA_CLASS_NAMES = {
    0: "Case_Based",
    1: "Genetic_Algorithms",
    2: "Neural_Networks",
    3: "Probabilistic_Methods",
    4: "Reinforcement_Learning",
    5: "Rule_Learning",
    6: "Theory",
}

class SparseAutoencoder(nn.Module):
    def __init__(self, d_in: int, R: int, alpha: float):
        super().__init__()
        self.d_in  = d_in
        self.R     = R
        self.d_hid = R * d_in
        self.alpha = alpha
        self.M = nn.Parameter(torch.empty(self.d_hid, self.d_in))
        self.b = nn.Parameter(torch.zeros(self.d_hid))
        nn.init.uniform_(self.M, -0.1, 0.1)

    def forward(self, x: torch.Tensor):
        c     = F.relu(x @ self.M.t() + self.b)
        x_hat = c @ self.M
        return x_hat, c

    @torch.no_grad()
    def normalize_rows(self):
        norms = self.M.norm(dim=1, keepdim=True).clamp_min(1e-8)
        self.M.div_(norms)

def load_sae(path: str, d_in: int, device: torch.device) -> SparseAutoencoder:
    import re, os
    name        = os.path.basename(path)
    R_match     = re.search(r"_R(\d+)", name)
    alpha_match = re.search(r"_alpha([0-9.e+-]+)", name)
    if not (R_match and alpha_match):
        raise ValueError(f"Cannot parse R / alpha from SAE filename: {name}")
    sae = SparseAutoencoder(d_in=d_in, R=int(R_match.group(1)), alpha=float(alpha_match.group(1))).to(device)
    sae.load_state_dict(torch.load(path, map_location=device))
    sae.eval()
    return sae

def _entropy(probs: torch.Tensor) -> float:
    p = probs[probs > 0]
    return float(-(p * p.log2()).sum().item())

def load_labels(device) -> torch.Tensor:
    import torch_geometric.transforms as T
    from torch_geometric.datasets import Planetoid
    dataset = Planetoid(root="data/Planetoid", name="Cora", transform=T.NormalizeFeatures())
    return dataset[0].y.cpu()


def output_path_from_sae(sae_path: str) -> str:
    sae_path_norm = os.path.normpath(sae_path)
    gnn_name = os.path.basename(os.path.dirname(sae_path_norm)) or "unknown_gnn"
    sae_name = os.path.splitext(os.path.basename(sae_path_norm))[0]
    out_dir = os.path.join("features", gnn_name, sae_name)
    os.makedirs(out_dir, exist_ok=True)
    return os.path.join(out_dir, OUTPUT_FILENAME)

def analyze_features(
    c:      torch.Tensor,
    x:      torch.Tensor,
    labels: torch.Tensor | None,
) -> list[dict]:

    N, d_hid    = c.shape
    num_classes = len(CORA_CLASS_NAMES)
    results     = []

    for feat_idx in range(d_hid):
        acts_raw = c[:, feat_idx]

        max_act_raw = float(acts_raw.max().item())
        if max_act_raw > 0:
            acts = acts_raw * (10.0 / max_act_raw)
        else:
            acts = acts_raw.clone()

        firing_mask  = acts > THRESHOLD
        firing_nodes = firing_mask.nonzero(as_tuple=False).view(-1)
        n_firing     = int(firing_nodes.numel())
        is_dead      = max_act_raw == 0.0

        max_act  = float(acts.max().item())
        mean_act = float(acts.mean().item())
        std_act  = float(acts.std().item())
        sparsity = n_firing / N

        if not is_dead:
            fa = acts[firing_mask]
            mean_act_firing = float(fa.mean().item())
            std_act_firing  = float(fa.std().item()) if n_firing > 1 else 0.0
        else:
            mean_act_firing = 0.0
            std_act_firing  = 0.0

        k = min(TOPK, N)
        topk_vals, topk_idxs = torch.topk(acts, k)

        topk_acts_pos = topk_vals.clamp(min=0.0)
        topk_acts_sum = topk_acts_pos.sum()
        act_entropy   = _entropy(topk_acts_pos / topk_acts_sum) if topk_acts_sum > 0 else 0.0

        class_counts      = {i: 0 for i in range(num_classes)}
        purity            = 0.0
        dominant_class    = None
        class_entropy     = 0.0
        classes_activated = []

        if labels is not None and not is_dead:
            topk_labels = labels[topk_idxs]
            for cls in range(num_classes):
                class_counts[cls] = int((topk_labels == cls).sum().item())
            total = sum(class_counts.values())
            if total > 0:
                dominant_class    = int(max(class_counts, key=class_counts.get))
                purity            = class_counts[dominant_class] / total
                class_probs       = torch.tensor([class_counts[i] / total for i in range(num_classes)])
                class_entropy     = _entropy(class_probs)
                classes_activated = [k for k, v in class_counts.items() if v > 0]
        topk_nodes = [
            {
                "node_id":    int(topk_idxs[i].item()),
                "activation": float(topk_vals[i].item()),
                **({"class": int(labels[topk_idxs[i]].item()),
                    "class_name": CORA_CLASS_NAMES.get(int(labels[topk_idxs[i]].item()), "?")}
                   if labels is not None else {}),
            }
            for i in range(k)
        ]

        results.append({
            "feature_idx":            feat_idx,
            "is_dead":                is_dead,
            "max_activation":         max_act,
            "mean_activation_all":    mean_act,
            "std_activation_all":     std_act,
            "mean_activation_firing": mean_act_firing,
            "std_activation_firing":  std_act_firing,
            "n_firing":               n_firing,
            "sparsity":               sparsity,
            "activation_entropy":     act_entropy,
            "purity":                 purity,
            "dominant_class":         dominant_class,
            "dominant_class_name":    CORA_CLASS_NAMES.get(dominant_class, None) if dominant_class is not None else None,
            "class_entropy":          class_entropy,
            "class_distribution":     class_counts,
            "classes_activated":      classes_activated,
            "topk_nodes":             topk_nodes,
        })

    return results

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print(f"Loading activations: {ACTS_PATH}")
    x = torch.load(ACTS_PATH, map_location="cpu").to(device=device, dtype=torch.float32)
    print(f"  shape: {tuple(x.shape)}")

    labels = None
    try:
        labels = load_labels(device)
        print(f"Loaded labels: {tuple(labels.shape)}")
    except Exception as e:
        print(f"[warn] Could not load labels: {e} - class stats skipped")

    print(f"Loading SAE: {SAE_PATH}")
    d_in = x.shape[1]
    sae  = load_sae(SAE_PATH, d_in, device)
    print(f"  d_in={sae.d_in}, R={sae.R}, d_hid={sae.d_hid}, alpha={sae.alpha}")

    with torch.no_grad():
        x_hat, c = sae(x)

    c, x_hat, x_cpu = c.cpu(), x_hat.cpu(), x.cpu()
    recon_mse = float((x_hat - x_cpu).pow(2).sum(dim=1).mean().item())
    print(f"  Reconstruction MSE: {recon_mse:.6f}")

    print(f"Analysing {sae.d_hid} features  (topk={TOPK}, threshold={THRESHOLD}) ...")
    features = analyze_features(c, x_cpu, labels)

    n_dead  = sum(1 for f in features if f["is_dead"])
    n_alive = sae.d_hid - n_dead
    alive   = [f for f in features if not f["is_dead"]]

    output = {
        "meta": {
            "acts_path":   ACTS_PATH,
            "sae_path":    SAE_PATH,
            "d_in":        sae.d_in,
            "R":           sae.R,
            "d_hid":       sae.d_hid,
            "alpha":       sae.alpha,
            "topk":        TOPK,
            "threshold":   THRESHOLD,
            "class_names": {str(k): v for k, v in CORA_CLASS_NAMES.items()},
        },
        "summary": {
            "n_features":       sae.d_hid,
            "n_dead":           n_dead,
            "n_alive":          n_alive,
            "pct_dead":         round(100 * n_dead / sae.d_hid, 2),
            "reconstruction_mse": recon_mse,
            "mean_n_firing":    float(sum(f["n_firing"] for f in features) / sae.d_hid),
            "mean_sparsity":    float(sum(f["sparsity"] for f in features) / sae.d_hid),
            "mean_purity":      float(sum(f["purity"]   for f in alive)    / max(n_alive, 1)),
            "mean_act_entropy": float(sum(f["activation_entropy"] for f in features) / sae.d_hid),
        },
        "features": features,
    }

    output_path = output_path_from_sae(SAE_PATH)
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    s = output["summary"]
    print(f"\nSaved -> {output_path}")
    print(f"  Features : {sae.d_hid}  |  Dead: {n_dead} ({s['pct_dead']}%)  |  Alive: {n_alive}")
    print(f"  Mean purity    : {s['mean_purity']:.3f}")
    print(f"  Mean sparsity  : {s['mean_sparsity']:.4f}")
    print(f"  Recon MSE      : {recon_mse:.6f}")

if __name__ == "__main__":
    main()
