import json
import os
import re

import torch
import torch.nn.functional as F

from extract_activations import load_gcn
from train_sae import SparseAutoencoder


GCN_PATH = "models/gcn_l2_h64_dr0.5_lr0.01_wd0.0005_e200_r0.pt"
SAE_PATH = "saes/gcn_l2_h64_dr0.5_lr0.01_wd0.0005_e200_r0/sae_layer_0_R2_alpha0.0005_lr0.0001_bs256_e1000_r0.pt"
FEATURE_ANALYSIS_PATH = "features/gcn_l2_h64_dr0.5_lr0.01_wd0.0005_e200_r0/sae_layer_0_R2_alpha0.0005_lr0.0001_bs256_e1000_r0/top_100_explanation.json"

FEATURE_SCALES = [0.0, 2.0]
PROGRESS_EVERY = 16


def parse_sae_filename(path):
    name = os.path.basename(path)
    r_match = re.search(r"_R(\d+)", name)
    alpha_match = re.search(r"_alpha([0-9.e+-]+)", name)
    layer_match = re.search(r"sae_layer_(\d+)", name)
    if not (r_match and alpha_match):
        raise ValueError(f"Could not parse R/alpha from SAE filename: {name}")
    layer_idx = int(layer_match.group(1)) if layer_match else 0
    return int(r_match.group(1)), float(alpha_match.group(1)), layer_idx


def load_sae(path, d_in, device):
    r_factor, alpha, _ = parse_sae_filename(path)
    sae = SparseAutoencoder(d_in=d_in, R=r_factor, alpha=alpha).to(device)
    sae.load_state_dict(torch.load(path, map_location=device))
    sae.eval()
    for param in sae.parameters():
        param.requires_grad = False
    return sae


@torch.no_grad()
def hidden_at_layer(model, data, target_layer):
    x = data.x
    hidden = None
    for idx, conv in enumerate(model.convs[:-1]):
        x = F.relu(conv(x, data.edge_index))
        if idx == target_layer:
            hidden = x
    if hidden is None:
        raise ValueError(f"target_layer={target_layer} out of range")
    return hidden


@torch.no_grad()
def forward_with_optional_steering(model, data, sae, target_layer, feature_idx=None, scale=1.0):
    x = data.x
    hidden = None
    codes = None
    for idx, conv in enumerate(model.convs[:-1]):
        x = F.relu(conv(x, data.edge_index))
        if idx == target_layer:
            hidden = x
            _, codes = sae(x)
            if feature_idx is not None:
                steered_codes = codes.clone()
                steered_codes[:, feature_idx] = steered_codes[:, feature_idx] * scale
                x = x + (steered_codes - codes) @ sae.M
    if hidden is None or codes is None:
        raise ValueError(f"target_layer={target_layer} out of range")
    return hidden, codes, model.convs[-1](x, data.edge_index)


def output_path():
    sae_norm = os.path.normpath(SAE_PATH)
    out_dir = os.path.join(
        "evaluations",
        os.path.basename(os.path.dirname(sae_norm)) or "unknown_gnn",
        os.path.splitext(os.path.basename(sae_norm))[0],
        os.path.splitext(os.path.basename(FEATURE_ANALYSIS_PATH))[0],
    )
    os.makedirs(out_dir, exist_ok=True)
    return os.path.join(out_dir, "evaluation.json")


@torch.no_grad()
def build_context():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, layer_idx = parse_sae_filename(SAE_PATH)
    model, data = load_gcn(GCN_PATH)
    model.eval()
    hidden = hidden_at_layer(model, data, layer_idx)
    sae = load_sae(SAE_PATH, hidden.size(1), device)
    hidden, codes, logits = forward_with_optional_steering(model, data, sae, layer_idx)
    return {
        "model": model,
        "data": data,
        "sae": sae,
        "layer_idx": layer_idx,
        "hidden": hidden,
        "codes": codes,
        "base_logits": logits,
        "base_pred": logits.argmax(dim=-1),
    }


@torch.no_grad()
def evaluate_feature_scale(ctx, feature_idx, scale):
    _, _, logits = forward_with_optional_steering(
        ctx["model"],
        ctx["data"],
        ctx["sae"],
        ctx["layer_idx"],
        feature_idx=feature_idx,
        scale=scale,
    )
    pred = logits.argmax(dim=-1)
    delta = logits - ctx["base_logits"]
    return {
        "prediction_change_count": int((pred != ctx["base_pred"]).sum().item()),
        "mean_delta_logit_per_class": [float(v) for v in delta.mean(dim=0).detach().cpu().tolist()],
    }


def main():
    print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    ctx = build_context()
    num_features = ctx["codes"].size(1)

    rows = []
    for feature_idx in range(num_features):
        results = [evaluate_feature_scale(ctx, feature_idx, scale) for scale in FEATURE_SCALES]
        rows.append(
            {
                "feature_idx": feature_idx,
                "prediction_change_count_by_scale": [result["prediction_change_count"] for result in results],
                "mean_delta_logit_per_class_by_scale": [
                    result["mean_delta_logit_per_class"] for result in results
                ],
            }
        )
        if (feature_idx + 1) % PROGRESS_EVERY == 0 or feature_idx + 1 == num_features:
            print(f"Feature sweep progress: {feature_idx + 1}/{num_features}")

    payload = {
        "config": {
            "gcn_path": GCN_PATH,
            "sae_path": SAE_PATH,
            "feature_analysis_path": FEATURE_ANALYSIS_PATH,
            "steering_mode": "multiplicative",
            "feature_scales": FEATURE_SCALES,
            "layer_idx": ctx["layer_idx"],
        },
        "feature_results": rows,
    }

    out_path = output_path()
    with open(out_path, "w", encoding="utf-8") as file_obj:
        json.dump(payload, file_obj, indent=2)

    print("\n=== Feature Evaluation ===")
    print(f"Features: {num_features}")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
