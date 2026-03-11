import json
import os

import torch
import torch.nn.functional as F


DIRECTIONS_PATH = "evaluations/gcn_l2_h64_dr0.5_lr0.01_wd0.0005_e200_r0/average_class_direction.json"
FEATURE_ANALYSIS_PATH = "features/gcn_l2_h64_dr0.5_lr0.01_wd0.0005_e200_r0/sae_layer_0_R2_alpha0.0005_lr0.0001_bs256_e1000_r0/top_100_explanation.json"
TOP_FEATURES_PER_CLASS = 10
EPS = 1e-12


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as file_obj:
        return json.load(file_obj)


def output_path(feature_analysis_path: str, sae_path: str) -> str:
    sae_norm = os.path.normpath(sae_path)
    feature_analysis_norm = os.path.normpath(feature_analysis_path)
    out_dir = os.path.join(
        "evaluations",
        os.path.basename(os.path.dirname(sae_norm)) or "unknown_gnn",
        os.path.splitext(os.path.basename(sae_norm))[0],
        os.path.splitext(os.path.basename(feature_analysis_norm))[0],
    )
    os.makedirs(out_dir, exist_ok=True)
    return os.path.join(out_dir, "feature_direction_alignment.json")


def rankdata(values: list[float]) -> list[float]:
    order = sorted(enumerate(values), key=lambda pair: pair[1])
    ranks = [0.0] * len(values)

    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and order[end][1] == order[start][1]:
            end += 1

        avg_rank = (start + 1 + end) / 2.0
        for idx in range(start, end):
            original_idx = order[idx][0]
            ranks[original_idx] = avg_rank

        start = end

    return ranks


def pearson_corr(x: list[float], y: list[float]):
    if len(x) != len(y):
        raise ValueError("Pearson inputs must have the same length")
    if len(x) < 2:
        return None

    x_tensor = torch.tensor(x, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32)

    x_centered = x_tensor - x_tensor.mean()
    y_centered = y_tensor - y_tensor.mean()

    denom = torch.sqrt((x_centered.pow(2).sum()) * (y_centered.pow(2).sum()))
    if float(denom.item()) <= EPS:
        return None

    return float((x_centered * y_centered).sum().item() / denom.item())


def spearman_corr(x: list[float], y: list[float]):
    if len(x) != len(y):
        raise ValueError("Spearman inputs must have the same length")
    if len(x) < 2:
        return None
    return pearson_corr(rankdata(x), rankdata(y))


def correlation_stats(x: list[float], y: list[float]) -> dict:
    return {
        "n": len(x),
        "pearson": pearson_corr(x, y),
        "spearman": spearman_corr(x, y),
    }


def select_direction_key(per_class_rows: list[dict]) -> str:
    candidates = (
        "normalized_centered_direction",
        "normalized_direction",
        "direction",
        "normalized_centered_class_mean",
        "normalized_class_mean",
        "centered_direction",
    )

    for key in candidates:
        if all(key in row for row in per_class_rows):
            return key

    raise KeyError("Could not find a usable class-direction key in directions JSON")


def load_class_directions(directions_payload: dict):
    if "per_class" not in directions_payload:
        raise KeyError("Directions JSON must contain 'per_class'")

    per_class_rows = directions_payload["per_class"]
    if not per_class_rows:
        raise ValueError("Directions JSON 'per_class' is empty")

    direction_key = select_direction_key(per_class_rows)

    class_rows = []
    class_vectors = []

    for row in per_class_rows:
        class_idx = int(row["class_idx"])
        class_name = row["class_name"]
        n_nodes = int(row["n_nodes"])

        vec = torch.tensor(row[direction_key], dtype=torch.float32)
        if vec.dim() != 1:
            raise ValueError(
                f"Expected 1D class direction for class {class_idx}, got shape {tuple(vec.shape)}"
            )

        vec_norm = float(vec.norm().item())
        if vec_norm <= EPS:
            vec = torch.zeros_like(vec)
        else:
            vec = vec / vec_norm

        class_rows.append(
            {
                "class_idx": class_idx,
                "class_name": class_name,
                "n_nodes": n_nodes,
            }
        )
        class_vectors.append(vec)

    class_matrix = torch.stack(class_vectors, dim=0)
    class_matrix = F.normalize(class_matrix, dim=1)

    return class_rows, class_matrix, direction_key


def load_sae_feature_matrix(sae_path: str) -> torch.Tensor:
    state_dict = torch.load(sae_path, map_location="cpu")
    if "M" not in state_dict:
        raise KeyError(f"Could not find 'M' in SAE state dict: {sae_path}")

    feature_matrix = state_dict["M"]
    if not isinstance(feature_matrix, torch.Tensor):
        raise TypeError(f"Expected tensor for SAE matrix M, got {type(feature_matrix)}")

    feature_matrix = feature_matrix.to(dtype=torch.float32)
    if feature_matrix.dim() != 2:
        raise ValueError(
            f"Expected SAE matrix M to have shape [d_hid, d_in], got {tuple(feature_matrix.shape)}"
        )

    return F.normalize(feature_matrix, dim=1)


def to_float_dict(values: list[float], class_rows: list[dict]) -> dict:
    return {
        str(class_rows[idx]["class_idx"]): float(values[idx])
        for idx in range(len(class_rows))
    }


def safe_int_or_none(value):
    if value is None:
        return None
    return int(value)


def top_features_for_class(feature_rows: list[dict], class_idx: int, top_k: int) -> list[dict]:
    sorted_rows = sorted(
        feature_rows,
        key=lambda row: row["similarities_by_class"][str(class_idx)],
        reverse=True,
    )

    top_rows = []
    for row in sorted_rows[:top_k]:
        top_rows.append(
            {
                "feature_idx": row["feature_idx"],
                "similarity": row["similarities_by_class"][str(class_idx)],
                "class_mass": row["class_mass_by_class"][str(class_idx)],
                "purity": row["purity"],
                "class_entropy": row["class_entropy"],
                "dominant_class": row["dominant_class"],
                "dominant_class_name": row["dominant_class_name"],
                "best_aligned_class": row["best_aligned_class"],
                "best_aligned_class_name": row["best_aligned_class_name"],
                "best_class_matches_dominant": row["best_class_matches_dominant"],
            }
        )
    return top_rows


def main():
    directions_payload = load_json(DIRECTIONS_PATH)
    feature_payload = load_json(FEATURE_ANALYSIS_PATH)

    if "meta" not in feature_payload:
        raise KeyError("Feature analysis JSON must contain 'meta'")
    if "features" not in feature_payload:
        raise KeyError("Feature analysis JSON must contain 'features'")

    meta = feature_payload["meta"]
    features = feature_payload["features"]

    sae_path = meta["sae_path"]
    acts_path = meta["acts_path"]
    topk = int(meta["topk"])

    if "config" not in directions_payload:
        raise KeyError("Directions JSON must contain 'config'")
    if "acts_path" not in directions_payload["config"]:
        raise KeyError("Directions JSON config must contain 'acts_path'")

    if acts_path != directions_payload["config"]["acts_path"]:
        raise ValueError(
            "Directions activations path does not match feature-analysis activations path: "
            f"{directions_payload['config']['acts_path']} vs {acts_path}"
        )

    class_rows, class_matrix, direction_key = load_class_directions(directions_payload)
    class_idx_to_pos = {row["class_idx"]: i for i, row in enumerate(class_rows)}

    feature_matrix = load_sae_feature_matrix(sae_path)

    if feature_matrix.size(1) != class_matrix.size(1):
        raise ValueError(
            f"Feature dimension ({feature_matrix.size(1)}) does not match class-direction dimension ({class_matrix.size(1)})"
        )

    if feature_matrix.size(0) != len(features):
        raise ValueError(
            f"SAE feature count ({feature_matrix.size(0)}) does not match feature-analysis rows ({len(features)})"
        )

    similarity_matrix = feature_matrix @ class_matrix.t()

    feature_rows = []
    alive_rows = []
    pair_sims = []
    pair_masses = []

    for feature_idx, feature in enumerate(features):
        similarities = similarity_matrix[feature_idx]
        top2_vals, top2_idxs = torch.topk(similarities, k=min(2, similarities.numel()))

        best_class_pos = int(top2_idxs[0].item())
        best_class_idx = class_rows[best_class_pos]["class_idx"]
        best_similarity = float(top2_vals[0].item())
        second_best_similarity = (
            float(top2_vals[1].item()) if top2_vals.numel() > 1 else None
        )
        margin = (
            best_similarity - second_best_similarity
            if second_best_similarity is not None
            else None
        )

        class_distribution = feature["class_distribution"]
        total = sum(int(v) for v in class_distribution.values())

        class_mass_by_class = {}
        for class_pos, class_row in enumerate(class_rows):
            class_idx = class_row["class_idx"]
            class_mass = (
                float(class_distribution.get(str(class_idx), 0)) / total
                if total > 0
                else 0.0
            )
            class_mass_by_class[str(class_idx)] = class_mass

            if not bool(feature["is_dead"]):
                pair_sims.append(float(similarities[class_pos].item()))
                pair_masses.append(class_mass)

        dominant_class = safe_int_or_none(feature.get("dominant_class"))
        dominant_alignment = (
            float(similarities[class_idx_to_pos[dominant_class]].item())
            if dominant_class is not None and dominant_class in class_idx_to_pos
            else None
        )

        best_class_mass = class_mass_by_class[str(best_class_idx)]

        row = {
            "feature_idx": int(feature["feature_idx"]),
            "is_dead": bool(feature["is_dead"]),
            "purity": float(feature["purity"]),
            "class_entropy": float(feature["class_entropy"]),
            "activation_entropy": float(feature["activation_entropy"]),
            "sparsity": float(feature["sparsity"]),
            "n_firing": int(feature["n_firing"]),
            "dominant_class": dominant_class,
            "dominant_class_name": feature.get("dominant_class_name"),
            "best_aligned_class": best_class_idx,
            "best_aligned_class_name": class_rows[best_class_pos]["class_name"],
            "best_similarity": best_similarity,
            "second_best_similarity": second_best_similarity,
            "margin": margin,
            "best_class_mass": best_class_mass,
            "dominant_class_alignment": dominant_alignment,
            "best_class_matches_dominant": (
                bool(best_class_idx == dominant_class) if dominant_class is not None else None
            ),
            "class_mass_by_class": class_mass_by_class,
            "similarities_by_class": to_float_dict(
                [float(v) for v in similarities.detach().cpu().tolist()],
                class_rows,
            ),
        }
        feature_rows.append(row)

        if not row["is_dead"]:
            alive_rows.append(row)

    best_similarity = [row["best_similarity"] for row in alive_rows]
    best_class_mass = [row["best_class_mass"] for row in alive_rows]
    purity = [row["purity"] for row in alive_rows]
    neg_class_entropy = [-row["class_entropy"] for row in alive_rows]

    margin_rows = [row for row in alive_rows if row["margin"] is not None]
    margin = [row["margin"] for row in margin_rows]
    margin_neg_class_entropy = [-row["class_entropy"] for row in margin_rows]
    margin_purity = [row["purity"] for row in margin_rows]

    dominant_alignment_rows = [
        row for row in alive_rows if row["dominant_class_alignment"] is not None
    ]
    dominant_alignment = [row["dominant_class_alignment"] for row in dominant_alignment_rows]
    dominant_alignment_purity = [row["purity"] for row in dominant_alignment_rows]
    dominant_alignment_neg_entropy = [
        -row["class_entropy"] for row in dominant_alignment_rows
    ]

    match_rows = [
        row for row in alive_rows if row["best_class_matches_dominant"] is not None
    ]
    match_rate = (
        float(
            sum(1 for row in match_rows if row["best_class_matches_dominant"])
            / len(match_rows)
        )
        if match_rows
        else None
    )

    class_summaries = []
    for class_row in class_rows:
        class_idx = class_row["class_idx"]
        similarity_values = [
            row["similarities_by_class"][str(class_idx)] for row in alive_rows
        ]
        class_mass_values = [
            row["class_mass_by_class"][str(class_idx)] for row in alive_rows
        ]

        class_summaries.append(
            {
                "class_idx": class_idx,
                "class_name": class_row["class_name"],
                "n_nodes": class_row["n_nodes"],
                "similarity_vs_class_mass": correlation_stats(
                    similarity_values,
                    class_mass_values,
                ),
                "top_aligned_features": top_features_for_class(
                    feature_rows,
                    class_idx,
                    TOP_FEATURES_PER_CLASS,
                ),
            }
        )

    payload = {
        "config": {
            "directions_path": DIRECTIONS_PATH,
            "feature_analysis_path": FEATURE_ANALYSIS_PATH,
            "sae_path": sae_path,
            "acts_path": acts_path,
            "direction_key_used": direction_key,
            "topk_from_feature_analysis": topk,
            "top_features_per_class": TOP_FEATURES_PER_CLASS,
        },
        "summary": {
            "n_classes": len(class_rows),
            "n_features": len(feature_rows),
            "n_alive_features": len(alive_rows),
            "n_dead_features": sum(1 for row in feature_rows if row["is_dead"]),
            "match_rate_best_aligned_vs_dominant_class": match_rate,
            "best_similarity_vs_best_class_mass": correlation_stats(
                best_similarity,
                best_class_mass,
            ),
            "best_similarity_vs_purity": correlation_stats(
                best_similarity,
                purity,
            ),
            "alignment_to_dominant_class_vs_purity": correlation_stats(
                dominant_alignment,
                dominant_alignment_purity,
            ),
            "best_similarity_vs_negative_class_entropy": correlation_stats(
                best_similarity,
                neg_class_entropy,
            ),
            "alignment_to_dominant_class_vs_negative_class_entropy": correlation_stats(
                dominant_alignment,
                dominant_alignment_neg_entropy,
            ),
            "margin_vs_purity": correlation_stats(
                margin,
                margin_purity,
            ),
            "margin_vs_negative_class_entropy": correlation_stats(
                margin,
                margin_neg_class_entropy,
            ),
            "pair_similarity_vs_class_mass": correlation_stats(
                pair_sims,
                pair_masses,
            ),
        },
        "per_class": class_summaries,
        "feature_alignments": feature_rows,
    }

    out_path = output_path(FEATURE_ANALYSIS_PATH, sae_path)
    with open(out_path, "w", encoding="utf-8") as file_obj:
        json.dump(payload, file_obj, indent=2)

    print(f"Saved -> {out_path}")
    print(
        f"Alive features: {payload['summary']['n_alive_features']} / {payload['summary']['n_features']}"
    )
    print(
        "Match rate best-aligned vs dominant:",
        payload["summary"]["match_rate_best_aligned_vs_dominant_class"],
    )


if __name__ == "__main__":
    main()
