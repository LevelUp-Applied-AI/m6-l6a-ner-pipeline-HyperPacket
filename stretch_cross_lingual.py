from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoModel, AutoTokenizer


ENGLISH_IDS = [1, 2, 6, 11, 12, 16, 18, 23, 24, 26]
ARABIC_IDS = [79, 81, 84, 86, 87, 88, 91, 94, 102, 97]

# Manually curated same-topic bilingual pairs.
PAIR_MAP = {
    1: 79,    # IPCC report
    2: 81,    # COP28 fossil fuels transition
    6: 84,    # EU Carbon Border Adjustment Mechanism
    11: 86,   # NASA warmest year
    12: 87,   # Greenland ice mass loss
    16: 88,   # Atmospheric CO2 concentration
    18: 91,   # Global sea-level rise
    23: 94,   # Dead Sea decline
    24: 102,  # Mediterranean wildfires
    26: 97,   # Derna flash floods
}


def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Mean-pool token embeddings using attention mask."""
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    masked_embeddings = last_hidden_state * mask
    summed = torch.sum(masked_embeddings, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts


def compute_embeddings(texts: list[str], model_name: str, batch_size: int = 8) -> np.ndarray:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()

    all_embeddings: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            output = model(**encoded)
            pooled = mean_pool(output.last_hidden_state, encoded["attention_mask"])
            all_embeddings.append(pooled.cpu().numpy())

    return np.vstack(all_embeddings)


def text_label(prefix: str, text_id: int, text: str, max_len: int = 40) -> str:
    clean = " ".join(str(text).split())
    short = clean[:max_len]
    return f"{prefix}{text_id}: {short}"


def select_rows(df: pd.DataFrame, ids: list[int], language: str) -> pd.DataFrame:
    selected = df[(df["id"].isin(ids)) & (df["language"] == language)].copy()
    selected = selected.set_index("id").loc[ids].reset_index()
    return selected


def write_analysis(
    output_path: Path,
    cross_sim: np.ndarray,
    en_rows: pd.DataFrame,
    ar_rows: pd.DataFrame,
    full_sim: np.ndarray,
) -> None:
    en_ids = en_rows["id"].tolist()
    ar_ids = ar_rows["id"].tolist()
    ar_index = {row_id: idx for idx, row_id in enumerate(ar_ids)}

    pair_scores = []
    for en_id, ar_id in PAIR_MAP.items():
        if en_id in en_ids and ar_id in ar_index:
            i = en_ids.index(en_id)
            j = ar_index[ar_id]
            pair_scores.append((en_id, ar_id, float(cross_sim[i, j])))

    pair_scores_sorted = sorted(pair_scores, key=lambda x: x[2], reverse=True)
    pair_avg = float(np.mean([s for _, _, s in pair_scores_sorted]))
    cross_avg = float(np.mean(cross_sim))

    # Within-language baseline from off-diagonal similarities.
    en_sim = full_sim[: len(en_rows), : len(en_rows)]
    ar_sim = full_sim[len(en_rows) :, len(en_rows) :]
    en_off_diag = en_sim[np.triu_indices_from(en_sim, k=1)]
    ar_off_diag = ar_sim[np.triu_indices_from(ar_sim, k=1)]
    within_avg = float(np.mean(np.concatenate([en_off_diag, ar_off_diag])))

    # For each English doc, capture best Arabic match.
    best_matches = []
    for i, en_id in enumerate(en_ids):
        best_j = int(np.argmax(cross_sim[i]))
        best_matches.append((en_id, ar_ids[best_j], float(cross_sim[i, best_j])))
    top_best_matches = sorted(best_matches, key=lambda x: x[2], reverse=True)[:3]

    pair_lines = []
    for en_id, ar_id, score in pair_scores_sorted[:4]:
        pair_lines.append(f"EN#{en_id} ↔ AR#{ar_id} = {score:.3f}")
    pair_line_text = "; ".join(pair_lines)

    match_lines = []
    for en_id, ar_id, score in top_best_matches:
        match_lines.append(f"EN#{en_id} best match AR#{ar_id} ({score:.3f})")
    match_line_text = "; ".join(match_lines)

    paragraph_1 = (
        "Multilingual BERT captures meaningful cross-lingual structure on this climate subset, "
        "but with noticeable compression relative to monolingual neighborhoods. In the 10x10 "
        f"English-Arabic block, average cross-lingual similarity is {cross_avg:.3f}, while the "
        f"curated same-topic bilingual pairs average {pair_avg:.3f}. Concrete high-scoring pairs "
        f"include {pair_line_text}. These scores are not near-perfect, but they are consistently "
        "above the cross-lingual background for many topic-aligned documents."
    )

    paragraph_2 = (
        f"Compared with a random within-language baseline ({within_avg:.3f} across English-English "
        "and Arabic-Arabic off-diagonal pairs), same-topic bilingual matches remain competitive in "
        "ranking but generally lower in absolute value, which is expected for shared multilingual "
        "embeddings. The top retrieval behavior still looks useful for bilingual tooling: "
        f"{match_line_text}. For MENA deployment, this suggests a single multilingual embedding "
        "model can support bilingual search/classification pipelines when relevance is rank-based, "
        "while high-precision decisions should add reranking or task-specific fine-tuning."
    )

    output_path.write_text(paragraph_1 + "\n\n" + paragraph_2 + "\n", encoding="utf-8")


def main() -> None:
    project_root = Path(__file__).resolve().parent
    data_path = project_root / "data" / "climate_articles.csv"
    heatmap_path = project_root / "stretch_cross_lingual_heatmap.svg"
    analysis_path = project_root / "stretch_analysis.md"

    df = pd.read_csv(data_path)
    en_rows = select_rows(df, ENGLISH_IDS, "en")
    ar_rows = select_rows(df, ARABIC_IDS, "ar")

    selected = pd.concat([en_rows, ar_rows], ignore_index=True)
    labels = []
    for _, row in en_rows.iterrows():
        labels.append(text_label("EN#", int(row["id"]), row["text"]))
    for _, row in ar_rows.iterrows():
        labels.append(text_label("AR#", int(row["id"]), row["text"]))

    model_name = "bert-base-multilingual-cased"
    embeddings = compute_embeddings(selected["text"].tolist(), model_name=model_name, batch_size=8)
    sim_20x20 = cosine_similarity(embeddings)
    cross_sim = sim_20x20[: len(en_rows), len(en_rows) :]

    plt.figure(figsize=(16, 14))
    sns.heatmap(
        sim_20x20,
        cmap="mako",
        xticklabels=labels,
        yticklabels=labels,
        cbar_kws={"label": "Cosine Similarity"},
    )
    plt.title("Multilingual BERT Cross-Lingual Similarity (10 EN + 10 AR Climate Texts)")
    plt.xticks(rotation=90, fontsize=7)
    plt.yticks(rotation=0, fontsize=7)
    plt.tight_layout()
    plt.savefig(heatmap_path)
    plt.close()

    write_analysis(
        output_path=analysis_path,
        cross_sim=cross_sim,
        en_rows=en_rows,
        ar_rows=ar_rows,
        full_sim=sim_20x20,
    )

    print(f"Wrote heatmap to {heatmap_path}")
    print(f"Wrote analysis to {analysis_path}")


if __name__ == "__main__":
    main()
