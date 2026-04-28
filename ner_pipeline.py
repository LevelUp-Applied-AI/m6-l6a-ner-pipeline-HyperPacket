"""
Module 6 Week A — Lab: NER Pipeline

Build and compare Named Entity Recognition pipelines using spaCy
and Hugging Face on climate-related text data.

Run: python ner_pipeline.py
"""

import pandas as pd
import numpy as np
import spacy
from transformers import pipeline as hf_pipeline
import unicodedata
  


def load_data(filepath="data/climate_articles.csv"):
    """Load the climate articles dataset.

    Args:
        filepath: Path to the CSV file.

    Returns:
        DataFrame with columns: id, text, source, language, category.
    """
    # TODO: Load the CSV and return the DataFrame
    return pd.read_csv(filepath)


def explore_data(df):
    """Summarize basic corpus statistics.

    Args:
        df: DataFrame returned by load_data.

    Returns:
        Dictionary with keys:
          'shape': tuple (n_rows, n_cols)
          'lang_counts': dict mapping language code -> row count
          'category_counts': dict mapping category -> row count
          'text_length_stats': dict with 'mean', 'min', 'max' word counts
    """
    # TODO: Compute shape, language/category value_counts, and word-count
    #       statistics on df['text']
    word_counts = df['text'].str.split().str.len()
    return {
        'shape': df.shape,
        'lang_counts': df['language'].value_counts().to_dict(),
        'category_counts': df['category'].value_counts().to_dict(),
        'text_length_stats': {
            'mean': float(word_counts.mean()),
            'min': int(word_counts.min()),
            'max': int(word_counts.max())
        }
    }


def preprocess_text(text, nlp):
    """Preprocess a single text string for NLP analysis.

    Normalize Unicode, lowercase, remove punctuation, tokenize,
    and lemmatize using the injected spaCy pipeline.

    Args:
        text: Raw text string.
        nlp: A loaded spaCy Language object (e.g., en_core_web_sm).

    Returns:
        List of cleaned, lemmatized token strings.
    """
    # TODO: NFC-normalize the text, run it through nlp(), drop
    #       punctuation/whitespace tokens, return lowercased lemmas
    text = unicodedata.normalize('NFC', text)
    doc = nlp(text)
    return [token.lemma_.lower() for token in doc if not token.is_punct and not token.is_space]


def extract_spacy_entities(df, nlp):
    """Extract named entities from English texts using spaCy NER.

    Args:
        df: DataFrame with columns id, text, language, ...
        nlp: A loaded spaCy Language object.

    Returns:
        DataFrame with columns: text_id, entity_text, entity_label,
        start_char, end_char.
    """
    # TODO: Filter df to English rows, process each text with nlp,
    #       collect entities into rows, return as a DataFrame
    en_df = df[df['language'] == 'en']
    rows = []
    for _, row in en_df.iterrows():
        doc = nlp(row['text'])
        for ent in doc.ents:
            rows.append({
                'text_id': row['id'],
                'entity_text': ent.text,
                'entity_label': ent.label_,
                'start_char': ent.start_char,
                'end_char': ent.end_char
            })
    return pd.DataFrame(rows, columns=['text_id', 'entity_text', 'entity_label', 'start_char', 'end_char'])


def extract_hf_entities(df, ner_pipeline):
    """Extract named entities from English texts using Hugging Face NER.

    Uses the injected HF pipeline (expected: dslim/bert-base-NER).

    Args:
        df: DataFrame with columns id, text, language, ...
        ner_pipeline: A loaded Hugging Face `pipeline('ner', ...)` object.

    Returns:
        DataFrame with columns: text_id, entity_text, entity_label,
        start_char, end_char.
    """
    # TODO: Filter df to English rows, run each text through
    #       ner_pipeline, merge ## subword tokens, strip B-/I- prefix
    #       from labels (IOB format), return as a DataFrame
    en_df = df[df['language'] == 'en']
    rows = []
    for _, row in en_df.iterrows():
        ents = ner_pipeline(row['text'])
        merged_ents = []
        for ent in ents:
            if ent['word'].startswith('##'):
                if merged_ents:
                    merged_ents[-1]['word'] += ent['word'][2:]
                    merged_ents[-1]['end'] = ent['end']
            else:
                merged_ents.append(ent.copy())
                
        for ent in merged_ents:
            label = ent['entity']
            if label.startswith('B-') or label.startswith('I-'):
                label = label[2:]
            
            rows.append({
                'text_id': row['id'],
                'entity_text': ent['word'],
                'entity_label': label,
                'start_char': ent['start'],
                'end_char': ent['end']
            })
            
    return pd.DataFrame(rows, columns=['text_id', 'entity_text', 'entity_label', 'start_char', 'end_char'])


def compare_ner_outputs(spacy_df, hf_df):
    """Compare entity extraction results from spaCy and Hugging Face.

    Args:
        spacy_df: DataFrame of spaCy entities (from extract_spacy_entities).
        hf_df: DataFrame of HF entities (from extract_hf_entities).

    Returns:
        Dictionary with keys:
          'spacy_counts': dict of entity_label -> count for spaCy
          'hf_counts': dict of entity_label -> count for HF
          'total_spacy': int total entities from spaCy
          'total_hf': int total entities from HF
          'both': set of (text_id, entity_text) tuples found by both systems
          'spacy_only': set of (text_id, entity_text) tuples found only by spaCy
          'hf_only': set of (text_id, entity_text) tuples found only by HF
    """
    # TODO: Count entities per label for each system, compute totals,
    #       and derive the three overlap sets by matching on
    #       (text_id, entity_text)
    spacy_tuples = set(zip(spacy_df['text_id'], spacy_df['entity_text']))
    hf_tuples = set(zip(hf_df['text_id'], hf_df['entity_text']))
    
    return {
        'spacy_counts': spacy_df['entity_label'].value_counts().to_dict() if not spacy_df.empty else {},
        'hf_counts': hf_df['entity_label'].value_counts().to_dict() if not hf_df.empty else {},
        'total_spacy': len(spacy_df),
        'total_hf': len(hf_df),
        'both': spacy_tuples.intersection(hf_tuples),
        'spacy_only': spacy_tuples - hf_tuples,
        'hf_only': hf_tuples - spacy_tuples
    }


def evaluate_ner(predicted_df, gold_df):
    """Evaluate NER predictions against gold-standard annotations.

    Computes entity-level precision, recall, and F1. An entity is a
    true positive if both the entity text and label match a gold entry
    for the same text_id.

    Important: filter `predicted_df` to the set of text_ids in
    `gold_df` before counting. Predictions on texts that have no gold
    annotations cannot be true positives — counting them as false
    positives produces misleading order-of-magnitude precision drops
    on a sparse gold standard.

    Args:
        predicted_df: DataFrame with columns text_id, entity_text,
                      entity_label.
        gold_df: DataFrame with columns text_id, entity_text,
                 entity_label.

    Returns:
        Dictionary with keys: 'precision', 'recall', 'f1' (floats 0-1).
    """
    # TODO: Filter predicted_df to gold_df['text_id'].unique();
    #       match remaining predictions to gold entities by text_id +
    #       entity_text + entity_label, compute precision/recall/F1
    gold_ids = gold_df['text_id'].unique()
    predicted_df = predicted_df[predicted_df['text_id'].isin(gold_ids)]
    
    pred_set = set(zip(predicted_df['text_id'], predicted_df['entity_text'], predicted_df['entity_label']))
    gold_set = set(zip(gold_df['text_id'], gold_df['entity_text'], gold_df['entity_label']))
    
    tp = len(pred_set.intersection(gold_set))
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {'precision': float(precision), 'recall': float(recall), 'f1': float(f1)}


def extract_multilingual_entities(df, multilingual_nlp):
    """Extract named entities from Arabic-language texts using a
    multilingual spaCy model.

    Run the *English* spaCy model on Arabic text and you will see
    garbage output — `en_core_web_sm` is English-only and produces
    spurious or empty results on non-English scripts. The fix is a
    multilingual model (`xx_ent_wiki_sm`) that was trained on the
    multilingual Wikipedia entity dataset and handles Arabic, Chinese,
    French, and many other languages.

    Args:
        df: DataFrame with columns id, text, language, ...
        multilingual_nlp: A loaded spaCy multilingual Language object
            (e.g., `xx_ent_wiki_sm`).

    Returns:
        DataFrame with columns: text_id, entity_text, entity_label,
        start_char, end_char.
    """
    # TODO: Filter df to Arabic rows (language == 'ar'), process each
    #       text with multilingual_nlp, collect entities into rows,
    #       return as a DataFrame. Use the same column structure as
    #       extract_spacy_entities and extract_hf_entities.
    ar_df = df[df['language'] == 'ar']
    rows = []
    for _, row in ar_df.iterrows():
        doc = multilingual_nlp(row['text'])
        for ent in doc.ents:
            rows.append({
                'text_id': row['id'],
                'entity_text': ent.text,
                'entity_label': ent.label_,
                'start_char': ent.start_char,
                'end_char': ent.end_char
            })
    return pd.DataFrame(rows, columns=['text_id', 'entity_text', 'entity_label', 'start_char', 'end_char'])


if __name__ == "__main__":
    # Load spaCy and HF models once, reuse across functions
    nlp = spacy.load("en_core_web_sm")
    hf_ner = hf_pipeline("ner", model="dslim/bert-base-NER")
    multilingual_nlp = spacy.load("xx_ent_wiki_sm")

    # Load and explore
    df = load_data()
    if df is not None:
        summary = explore_data(df)
        if summary is not None:
            print(f"Shape: {summary['shape']}")
            print(f"Languages: {summary['lang_counts']}")
            print(f"Categories: {summary['category_counts']}")
            print(f"Text length (words): {summary['text_length_stats']}")

        # Preprocess a sample to verify your function
        sample_row = df[df["language"] == "en"].iloc[0]
        sample_tokens = preprocess_text(sample_row["text"], nlp)
        if sample_tokens is not None:
            print(f"\nSample preprocessed tokens: {sample_tokens[:10]}")

        # spaCy NER across the English corpus
        spacy_entities = extract_spacy_entities(df, nlp)
        if spacy_entities is not None:
            print(f"\nspaCy entities: {len(spacy_entities)} total")

        # HF NER across the English corpus
        hf_entities = extract_hf_entities(df, hf_ner)
        if hf_entities is not None:
            print(f"HF entities: {len(hf_entities)} total")

        # Compare the two systems
        if spacy_entities is not None and hf_entities is not None:
            comparison = compare_ner_outputs(spacy_entities, hf_entities)
            if comparison is not None:
                print(f"\nBoth systems agreed on {len(comparison['both'])} entities")
                print(f"spaCy-only: {len(comparison['spacy_only'])}")
                print(f"HF-only: {len(comparison['hf_only'])}")

        # Evaluate against gold standard
        gold = pd.read_csv("data/gold_entities.csv")
        if spacy_entities is not None:
            metrics = evaluate_ner(spacy_entities, gold)
            if metrics is not None:
                print(f"\nspaCy evaluation: {metrics}")
                
        if hf_entities is not None:
            metrics = evaluate_ner(hf_entities, gold)
            if metrics is not None:
                print(f"HF evaluation: {metrics}")

        # Task 7: Arabic NER with multilingual model
        arabic_entities = extract_multilingual_entities(df, multilingual_nlp)
        if arabic_entities is not None:
            print(f"\nArabic entities (multilingual model): {len(arabic_entities)} total")
