import pandas as pd
import spacy
import matplotlib.pyplot as plt
import seaborn as sns

def load_data(filepath="data/climate_articles.csv"):
    return pd.read_csv(filepath)

def extract_spacy_entities(df, nlp):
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
                'end_char': ent.end_char,
                'category': row['category']
            })
    return pd.DataFrame(rows)

def analyze_categories():
    df = load_data()
    nlp = spacy.load("en_core_web_sm")
    
    ents_df = extract_spacy_entities(df, nlp)
    
    # Compute entity counts by label for each category
    counts = ents_df.groupby(['category', 'entity_label']).size().unstack(fill_value=0)
    
    # Compute NER precision and recall per category using gold standard
    gold = pd.read_csv("data/gold_entities.csv")
    
    # We need to map text_id to category for gold texts
    id_to_cat = dict(zip(df['id'], df['category']))
    gold['category'] = gold['text_id'].map(id_to_cat)
    
    categories = ents_df['category'].unique()
    metrics = {}
    for cat in categories:
        cat_gold = gold[gold['category'] == cat]
        if cat_gold.empty:
            continue
            
        cat_pred = ents_df[ents_df['category'] == cat]
        
        gold_ids = cat_gold['text_id'].unique()
        cat_pred_filtered = cat_pred[cat_pred['text_id'].isin(gold_ids)]
        
        pred_set = set(zip(cat_pred_filtered['text_id'], cat_pred_filtered['entity_text'], cat_pred_filtered['entity_label']))
        gold_set = set(zip(cat_gold['text_id'], cat_gold['entity_text'], cat_gold['entity_label']))
        
        tp = len(pred_set.intersection(gold_set))
        fp = len(pred_set - gold_set)
        fn = len(gold_set - pred_set)
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        metrics[cat] = {'precision': precision, 'recall': recall, 'f1': f1}
    
    print("Metrics per category:")
    for cat, m in metrics.items():
        print(f"{cat}: precision={m['precision']:.3f}, recall={m['recall']:.3f}, f1={m['f1']:.3f}")
        
    # Produce heatmap
    plt.figure(figsize=(12, 8))
    sns.heatmap(counts, annot=True, fmt="d", cmap="YlGnBu")
    plt.title('Entity Type Distribution by Category')
    plt.ylabel('Category')
    plt.xlabel('Entity Type')
    plt.tight_layout()
    plt.savefig("challenges/tier1_category_distribution.png")
    print("Saved heatmap to challenges/tier1_category_distribution.png")
    
if __name__ == "__main__":
    analyze_categories()
