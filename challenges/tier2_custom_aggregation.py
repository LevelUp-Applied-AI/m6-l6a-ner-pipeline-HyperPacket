import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from itertools import combinations
from collections import defaultdict
import spacy
import math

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
                'category': row['category']
            })
    return pd.DataFrame(rows)

# Entity Normalization mapping
NORMALIZATION_MAP = {
    "United Nations": "UN",
    "U.N.": "UN",
    "United Nations Environment Programme": "UNEP",
    "UNFCCC": "UNFCCC",
    "COP28": "COP28",
    "COP 28": "COP28",
    "Intergovernmental Panel on Climate Change": "IPCC"
}

def normalize_entity(text):
    for k, v in NORMALIZATION_MAP.items():
        if text.strip() == k:
            return v
    return text.strip()

def custom_aggregation():
    df = load_data()
    nlp = spacy.load("en_core_web_sm")
    
    ents_df = extract_spacy_entities(df, nlp)
    ents_df['normalized_text'] = ents_df['entity_text'].apply(normalize_entity)
    
    # Compute Entity Co-occurrence
    co_occurrences = defaultdict(int)
    grouped = ents_df.groupby('text_id')
    
    for text_id, group in grouped:
        # unique entities per text
        unique_entities = group['normalized_text'].unique()
        for pair in combinations(sorted(unique_entities), 2):
            co_occurrences[pair] += 1
            
    # TF-IDF style importance (TF: frequency in category, IDF: inverse document frequency across categories)
    # We treat categories as documents for TF-IDF
    cat_grouped = ents_df.groupby(['category', 'normalized_text']).size().reset_index(name='tf')
    categories_count = len(df['category'].unique())
    
    # Document frequency = number of categories the entity appears in
    df_counts = ents_df.groupby('normalized_text')['category'].nunique().reset_index(name='df')
    
    merged = pd.merge(cat_grouped, df_counts, on='normalized_text')
    merged['idf'] = merged['df'].apply(lambda x: math.log(categories_count / (1 + x)))
    merged['tfidf'] = merged['tf'] * merged['idf']
    
    top_tfidf = merged.sort_values('tfidf', ascending=False).head(20)
    print("Top entities by TF-IDF per category:")
    print(top_tfidf[['category', 'normalized_text', 'tfidf']])
    
    # Network visualization of top 20 co-occurrences
    sorted_co_occurrences = sorted(co_occurrences.items(), key=lambda x: x[1], reverse=True)[:20]
    
    G = nx.Graph()
    for (u, v), weight in sorted_co_occurrences:
        G.add_edge(u, v, weight=weight)
        
    plt.figure(figsize=(12, 8))
    pos = nx.spring_layout(G, k=0.5)
    
    edges = G.edges()
    weights = [G[u][v]['weight'] for u,v in edges]
    
    nx.draw_networkx_nodes(G, pos, node_size=700, node_color='skyblue', alpha=0.8)
    nx.draw_networkx_edges(G, pos, width=weights, alpha=0.5, edge_color='gray')
    nx.draw_networkx_labels(G, pos, font_size=10, font_family='sans-serif')
    
    plt.title('Top 20 Entity Co-occurrences')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig('challenges/tier2_network_viz.png')
    print("Saved network visualization to challenges/tier2_network_viz.png")

if __name__ == "__main__":
    custom_aggregation()
