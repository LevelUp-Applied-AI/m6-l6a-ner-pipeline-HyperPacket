import pandas as pd
import pytest

def calculate_metrics(tp, fp, fn):
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1

class CustomNEREvaluator:
    def __init__(self, gold_df, pred_df):
        self.gold_df = gold_df
        # filter to gold
        self.gold_ids = self.gold_df['text_id'].unique()
        self.pred_df = pred_df[pred_df['text_id'].isin(self.gold_ids)]
        
    def exact_match(self):
        gold_set = set(zip(self.gold_df['text_id'], self.gold_df['entity_text'], self.gold_df['entity_label']))
        pred_set = set(zip(self.pred_df['text_id'], self.pred_df['entity_text'], self.pred_df['entity_label']))
        
        tp = len(pred_set.intersection(gold_set))
        fp = len(pred_set - gold_set)
        fn = len(gold_set - pred_set)
        
        return calculate_metrics(tp, fp, fn)

    def type_agnostic_match(self):
        gold_set = set(zip(self.gold_df['text_id'], self.gold_df['entity_text'], self.gold_df['start_char'], self.gold_df['end_char']))
        pred_set = set(zip(self.pred_df['text_id'], self.pred_df['entity_text'], self.pred_df['start_char'], self.pred_df['end_char']))
        
        tp = len(pred_set.intersection(gold_set))
        fp = len(pred_set - gold_set)
        fn = len(gold_set - pred_set)
        
        return calculate_metrics(tp, fp, fn)

    def partial_match(self):
        # overlapping spans count as partial credit
        # we check if text_id matches and span overlaps
        tp, fp, fn = 0, 0, 0
        matched_gold = set()
        matched_pred = set()
        
        for p_idx, p_row in self.pred_df.iterrows():
            g_cands = self.gold_df[self.gold_df['text_id'] == p_row['text_id']]
            found = False
            for g_idx, g_row in g_cands.iterrows():
                # overlap condition: max(start1, start2) < min(end1, end2)
                overlap = max(p_row['start_char'], g_row['start_char']) < min(p_row['end_char'], g_row['end_char'])
                if overlap:
                    found = True
                    matched_gold.add(g_idx)
                    break
            
            if found:
                matched_pred.add(p_idx)
        
        tp = len(matched_pred)
        fp = len(self.pred_df) - len(matched_pred)
        fn = len(self.gold_df) - len(matched_gold)
        
        return calculate_metrics(tp, fp, fn)

    def error_analysis(self):
        # categorize errors: boundary error, type error, missing entity, spurious entity
        errors = {'boundary': 0, 'type': 0, 'missing': 0, 'spurious': 0}
        
        matched_gold = set()
        matched_pred = set()
        
        # 1. Exact match
        for p_idx, p_row in self.pred_df.iterrows():
            g_cands = self.gold_df[self.gold_df['text_id'] == p_row['text_id']]
            for g_idx, g_row in g_cands.iterrows():
                if g_idx in matched_gold:
                    continue
                if (p_row['start_char'] == g_row['start_char'] and 
                    p_row['end_char'] == g_row['end_char'] and 
                    p_row['entity_label'] == g_row['entity_label']):
                    matched_gold.add(g_idx)
                    matched_pred.add(p_idx)
                    break
                    
        # 2. Type error (span matches, label differs)
        for p_idx, p_row in self.pred_df.iterrows():
            if p_idx in matched_pred:
                continue
            g_cands = self.gold_df[self.gold_df['text_id'] == p_row['text_id']]
            for g_idx, g_row in g_cands.iterrows():
                if g_idx in matched_gold:
                    continue
                if p_row['start_char'] == g_row['start_char'] and p_row['end_char'] == g_row['end_char']:
                    matched_gold.add(g_idx)
                    matched_pred.add(p_idx)
                    errors['type'] += 1
                    break
                    
        # 3. Boundary error (span overlaps, regardless of label)
        for p_idx, p_row in self.pred_df.iterrows():
            if p_idx in matched_pred:
                continue
            g_cands = self.gold_df[self.gold_df['text_id'] == p_row['text_id']]
            for g_idx, g_row in g_cands.iterrows():
                if g_idx in matched_gold:
                    continue
                overlap = max(p_row['start_char'], g_row['start_char']) < min(p_row['end_char'], g_row['end_char'])
                if overlap:
                    matched_gold.add(g_idx)
                    matched_pred.add(p_idx)
                    errors['boundary'] += 1
                    break
                    
        # 4. Spurious (in pred, not matched to gold)
        errors['spurious'] = len(self.pred_df) - len(matched_pred)
        
        # 5. Missing (in gold, not matched to pred)
        errors['missing'] = len(self.gold_df) - len(matched_gold)
        
        return errors

# Pytest Tests
def test_empty_predictions():
    gold = pd.DataFrame([{'text_id': 1, 'entity_text': 'IPCC', 'entity_label': 'ORG', 'start_char': 0, 'end_char': 4}])
    pred = pd.DataFrame(columns=['text_id', 'entity_text', 'entity_label', 'start_char', 'end_char'])
    
    evaluator = CustomNEREvaluator(gold, pred)
    p, r, f1 = evaluator.exact_match()
    assert p == 0.0 and r == 0.0 and f1 == 0.0
    
    errors = evaluator.error_analysis()
    assert errors['missing'] == 1
    assert sum(errors.values()) == 1

def test_empty_gold():
    gold = pd.DataFrame(columns=['text_id', 'entity_text', 'entity_label', 'start_char', 'end_char'])
    pred = pd.DataFrame([{'text_id': 1, 'entity_text': 'IPCC', 'entity_label': 'ORG', 'start_char': 0, 'end_char': 4}])
    
    evaluator = CustomNEREvaluator(gold, pred)
    p, r, f1 = evaluator.exact_match()
    assert p == 0.0 and r == 0.0 and f1 == 0.0
    
    # All predictions are filtered out because they don't match any gold text_id
    errors = evaluator.error_analysis()
    assert errors['spurious'] == 0
    
def test_exact_match_perfect():
    gold = pd.DataFrame([{'text_id': 1, 'entity_text': 'IPCC', 'entity_label': 'ORG', 'start_char': 0, 'end_char': 4}])
    pred = pd.DataFrame([{'text_id': 1, 'entity_text': 'IPCC', 'entity_label': 'ORG', 'start_char': 0, 'end_char': 4}])
    
    evaluator = CustomNEREvaluator(gold, pred)
    p, r, f1 = evaluator.exact_match()
    assert p == 1.0 and r == 1.0 and f1 == 1.0

def test_type_error():
    gold = pd.DataFrame([{'text_id': 1, 'entity_text': 'IPCC', 'entity_label': 'ORG', 'start_char': 0, 'end_char': 4}])
    pred = pd.DataFrame([{'text_id': 1, 'entity_text': 'IPCC', 'entity_label': 'PER', 'start_char': 0, 'end_char': 4}])
    
    evaluator = CustomNEREvaluator(gold, pred)
    p, r, f1 = evaluator.exact_match()
    assert p == 0.0 and r == 0.0
    
    errors = evaluator.error_analysis()
    assert errors['type'] == 1
    assert sum(errors.values()) == 1

def test_boundary_error():
    gold = pd.DataFrame([{'text_id': 1, 'entity_text': 'the IPCC', 'entity_label': 'ORG', 'start_char': 0, 'end_char': 8}])
    pred = pd.DataFrame([{'text_id': 1, 'entity_text': 'IPCC', 'entity_label': 'ORG', 'start_char': 4, 'end_char': 8}])
    
    evaluator = CustomNEREvaluator(gold, pred)
    errors = evaluator.error_analysis()
    assert errors['boundary'] == 1
    assert errors['missing'] == 0
    assert errors['spurious'] == 0

if __name__ == "__main__":
    # Example usage
    gold = pd.read_csv("data/gold_entities.csv")
    pred = gold.copy()
    pred.loc[0, 'entity_label'] = 'WRONG' # Type error
    pred.loc[1, 'start_char'] += 1 # Boundary error
    pred = pred.drop(2) # Missing
    pred = pd.concat([pred, pd.DataFrame([{'text_id': 1, 'entity_text': 'fake', 'entity_label': 'ORG', 'start_char': 100, 'end_char': 104}])]) # Spurious
    
    evaluator = CustomNEREvaluator(gold, pred)
    print("Exact match:", evaluator.exact_match())
    print("Type agnostic:", evaluator.type_agnostic_match())
    print("Partial match:", evaluator.partial_match())
    print("Error analysis:", evaluator.error_analysis())
