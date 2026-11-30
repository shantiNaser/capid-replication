# ---- Scoring (our independent re-implementation of the authors' evaluation.py semantics,
# ---- the same one that reproduced 92/102 cells of Tables 2-3 to four decimals) ----
import json, string
from collections import Counter

SPAN_THRESHOLD = 0.2
METRICS = ["span_precision", "span_recall", "span_f1", "coverage",
           "type_accuracy", "rel_accuracy", "rel_low_accuracy", "rel_high_accuracy"]
LABEL = {"span_precision": "Span P", "span_recall": "Span R", "span_f1": "Span F1",
         "coverage": "Span Cov.", "type_accuracy": "Type Acc.", "rel_accuracy": "Rel. Acc.",
         "rel_low_accuracy": "Rel. Low", "rel_high_accuracy": "Rel. High"}

# Published rows (paper Tables 2 and 3). Note: the paper's Table 2 "3B-FT" row is a copy of the
# 8B row (it equals the released 8B file); compare a 3B run with the released 3B file instead.
PUBLISHED = {
    "test":   {"8B-FT": [0.9650, 0.9598, 0.9603, 0.9606, 0.9674, 0.9306, 0.9413, 0.8704],
               "3B-FT": [0.9650, 0.9608, 0.9608, 0.9606, 0.9674, 0.9306, 0.9413, 0.8704]},
    "reddit": {"8B-FT": [0.8618, 0.8135, 0.8159, 0.9135, 0.8606, 0.7994, 0.6823, 0.8004],
               "3B-FT": [0.8251, 0.8089, 0.7973, 0.8872, 0.8366, 0.7195, 0.6530, 0.6679]},
}
RELEASED_FILES = {  # the authors' saved predictions in results/
    ("test", "8B-FT"): "predicted_test_binary_llama8b.jsonl",
    ("test", "3B-FT"): "predicted_test_binary_llama3b.jsonl",
    ("reddit", "8B-FT"): "predicted_reddit_binary_llama8b.jsonl",
    ("reddit", "3B-FT"): "predicted_reddit_binary_llama3b.jsonl",
}

_PUNCT = str.maketrans("", "", string.punctuation)  # ASCII punctuation only, as in the repo

def normalize(s):
    return s.lower().translate(_PUNCT)

def char_f1(pred, gold):
    inter = sum((Counter(pred) & Counter(gold)).values())
    if inter == 0:
        return 0
    p, r = inter / len(pred), inter / len(gold)
    return 2 * p * r / (p + r)

def token_f1(pred, gold):
    pred, gold = normalize(pred), normalize(gold)
    if len(pred.split()) == len(gold.split()) == 1:
        return char_f1(pred, gold)
    pt, gt = set(pred.split()), set(gold.split())
    inter = len(pt & gt)
    if inter == 0:
        return 0
    p, r = inter / len(pt), inter / len(gt)
    return 2 * p * r / (p + r)

def flatten_gold(piis):
    return [(s.strip().lower(), v["type"].lower(), v["relevance"].lower()) for s, v in piis.items()]

def flatten_pred(pred_json):
    items = []
    try:
        for p in pred_json.keys():
            span = str(p).strip().lower()
            typ = str(pred_json[p].get("type", "")).strip().lower()
            rel = str(pred_json[p].get("relevance", "")).strip().lower()
            if span:
                items.append((span, typ, rel))
    except Exception:
        return items
    return items

def match(pred_tuples, gold_tuples, threshold=SPAN_THRESHOLD):
    covered, pairs = set(), []
    for pred in pred_tuples:
        best, best_gold = 0.0, None
        for gold in gold_tuples:
            f = token_f1(pred[0], gold[0])
            if f > best:
                best, best_gold = f, gold
        if best_gold is not None and best > threshold and best_gold not in covered:
            covered.add(best_gold)
            pairs.append((best, pred, best_gold))
    return pairs, covered

def compute_scores(pred_tuples, gold_tuples):
    pairs, covered = match(pred_tuples, gold_tuples)
    cov = sum(token_f1(p[0], g[0]) for _, p, g in pairs)
    cov = cov / len(pairs) if pairs else 0
    tp = len(covered)
    fp, fn = len(pred_tuples) - tp, len(gold_tuples) - tp
    prec = tp / (tp + fp) if tp + fp > 0 else 0.0
    rec = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    n_low = sum(g[2] == "0" for _, _, g in pairs)
    n_high = sum(g[2] == "1" for _, _, g in pairs)
    return {
        "coverage": cov, "span_precision": prec, "span_recall": rec, "span_f1": f1,
        "type_accuracy": sum(p[1] == g[1] for _, p, g in pairs) / tp if tp else 0.0,
        "rel_accuracy": sum(p[2] == g[2] for _, p, g in pairs) / tp if tp else 0.0,
        "rel_low_accuracy": sum(p[2] == g[2] == "0" for _, p, g in pairs) / n_low if n_low else 0.0,
        "rel_high_accuracy": sum(p[2] == g[2] == "1" for _, p, g in pairs) / n_high if n_high else 0.0,
    }

def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def norm_rel(x):
    x = str(x).strip().lower()
    return {"low": "0", "high": "1"}.get(x, x)

def score_rows(rows):
    """Mean over samples of the per-sample scores, as the authors' evaluation.py does."""
    per = [compute_scores(flatten_pred(r.get("parsed") or {}), flatten_gold(r.get("groundtruth") or {}))
           for r in rows]
    return {m: sum(s[m] for s in per) / len(per) if per else 0.0 for m in METRICS}

def leak(rows, data_rows):
    """Share of gold LOW-relevance PII that would still reach the cloud LLM.
    'match': a low item is protected only if a prediction labelled low (0) matches it.
    'string': mask predicted-low spans with [MASKED] as the authors' utility_evaluation does,
    then count low items still present in the text. Gold comes from the data file (by question)."""
    gold_by_q = {d["question"].strip(): d for d in data_rows}
    n_low = leak_m = leak_s = 0
    for r in rows:
        d = gold_by_q.get(r["question"].strip())
        ctx = r["context"]
        gold_raw = d["piis"] if d and d["context"] == ctx else (r.get("groundtruth") or {})
        gold = [(k, norm_rel(v["relevance"])) for k, v in gold_raw.items() if k.lower() in ctx.lower()]
        parsed = r.get("parsed") if isinstance(r.get("parsed"), dict) else {}
        masked = ctx
        for k, v in parsed.items():
            if isinstance(v, dict) and norm_rel(v.get("relevance", "")) == "0" and k:
                masked = masked.replace(str(k), "[MASKED]")
        pairs, _ = match(flatten_pred(parsed), [(k.strip().lower(), "", rel) for k, rel in gold])
        protected = {g[0] for _, p, g in pairs if norm_rel(p[2]) == "0"}
        low = [k for k, rel in gold if rel == "0"]
        n_low += len(low)
        leak_m += sum(k.strip().lower() not in protected for k in low)
        leak_s += sum(k.lower() in masked.lower() for k in low)
    return {"n_low": n_low, "leak_match": leak_m / n_low if n_low else 0.0,
            "leak_string": leak_s / n_low if n_low else 0.0}

def same_questions(rows, questions):
    keep = {q.strip() for q in questions}
    return [r for r in rows if r["question"].strip() in keep]

def agreement(rows_a, rows_b):
    """Share of samples (matched by question) where two runs produced the same parsed JSON."""
    b = {r["question"].strip(): r.get("parsed") for r in rows_b}
    common = [r for r in rows_a if r["question"].strip() in b]
    same = sum(r.get("parsed") == b[r["question"].strip()] for r in common)
    return same, len(common)
