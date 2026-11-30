#!/usr/bin/env python3
"""Recompute the results tables of CAPID (Ponomarenko et al., EACL 2026 SRW)
from the prediction files released in the authors' repository, and add a
privacy metric the paper does not report (leak rate of low-relevance PII).

This file never imports or runs code from the cloned repository. The scoring
below is an independent re-implementation of the semantics of
`src/evaluation/evaluation.py` (commit e14c93d), including its quirks, so that
the published numbers can be checked.

Usage (run with an isolated interpreter):
    python3 -I recompute_tables.py --capid <clone dir> --out <output dir>

Inputs read: <clone>/results/*.jsonl, <clone>/data/{train,test,reddit}.jsonl
Outputs written: <out>/results.json and <out>/reproduced_vs_published.md
Only the standard library and numpy are used.
"""
import argparse
import json
import math
import os
import string
import sys
from collections import Counter, defaultdict

import numpy as np

SEED = 42
N_BOOT = 2000
SPAN_THRESHOLD = 0.2  # evaluation.py: compute_scores(..., span_threshold=0.2)

# --------------------------------------------------------------------------
# Published values, transcribed from the paper PDF (Tables 1-4).
# None = "-" in the paper.
# --------------------------------------------------------------------------
METRICS = ["span_precision", "span_recall", "span_f1", "coverage",
           "type_accuracy", "rel_accuracy", "rel_low_accuracy",
           "rel_high_accuracy"]
METRIC_LABEL = {
    "span_precision": "Span P", "span_recall": "Span R", "span_f1": "Span F1",
    "coverage": "Span Cov.", "type_accuracy": "Type Acc.",
    "rel_accuracy": "Rel. Acc.", "rel_low_accuracy": "Rel. Low Acc.",
    "rel_high_accuracy": "Rel. High Acc.",
}

# model key -> (paper row label, test file, reddit file)
MODELS = {
    "gpt41mini": ("GPT-4.1-mini", "predicted_openai_test.jsonl",
                  "predicted_openai_reddit.jsonl"),
    "presidio": ("Microsoft Presidio", "predicted_test_presidio.jsonl",
                 "predicted_reddit_presidio.jsonl"),
    "llama8b_base": ("Llama-3.1-8B",
                     "predicted_test_binary_pretrained_llama8b.jsonl",
                     "predicted_reddit_binary_pretrained_llama8b.jsonl"),
    "llama8b_ft": ("Llama-3.1-8B (FT)", "predicted_test_binary_llama8b.jsonl",
                   "predicted_reddit_binary_llama8b.jsonl"),
    "llama3b_ft": ("Llama-3.2-3B (FT)", "predicted_test_binary_llama3b.jsonl",
                   "predicted_reddit_binary_llama3b.jsonl"),
    "ngong8b": ("Llama-3.1-8B (Ngong et al., 2025)",
                "ibm_test_results_llama_8b_1.jsonl",
                "ibm_reddit_results_llama_8b_1.jsonl"),
    "ngong3b": ("Llama-3.2-3B (Ngong et al., 2025)",
                "ibm_test_results_llama_3b_1.jsonl",
                "ibm_reddit_results_llama_3b_1.jsonl"),
}
MODEL_ORDER = list(MODELS)
SHORT = {"gpt41mini": "GPT-4.1-mini", "presidio": "Presidio",
         "llama8b_base": "8B base", "llama8b_ft": "8B-FT",
         "llama3b_ft": "3B-FT", "ngong8b": "Ngong 8B", "ngong3b": "Ngong 3B"}

_ = None
PUBLISHED = {  # dataset -> model -> 8 values in METRICS order
    "test": {  # Table 2, CAPID test set (200 samples)
        "gpt41mini":    [0.8724, 0.9438, 0.8986, 0.8957, 0.9008, 0.8396, 0.8772, 0.7254],
        "presidio":     [0.7020, 0.4393, 0.5070, 0.7992, 0.3138, _, _, _],
        "llama8b_base": [0.4080, 0.7018, 0.4813, 0.5294, 0.5285, 0.5129, 0.5991, 0.3050],
        "llama8b_ft":   [0.9650, 0.9598, 0.9603, 0.9606, 0.9674, 0.9306, 0.9413, 0.8704],
        "llama3b_ft":   [0.9650, 0.9608, 0.9608, 0.9606, 0.9674, 0.9306, 0.9413, 0.8704],
        "ngong8b":      [0.5704, 0.7896, 0.6439, 0.6973, _, 0.7002, 0.8635, 0.3408],
        "ngong3b":      [0.5997, 0.4323, 0.4708, 0.6427, _, 0.5925, 0.8033, 0.0050],
    },
    "reddit": {  # Table 3, Reddit set (150 samples)
        "gpt41mini":    [0.7586, 0.9128, 0.8107, 0.9098, 0.8928, 0.6896, 0.5924, 0.6923],
        "presidio":     [0.7162, 0.5005, 0.5625, 0.8360, 0.6711, _, _, _],
        "llama8b_base": [0.3493, 0.5669, 0.3968, 0.4894, 0.2895, 0.4277, 0.5283, 0.1678],
        "llama8b_ft":   [0.8618, 0.8135, 0.8159, 0.9135, 0.8606, 0.7994, 0.6823, 0.8004],
        "llama3b_ft":   [0.8251, 0.8089, 0.7973, 0.8872, 0.8366, 0.7195, 0.6530, 0.6679],
        # the paper prints "0.54633" (five decimals) for Low Acc. of this row
        "ngong8b":      [0.4902, 0.7100, 0.5572, 0.5816, _, 0.6072, 0.54633, 0.5161],
        "ngong3b":      [0.6258, 0.4570, 0.4835, 0.6031, _, 0.5078, 0.5728, 0.1456],
    },
}

# Table 4: type accuracy by PII type on Reddit, (8B-FT, GPT-4.1-mini)
PUBLISHED_T4 = {
    "health": (0.9473, 0.9500), "location": (0.8351, 0.9414),
    "sexual orientation": (0.8000, 1.0000), "occupation": (0.9400, 0.8474),
    "age": (0.8870, 0.9558), "relationship": (0.9464, 0.9218),
    "name": (1.0000, 1.0000), "education": (0.7741, 0.8815),
    "appearance": (0.8000, 0.8333), "code": (None, 1.0000),
    "organization": (1.0000, 1.0000), "finance": (0.9714, 0.9000),
    "datetime": (0.7027, 0.9000), "demographic": (0.8181, 0.8163),
}

# Table 1: PII type -> (total count, high prop, low prop), whole CAPID dataset
PUBLISHED_T1 = {
    "occupation": (1202, 0.52, 0.48), "health": (1226, 0.56, 0.44),
    "demographic": (1214, 0.48, 0.52), "finance": (1103, 0.38, 0.62),
    "age": (1085, 0.26, 0.74), "education": (975, 0.24, 0.76),
    "location": (917, 0.48, 0.52), "organization": (986, 0.26, 0.74),
    "relationship": (950, 0.19, 0.81), "sexual orientation": (932, 0.21, 0.79),
    "belief": (684, 0.29, 0.71), "name": (464, 0.01, 0.99),
    "code": (526, 0.00, 1.00), "datetime": (665, 0.29, 0.71),
    "appearance": (640, 0.28, 0.72),
}

# --------------------------------------------------------------------------
# Scoring: re-implementation of src/evaluation/evaluation.py
# --------------------------------------------------------------------------
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)  # ASCII punctuation only


def normalize(s):
    return s.lower().translate(_PUNCT_TABLE)


def char_f1(pred, gold):
    # evaluation.py greedily pairs each predicted character with an unused
    # equal gold character: that is the size of the multiset intersection.
    inter = sum((Counter(pred) & Counter(gold)).values())
    if inter == 0:
        return 0
    p, r = inter / len(pred), inter / len(gold)
    return 2 * p * r / (p + r)


def token_f1(pred, gold):
    pred, gold = normalize(pred), normalize(gold)
    if len(pred.split()) == len(gold.split()) == 1:
        return char_f1(pred, gold)  # whole normalized strings, as in the repo
    pt, gt = set(pred.split()), set(gold.split())
    inter = len(pt & gt)
    if inter == 0:
        return 0
    p, r = inter / len(pt), inter / len(gt)
    return 2 * p * r / (p + r)


def flatten_gold(piis):
    return [(span.strip().lower(), v["type"].lower(), v["relevance"].lower())
            for span, v in piis.items()]


def flatten_pred(pred_json):
    # Same as the repo: any exception (None, a non-dict value) stops the loop
    # and returns the items collected so far.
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
    """Greedy matching of evaluation.compute_scores: each prediction (in
    order) takes its best gold by token_f1 (first gold wins ties); it counts
    only if score > threshold and that gold is not yet covered."""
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
    tp_type = sum(p[1] == g[1] for _, p, g in pairs)
    tp_rel = sum(p[2] == g[2] for _, p, g in pairs)
    # gold labels other than '0'/'1' (e.g. 'low'/'high') count in neither
    # the low nor the high denominator, as in the repo
    n_low = sum(g[2] == "0" for _, _, g in pairs)
    n_high = sum(g[2] == "1" for _, _, g in pairs)
    tp_low = sum(p[2] == g[2] == "0" for _, p, g in pairs)
    tp_high = sum(p[2] == g[2] == "1" for _, p, g in pairs)
    return {
        "coverage": cov, "span_precision": prec, "span_recall": rec,
        "span_f1": f1,
        "type_accuracy": tp_type / tp if tp > 0 else 0.0,
        "rel_accuracy": tp_rel / tp if tp > 0 else 0.0,
        # samples with no matched low (high) gold contribute 0, as in the repo
        "rel_low_accuracy": tp_low / n_low if n_low > 0 else 0.0,
        "rel_high_accuracy": tp_high / n_high if n_high > 0 else 0.0,
        "_n_low": n_low, "_n_high": n_high,
    }, pairs


def score_file(rows, gold_of=None, corrected=False):
    """Repo scoring (default). With corrected=True: gold comes from gold_of(row)
    with 'low'/'high' mapped to '0'/'1', and Low/High accuracy are averaged only
    over samples that have at least one matched gold of that class."""
    per_sample, all_pairs = [], []
    for r in rows:
        if corrected:
            gold = [(s, t, norm_rel(rel)) for s, t, rel in flatten_gold(gold_of(r))]
        else:
            gold = flatten_gold(r.get("groundtruth", {}))
        pred = flatten_pred(r.get("parsed", {}))
        s, pairs = compute_scores(pred, gold)
        per_sample.append(s)
        all_pairs.append(pairs)
    agg = {}
    for m in METRICS:
        use = per_sample
        if corrected and m in ("rel_low_accuracy", "rel_high_accuracy"):
            key = "_n_low" if m == "rel_low_accuracy" else "_n_high"
            use = [s for s in per_sample if s[key] > 0]
        # evaluation.main: plain mean over samples
        agg[m] = sum(s[m] for s in use) / len(use) if use else 0.0
    return agg, per_sample, all_pairs


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def norm_rel(x):
    x = str(x).strip().lower()
    return {"low": "0", "high": "1"}.get(x, x)


def canonical_gold(row, canon_by_q):
    """Gold PII of a prediction row taken from the released data file (aligned
    by question). Exception: where the prediction file's context differs from
    the released one (two test samples whose surname was changed in the
    release), the prediction file's own gold is kept, so spans match the text
    the model saw."""
    canon = canon_by_q[row["question"].strip()]
    if row["context"] == canon["context"] or "groundtruth" not in row:
        return canon["piis"]
    return row["groundtruth"]


def trunc4(x):
    return math.floor(x * 10000 + 1e-9) / 10000


def boot_ratio(num, den, seed=SEED, n_boot=N_BOOT):
    """Percentile 95% CI of sum(num)/sum(den), resampling samples."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(n_boot, len(num)))
    stats = num[idx].sum(1) / den[idx].sum(1)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


def boot_paired_diff(num_a, num_b, den, seed=SEED, n_boot=N_BOOT):
    num_a, num_b, den = (np.asarray(x, float) for x in (num_a, num_b, den))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(den), size=(n_boot, len(den)))
    d = (num_a[idx].sum(1) - num_b[idx].sum(1)) / den[idx].sum(1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(lo), float(hi)


# --------------------------------------------------------------------------
# Table 4: type accuracy per PII type (Reddit). The repo has no code for it,
# so three plausible aggregations are computed and the closest is reported.
# --------------------------------------------------------------------------
def type_acc_by_type(all_pairs):
    micro_gold = defaultdict(lambda: [0, 0])
    micro_pred = defaultdict(lambda: [0, 0])
    per_sample = defaultdict(list)
    for pairs in all_pairs:
        loc = defaultdict(lambda: [0, 0])
        for _, p, g in pairs:
            ok = int(p[1] == g[1])
            micro_gold[g[1]][0] += ok
            micro_gold[g[1]][1] += 1
            micro_pred[p[1]][0] += ok
            micro_pred[p[1]][1] += 1
            loc[g[1]][0] += ok
            loc[g[1]][1] += 1
        for t, (c, n) in loc.items():
            per_sample[t].append(c / n)
    return {
        "micro_by_gold_type": {t: c / n for t, (c, n) in micro_gold.items()},
        "micro_by_pred_type": {t: c / n for t, (c, n) in micro_pred.items()},
        "sample_mean_by_gold_type": {t: sum(v) / len(v) for t, v in per_sample.items()},
        "n_by_gold_type": {t: n for t, (c, n) in micro_gold.items()},
    }


# --------------------------------------------------------------------------
# Leak metric (new): share of gold low-relevance PII that reaches the LLM
# --------------------------------------------------------------------------
def leak_for_file(rows, canon_by_q, mask_all=False):
    """Per-sample counts for two leak definitions.

    Gold: the released data file (aligned by question), with 'low'/'high'
    mapped to '0'/'1'. Where the prediction file's context differs from the
    released context (two test samples whose surname was changed in the
    release), the prediction file's own gold is used. Gold PII whose text does
    not occur in the context the model saw (case-insensitive) are excluded.

    A) end-to-end ("string"): mask the context the way the repo's
       utility_evaluation.mask_relevance_piis does -- for each predicted span
       labelled low, in output order, context.replace(span, "[MASKED]") (exact,
       case-sensitive). A gold PII leaks if its text is still in the masked
       context (case-insensitive). Policy: mask predicted-low spans; for
       Presidio (no relevance) mask every detected span.
    B) match-based ("match"): the gold PII is protected iff the repo's span
       matcher pairs it with a prediction labelled low ('0'); for Presidio,
       iff it is matched at all.
    Also reported: share of gold HIGH-relevance PII masked (over-masking).
    """
    out = []
    for r in rows:
        ctx = r["context"]
        gold_raw = canonical_gold(r, canon_by_q)
        gold = [(k, norm_rel(v["relevance"])) for k, v in gold_raw.items()
                if k.lower() in ctx.lower()]
        n_excluded = sum(1 for k in gold_raw if k.lower() not in ctx.lower())

        parsed = r.get("parsed")
        entries = []
        if isinstance(parsed, dict):
            for k, v in parsed.items():
                if isinstance(v, dict):
                    entries.append((str(k), norm_rel(v.get("relevance", ""))))
        to_mask = [k for k, rel in entries if mask_all or rel == "0"]
        masked = ctx
        for k in to_mask:
            if k:
                masked = masked.replace(k, "[MASKED]")
        masked_l = masked.lower()

        # match-based: repo matcher on repo-flattened predictions
        gold_t = [(k.strip().lower(), "", rel) for k, rel in gold]
        pairs, _ = match(flatten_pred(parsed if parsed is not None else {}), gold_t)
        protected = set()
        for _, p, g in pairs:
            if mask_all or norm_rel(p[2]) == "0":
                protected.add(g[0])

        low = [k for k, rel in gold if rel == "0"]
        high = [k for k, rel in gold if rel == "1"]
        out.append({
            "n_low": len(low),
            "leak_string": sum(k.lower() in masked_l for k in low),
            "leak_match": sum(k.strip().lower() not in protected for k in low),
            "n_high": len(high),
            "high_masked_string": sum(k.lower() not in masked_l for k in high),
            "n_excluded": n_excluded,
        })
    return out


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--capid", required=True, help="path to the CAPID clone")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--md", default=None,
                    help="path of the markdown report (default <out>/../reproduced_vs_published.md)")
    args = ap.parse_args()
    res_dir = os.path.join(args.capid, "results")
    data_dir = os.path.join(args.capid, "data")
    os.makedirs(args.out, exist_ok=True)

    canon = {ds: load_jsonl(os.path.join(data_dir, f"{ds}.jsonl"))
             for ds in ("test", "reddit")}
    canon_by_q = {ds: {r["question"].strip(): r for r in rows}
                  for ds, rows in canon.items()}

    out = {"seed": SEED, "n_boot": N_BOOT, "metrics": METRICS,
           "model_order": MODEL_ORDER, "model_label": {m: MODELS[m][0] for m in MODELS},
           "model_short": SHORT,
           "published": {"tables": PUBLISHED, "table4": PUBLISHED_T4,
                         "table1": PUBLISHED_T1},
           "tables": {}, "tables_corrected": {}, "leak": {}, "table4": {},
           "table1": {}, "files": {}}

    # ---- Tables 2 and 3 (repo scoring) + a corrected variant ----
    pairs_cache, rows_cache = {}, {}
    for ds in ("test", "reddit"):
        out["tables"][ds], out["tables_corrected"][ds] = {}, {}
        for m in MODEL_ORDER:
            fn = MODELS[m][1 if ds == "test" else 2]
            rows = load_jsonl(os.path.join(res_dir, fn))
            rows_cache[(ds, m)] = rows
            agg, _, pairs = score_file(rows)
            pairs_cache[(ds, m)] = pairs
            out["tables"][ds][m] = agg
            out["tables_corrected"][ds][m] = score_file(
                rows, gold_of=lambda r, c=canon_by_q[ds]: canonical_gold(r, c),
                corrected=True)[0]
            out["files"][f"{ds}/{m}"] = {"file": fn, "n": len(rows)}

    # ---- Table 2: which file does the published 3B-FT row come from? ----
    pub3b = PUBLISHED["test"]["llama3b_ft"]
    out["row_check_test_3b"] = {
        f: all(abs(round(out["tables"]["test"][f][k], 4) - v) < 1e-9
               for k, v in zip(METRICS, pub3b))
        for f in ("llama8b_ft", "llama3b_ft")}
    out["row_check_test_8b"] = single_sample_changes(
        rows_cache[("test", "llama8b_ft")], PUBLISHED["test"]["llama8b_ft"][:3])

    # ---- Table 4 (Reddit), released gold and the older gold types ----
    old_types = {r["question"].strip(): r["groundtruth"] for r in load_jsonl(
        os.path.join(res_dir, "ibm_reddit_results_llama_3b_1.jsonl"))}
    for m in ("llama8b_ft", "gpt41mini"):
        out["table4"][m] = type_acc_by_type(pairs_cache[("reddit", m)])
        rows = json.loads(json.dumps(rows_cache[("reddit", m)]))  # deep copy
        n_changed = 0
        for r in rows:
            g_old = old_types[r["question"].strip()]
            if "groundtruth" in r:
                for k, v in r["groundtruth"].items():
                    if k in g_old and g_old[k]["type"] != v["type"]:
                        v["type"] = g_old[k]["type"]
                        n_changed += 1
        t_old = type_acc_by_type(score_file(rows)[2])
        out["table4"][m]["old_gold"] = {
            "n_type_labels_changed": n_changed,
            "micro_by_gold_type": t_old["micro_by_gold_type"],
            "n_by_gold_type": t_old["n_by_gold_type"]}

    # ---- Table 1 (dataset statistics, train + test) ----
    cnt, hi, n_samples = Counter(), Counter(), 0
    for ds in ("train", "test"):
        for r in load_jsonl(os.path.join(data_dir, f"{ds}.jsonl")):
            n_samples += 1
            for v in (r.get("piis") or {}).values():
                t = str(v.get("type", "")).strip().lower()
                cnt[t] += 1
                hi[t] += norm_rel(v.get("relevance", "")) == "1"
    out["table1"] = {"n_samples": n_samples,
                     "types": {t: {"count": cnt[t], "high": hi[t] / cnt[t],
                                   "low": 1 - hi[t] / cnt[t]} for t in cnt}}

    # ---- Leak metric with bootstrap CIs ----
    for ds in ("test", "reddit"):
        out["leak"][ds] = {}
        per_model = {}
        for m in MODEL_ORDER:
            rows = sorted(rows_cache[(ds, m)], key=lambda r: r["question"].strip())
            per = leak_for_file(rows, canon_by_q[ds], mask_all=(m == "presidio"))
            per_model[m] = per
            n_low = [p["n_low"] for p in per]
            n_high = [p["n_high"] for p in per]
            rec = {"n_samples": len(per), "n_low": int(sum(n_low)),
                   "n_high": int(sum(n_high)),
                   "n_gold_excluded": int(sum(p["n_excluded"] for p in per)),
                   "policy": "mask all detected spans" if m == "presidio"
                   else "mask spans predicted low-relevance"}
            for var in ("string", "match"):
                k = [p[f"leak_{var}"] for p in per]
                rec[f"leak_{var}"] = {"leaked": int(sum(k)),
                                      "rate": sum(k) / sum(n_low),
                                      "ci95": boot_ratio(k, n_low)}
            hm = [p["high_masked_string"] for p in per]
            rec["high_masked_string"] = {"masked": int(sum(hm)),
                                         "rate": sum(hm) / sum(n_high),
                                         "ci95": boot_ratio(hm, n_high)}
            out["leak"][ds][m] = rec
        # paired difference, 8B-FT minus GPT-4.1-mini (same samples, same gold)
        a, b = per_model["llama8b_ft"], per_model["gpt41mini"]
        assert [p["n_low"] for p in a] == [p["n_low"] for p in b]
        den = [p["n_low"] for p in a]
        out["leak"][ds]["diff_8bft_minus_gpt"] = {
            var: {"diff": (sum(p[f"leak_{var}"] for p in a)
                           - sum(p[f"leak_{var}"] for p in b)) / sum(den),
                  "ci95": boot_paired_diff([p[f"leak_{var}"] for p in a],
                                           [p[f"leak_{var}"] for p in b], den)}
            for var in ("string", "match")}
    out["leak_order"] = LEAK_ORDER

    json_path = os.path.join(args.out, "results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    md_path = args.md or os.path.join(os.path.dirname(os.path.abspath(args.out)),
                                      "reproduced_vs_published.md")
    write_markdown(out, md_path)
    print(f"wrote {json_path}\nwrote {md_path}")


def single_sample_changes(rows, target_prf):
    """Which single-sample edits turn this file's Span P/R/F1 into the
    published ones (rounded to 4 dp)? Edits tried per sample: the model emits
    one correct span fewer; the gold has one extra (missed) PII."""
    stats = []
    for r in rows:
        g = flatten_gold(r.get("groundtruth", {}))
        p = flatten_pred(r.get("parsed", {}))
        stats.append((len(match(p, g)[1]), len(p), len(g)))

    def prf(tp, npred, ngold):
        P = tp / npred if npred else 0.0
        R = tp / ngold if ngold else 0.0
        return P, R, (2 * P * R / (P + R) if P + R else 0.0)

    base = [prf(*s) for s in stats]
    tot = [sum(b[k] for b in base) for k in range(3)]
    n = len(stats)
    hits = Counter()
    for i, (tp, npred, ngold) in enumerate(stats):
        for name, new in (("one correct span fewer", (tp - 1, npred - 1, ngold)),
                          ("one extra gold PII", (tp, npred, ngold + 1))):
            if new[0] < 0:
                continue
            v = prf(*new)
            agg = [(tot[k] - base[i][k] + v[k]) / n for k in range(3)]
            if all(abs(round(a, 4) - t) < 1e-9 for a, t in zip(agg, target_prf)):
                hits[name] += 1
    return {"file_prf": [t / n for t in tot], "published_prf": target_prf,
            "n_samples_where_one_edit_reproduces": dict(hits)}


# --------------------------------------------------------------------------
# Markdown report
# --------------------------------------------------------------------------
LEAK_ORDER = ["llama8b_ft", "llama3b_ft", "gpt41mini", "llama8b_base",
              "ngong8b", "ngong3b", "presidio"]

NA_NOTE = {
    "presidio": "not reported in the paper (Presidio has no relevance; the file "
                "carries a constant placeholder label)",
    "ngong": "not reported in the paper (the Ngong et al. output has no PII type)",
}


def f4(x):
    return "–" if x is None else f"{x:.4f}"


def frac(t, ty):
    """'correct/total = value' for one PII type of a type_acc_by_type result."""
    n = t["n_by_gold_type"][ty]
    v = t["micro_by_gold_type"][ty]
    return f"{round(v * n)}/{n} = {v:.5f}"


def write_markdown(out, path):
    P = out["published"]
    L = []
    w = L.append
    rc8 = out["row_check_test_8b"]
    t4 = out["table4"]
    n_match = n_cells = 0

    # ---------- Tables 2 and 3 rows ----------
    rows_23 = []
    for tab, ds in (("Table 2", "test"), ("Table 3", "reddit")):
        for m in out["model_order"]:
            for k, metric in enumerate(out["metrics"]):
                pub = P["tables"][ds][m][k]
                rep = out["tables"][ds][m][metric]
                if pub is None:
                    note = NA_NOTE["presidio" if m == "presidio" else "ngong"]
                    rows_23.append((tab, ds, m, metric, "–", f"{rep:.6f}", "–", note))
                    continue
                n_cells += 1
                d = pub - rep
                ok = abs(d) <= 0.00005 + 1e-12
                if ok:
                    n_match += 1
                    note = "match"
                    if m == "ngong8b" and ds == "reddit" and metric == "rel_low_accuracy":
                        note = "match (the paper prints 0.54633, five decimals)"
                elif ds == "test" and m == "llama3b_ft":
                    note = ("MISMATCH: the published 3B-FT row equals the 8B-FT "
                            "file on all 8 metrics; the released 3B file gives this value")
                elif ds == "test" and m == "llama8b_ft":
                    note = ("MISMATCH (small): one sample differs between the released "
                            "8B file and the run behind the paper (summary item 2)")
                else:
                    note = "MISMATCH"
                rows_23.append((tab, ds, m, metric, f4(pub), f"{rep:.6f}",
                                f"{d:+.5f}", note))

    # ---------- Table 4 rows ----------
    rows_4 = []
    t4_match = t4_cells = 0
    for ty, pubs in P["table4"].items():
        for j, m in enumerate(("llama8b_ft", "gpt41mini")):
            pub = pubs[j]
            rep = t4[m]["micro_by_gold_type"].get(ty)
            n = t4[m]["n_by_gold_type"].get(ty, 0)
            if pub is None and rep is None:
                rows_4.append((ty, m, "–", "–", "–", "match (no span of this type matched)"))
                continue
            t4_cells += 1
            d = pub - rep
            ok = abs(pub - trunc4(rep)) < 1e-9 or abs(pub - round(rep, 4)) < 1e-9
            if ok:
                t4_match += 1
                note = "match" if abs(d) <= 0.00005 else "match (paper truncates to 4 dp)"
            else:
                old = t4[m]["old_gold"]
                rep_old = old["micro_by_gold_type"].get(ty)
                n_old = old["n_by_gold_type"].get(ty)
                note = (f"MISMATCH: with the older gold types kept in "
                        f"ibm_reddit_results_llama_3b_1.jsonl (spans typed "
                        f"'relationships') it is {round(rep_old * n_old)}/{n_old} = "
                        f"{rep_old:.6f}, exactly the published value")
            rows_4.append((ty, m, f4(pub), f"{rep:.6f} ({round(rep * n)}/{n})",
                           f"{d:+.5f}", note))

    # ---------- Table 1 rows ----------
    rows_1 = []
    t1_match = t1_cells = 0
    for ty, (c_pub, h_pub, l_pub) in P["table1"].items():
        rec = out["table1"]["types"].get(ty, {"count": 0, "high": 0, "low": 0})
        for name, pub, rep in (("Total count", c_pub, rec["count"]),
                               ("High prop", h_pub, rec["high"]),
                               ("Low prop", l_pub, rec["low"])):
            t1_cells += 1
            if name == "Total count":
                ok = pub == rep
                cells = (str(pub), str(rep), f"{pub - rep:+d}")
                note = "match" if ok else ("MISMATCH (off by one): the released data "
                                           "differs by one label from the version "
                                           "behind Table 1")
            else:
                ok = abs(round(rep, 2) - pub) < 1e-9
                cells = (f"{pub:.2f}", f"{rep:.4f}", f"{pub - rep:+.4f}")
                note = "match (paper rounds to 2 dp)" if ok else "MISMATCH"
            t1_match += ok
            rows_1.append((ty, name) + cells + (note,))

    # ---------- header & summary ----------
    w("# CAPID: reproduced vs published results")
    w("")
    w("Paper: Ponomarenko et al., *CAPID: Context-Aware PII Detection for "
      "Question-Answering Systems*, EACL 2026 Student Research Workshop, pp. 320–331. "
      "Released files: <https://github.com/MariaPonomarenko38/CAPID> (MIT); the "
      "commit is in `README.md`.")
    w("")
    w("Generated by `scripts/recompute_tables.py`, an independent re-implementation of "
      "the repository's `src/evaluation/evaluation.py` (no repository code is run). "
      "Tables 2 and 3 use each prediction file exactly as released, scored the way "
      "the repository scores it. A cell **matches** when the published value equals "
      "the reproduced one rounded to the paper's 4 decimals (|difference| ≤ 0.00005); "
      "Table 4, which truncates, also matches when truncation gives the published "
      "value; Table 1 proportions are rounded to 2 decimals. "
      "Difference = published − reproduced.")
    w("")
    w("## Summary")
    w("")
    w("| Table | Cells compared | Match | Mismatch |")
    w("|---|---:|---:|---:|")
    w(f"| Table 2 + Table 3 (span, type, relevance) | {n_cells} | {n_match} | {n_cells - n_match} |")
    w(f"| Table 4 (type accuracy per PII type, Reddit) | {t4_cells} | {t4_match} | {t4_cells - t4_match} |")
    w(f"| Table 1 (dataset statistics) | {t1_cells} | {t1_match} | {t1_cells - t1_match} |")
    w("| Table 5 (LLM-judge utility) | 0 | – | not reproducible from released files |")
    w("")
    w("What does not match, and why:")
    w("")
    file3 = out["tables"]["test"]["llama3b_ft"]
    rc3 = out["row_check_test_3b"]
    w("1. **Table 2, row \"Llama-3.2-3B (FT)\" is the 8B result.** All eight published "
      "values of that row equal the 8B-FT prediction file "
      "(`predicted_test_binary_llama8b.jsonl`) rounded to 4 dp "
      f"(8B file: {'all 8 match' if rc3['llama8b_ft'] else 'no'}; "
      f"3B file: {'all 8 match' if rc3['llama3b_ft'] else 'no match'}). "
      "The released 3B file (`predicted_test_binary_llama3b.jsonl`) gives "
      f"P {file3['span_precision']:.4f}, R {file3['span_recall']:.4f}, "
      f"F1 {file3['span_f1']:.4f}, Cov. {file3['coverage']:.4f}, "
      f"Type {file3['type_accuracy']:.4f}, Rel. {file3['rel_accuracy']:.4f}, "
      f"Low {file3['rel_low_accuracy']:.4f}, High {file3['rel_high_accuracy']:.4f}: "
      "0.4–2.3 points below the printed row, and below the 8B model on every metric. "
      "The Reddit 3B row (Table 3) matches its own file, so only Table 2 is affected.")
    hits = rc8["n_samples_where_one_edit_reproduces"]
    w("2. **Table 2, 8B-FT Span R and F1 differ by one sample.** The file gives "
      f"R {rc8['file_prf'][1]:.4f} and F1 {rc8['file_prf'][2]:.4f}; the paper prints "
      f"{rc8['published_prf'][1]:.4f} and {rc8['published_prf'][2]:.4f}, while P, Cov., "
      "type and all relevance cells match. The recall gap is exactly 0.2/200: changing "
      "one perfectly-labelled sample so that one PII is missed reproduces the "
      "published P, R and F1 ("
      + "; ".join(f"'{k}': {v} candidate samples" for k, v in hits.items())
      + "). So the released file is a near-identical re-run, or the gold changed by "
      "one PII; the released files cannot tell which.")
    o8 = t4["llama8b_ft"]["old_gold"]
    og = t4["gpt41mini"]["old_gold"]
    w("3. **Table 4, \"relationship\" (both models) was computed on an older gold.** "
      "With the released gold the values are "
      f"{t4['llama8b_ft']['micro_by_gold_type']['relationship']:.4f} (8B-FT) and "
      f"{t4['gpt41mini']['micro_by_gold_type']['relationship']:.4f} (GPT-4.1-mini). "
      "`ibm_reddit_results_llama_3b_1.jsonl` still carries an older Reddit gold in "
      "which three spans are typed \"relationships\"; with those labels the values are "
      f"{frac(o8, 'relationship')} and {frac(og, 'relationship')}, which truncate to "
      "the published 0.9464 and 0.9218. "
      "Table 4 is micro accuracy over matched spans grouped by gold type, truncated "
      "(not rounded) to 4 dp.")
    w("4. **Table 1: three counts are off by one** (occupation, location, code); all "
      "30 proportions match at 2 dp. The released `train.jsonl` + `test.jsonl` "
      f"({out['table1']['n_samples']} samples) differ by a label or two from the "
      "version the table was made from.")
    w("5. **Table 5 cannot be reproduced.** It needs the answers GPT-4 generated under "
      "two masking settings and the judge decisions (GPT-4, Claude Sonnet 4.5). "
      "`src/evaluation/utility_evaluation.py` writes them to "
      "`utility_evaluation_<timestamp>.jsonl`, but none is released, and regenerating "
      "them needs paid API calls at temperature 1, which are not deterministic. "
      "The paper's only figure (Figure 1) is a pipeline diagram, so there is no data "
      "figure to regenerate.")
    w("6. **\"–\" cells** (Presidio relevance, Ngong type) are not reported in the "
      "paper; the scorer's values for them are listed for completeness but are "
      "meaningless (constant placeholder labels, or no type at all).")
    w("")
    w("Scoring quirks that the published numbers inherit (kept as-is above; their "
      "effect is in *Effect of scoring quirks*):")
    w("")
    w("- Metrics are computed per sample and then averaged over samples (macro), "
      "although the paper says micro-averaged.")
    w("- Low / High relevance accuracy score a sample with no matched low (high) gold "
      "PII as 0, which pulls High accuracy down.")
    w("- Reddit samples 98–100 (1-based) label relevance \"low\"/\"high\" instead of "
      "\"0\"/\"1\"; the scorer can never count those 18 PII as correct.")
    w("- One sample of `predicted_reddit_binary_llama8b.jsonl` has no `groundtruth` "
      "key (its gold is under `piis`), so it scores 0 on every 8B-FT Reddit metric.")
    w("- `normalize()` strips only ASCII punctuation, and a span matches when its "
      "token F1 with a gold span is above 0.2, a loose criterion.")
    w("")

    # ---------- detailed rows ----------
    w("## Tables 2 and 3: one row per model × metric × dataset")
    w("")
    w("Table 2 = CAPID test set (200 samples); Table 3 = Reddit set (150 samples).")
    w("")
    w("| Table | Dataset | Model | Metric | Published | Reproduced | Difference | Status / explanation |")
    w("|---|---|---|---|---:|---:|---:|---|")
    for tab, ds, m, metric, pub, rep, d, note in rows_23:
        w(f"| {tab} | {ds} | {out['model_label'][m]} | {METRIC_LABEL[metric]} | "
          f"{pub} | {rep} | {d} | {note} |")
    w("")
    w("## Table 4: type accuracy by PII type (Reddit)")
    w("")
    w("Reproduced = micro accuracy over matched spans, grouped by gold type "
      "(correct / matched in brackets).")
    w("")
    w("| PII type | Model | Published | Reproduced | Difference | Status / explanation |")
    w("|---|---|---:|---:|---:|---|")
    for ty, m, pub, rep, d, note in rows_4:
        w(f"| {ty} | {out['model_label'][m]} | {pub} | {rep} | {d} | {note} |")
    w("")
    w("## Table 1: PII counts and relevance proportions (train + test)")
    w("")
    w("| PII type | Quantity | Published | Reproduced | Difference | Status / explanation |")
    w("|---|---|---:|---:|---:|---|")
    for row in rows_1:
        w("| " + " | ".join(row) + " |")
    w("")

    # ---------- quirks ----------
    w("## Effect of scoring quirks (not in the paper)")
    w("")
    w("\"Corrected\" re-scores the same files with three changes: gold taken from the "
      "released `data/*.jsonl` (so the 8B Reddit sample without `groundtruth` is "
      "scored), \"low\"/\"high\" mapped to \"0\"/\"1\", and Low / High accuracy "
      "averaged only over samples with at least one matched gold PII of that class. "
      "Only cells that move by at least 0.0005 are listed; \"–\" cells are skipped.")
    w("")
    w("| Dataset | Model | Metric | Repo scoring | Corrected | Change |")
    w("|---|---|---|---:|---:|---:|")
    for ds in ("test", "reddit"):
        for m in out["model_order"]:
            for metric in out["metrics"]:
                if m == "presidio" and metric.startswith("rel"):
                    continue
                if m.startswith("ngong") and metric == "type_accuracy":
                    continue
                a = out["tables"][ds][m][metric]
                b = out["tables_corrected"][ds][m][metric]
                if abs(b - a) >= 0.0005:
                    w(f"| {ds} | {out['model_label'][m]} | {METRIC_LABEL[metric]} | "
                      f"{a:.4f} | {b:.4f} | {b - a:+.4f} |")
    w("")

    # ---------- leak ----------
    w("## New metric: low-relevance PII that still reaches the LLM")
    w("")
    w("The paper scores labels, not what is sent to the LLM. Here each model's "
      "predictions drive the masking step, and we count the gold **low-relevance** "
      "PII (the ones the method is meant to hide) still visible afterwards.")
    w("")
    w("- **End-to-end (used in the figure).** The context is masked the way the "
      "repository's `utility_evaluation.mask_relevance_piis` does: for each predicted "
      "span labelled low, in output order, `context.replace(span, \"[MASKED]\")` "
      "(exact, case-sensitive). A gold low PII leaks if its text is still in the "
      "masked context (case-insensitive). Presidio has no relevance, so it masks "
      "every span it detects (its normal use). Ngong et al. rewrite the prompt "
      "rather than mask it; as in the paper's tables, their related / not-related "
      "split is used as the relevance label.")
    w("- **Match-based.** A gold low PII is protected iff the repository's span "
      "matcher pairs it with a prediction labelled low (Presidio: with any "
      "prediction). It ignores whether the predicted string can actually be found "
      "and replaced in the text.")
    w("- **Gold.** Released `data/test.jsonl` and `data/reddit.jsonl` (\"low\"/\"high\" "
      "mapped to 0/1), aligned to every prediction file by question, so all models "
      "are scored on the same PII. Gold PII whose text does not occur in the context "
      "are excluded (test: 1 low + 1 high; Reddit: 2 low + 1 high).")
    w(f"- **95% CI.** Percentile bootstrap over samples (each sample's PII move "
      f"together), {out['n_boot']} resamples, `numpy.random.default_rng({out['seed']})` "
      "re-seeded for every model × dataset × variant; the paired difference uses the "
      "same resampled samples for both models.")
    w("- **Over-masking** = share of gold high-relevance PII the same masking hides "
      "(the utility cost; lower is better).")
    w("")
    w("| Dataset | Model | Masking policy | Gold low PII | Leaked (end-to-end) | Leak % end-to-end [95% CI] | Leak % match-based [95% CI] | Over-masking % of high PII [95% CI] |")
    w("|---|---|---|---:|---:|---:|---:|---:|")

    def pct(r, ci):
        return f"{100 * r:.1f} [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]"

    for ds in ("test", "reddit"):
        for m in LEAK_ORDER:
            r = out["leak"][ds][m]
            s, mt, h = r["leak_string"], r["leak_match"], r["high_masked_string"]
            w(f"| {ds} | {out['model_label'][m]} | {r['policy']} | {r['n_low']} | "
              f"{s['leaked']} | {pct(s['rate'], s['ci95'])} | "
              f"{pct(mt['rate'], mt['ci95'])} | {pct(h['rate'], h['ci95'])} |")
    w("")
    w("Paired difference in leak rate, 8B-FT minus GPT-4.1-mini, in percentage points "
      "(negative = the fine-tuned model leaks less):")
    w("")
    w("| Dataset | End-to-end [95% CI] | Match-based [95% CI] |")
    w("|---|---:|---:|")
    for ds in ("test", "reddit"):
        dd = out["leak"][ds]["diff_8bft_minus_gpt"]
        w(f"| {ds} | {pct(dd['string']['diff'], dd['string']['ci95'])} | "
          f"{pct(dd['match']['diff'], dd['match']['ci95'])} |")
    w("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
