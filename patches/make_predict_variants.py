"""Make the two prediction scripts used in this replication from CAPID's own predict.py.

CAPID (https://github.com/MariaPonomarenko38/CAPID, MIT licence) is NOT copied here. Clone it at
commit e14c93d, then run:

    python make_predict_variants.py /path/to/CAPID

It writes, next to their src/training/predict.py:
  predict_bs1.py       their file with BATCH_SIZE = 4 -> 1 and nothing else.
                       Why: with a batch of 4 the shorter prompts are left-padded, and on a Tesla T4
                       the padded samples came out wrong (pilot of 10 samples: identical to the
                       authors' saved output in 3/3 unpadded vs 0/7 padded test samples; with batch 1, 9/10).
  predict_bs1_json.py  predict_bs1.py + a stopping rule that ends generation once the first JSON object
                       is closed. Used only for the 3B model we re-trained, which writes the right JSON and
                       then keeps generating to the 2,048-token limit. Their own parser (extract_json_block)
                       keeps only that first JSON object, so the scored labels do not change.

The same code runs inside notebooks/CAPID_kaggle_full_run.ipynb (setup cells).
The resulting differences are in predict_bs1.diff and predict_bs1_json.diff.
"""
import sys
from pathlib import Path

STOPPER = """
from transformers import StoppingCriteria, StoppingCriteriaList
class FirstJSONDone(StoppingCriteria):
    def __init__(self, tok, n_prompt):
        self.tok, self.n = tok, n_prompt
    def __call__(self, input_ids, scores, **kwargs):
        text = self.tok.decode(input_ids[0, self.n:], skip_special_tokens=True)
        start, depth, done = text.find("{"), 0, False
        if start != -1:
            for ch in text[start:]:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        done = True
                        break
        return torch.full((input_ids.shape[0],), done, dtype=torch.bool, device=input_ids.device)
"""


def main(repo: Path) -> None:
    src_path = repo / "src" / "training" / "predict.py"
    src = src_path.read_text(encoding="utf-8")
    if src.count("BATCH_SIZE = 4") != 1:
        raise SystemExit("predict.py is not the e14c93d version (BATCH_SIZE = 4 not found once)")

    bs1 = src.replace("BATCH_SIZE = 4", "BATCH_SIZE = 1", 1)
    (src_path.parent / "predict_bs1.py").write_text(bs1, encoding="utf-8")

    js = bs1.replace("import argparse", "import argparse" + STOPPER, 1)
    js = js.replace(
        "max_new_tokens=2048,",
        "max_new_tokens=2048, stopping_criteria=StoppingCriteriaList("
        "[FirstJSONDone(tokenizer, inputs['input_ids'].shape[1])]),",
        1,
    )
    if js.count("FirstJSONDone") != 2:
        raise SystemExit("the stopping-rule patch did not apply")
    (src_path.parent / "predict_bs1_json.py").write_text(js, encoding="utf-8")
    print("wrote predict_bs1.py and predict_bs1_json.py in", src_path.parent)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]))
