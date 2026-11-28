"""Find the gender of the person the agent is talking to in each call. Rules only: no model, no API key.

    python gender.py --input calls.csv
    python gender.py --input data/inputs_50.jsonl --gold data/gender_gold.jsonl

The input is a CSV (a header row with transcript_id and transcript; other columns are ignored, and cells may span
several lines, as in a spreadsheet export) or a JSONL file with the same fields. Writes gender_predictions.csv (overwritten on every run) with transcript_id, result and turn_scores. --output picks
another file; a .jsonl name gives one JSON object per call (--evidence adds every clue). --force answers male or
female instead of unknown when there is any clue. --gold prints accuracy and lists every miss with its turn scores.
"""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

from gender_detection.gender import classify
from gender_detection.names import _table

LABELS = ("male", "female", "both", "unknown")


def warn(message: str) -> None:
    print(message, file=sys.stderr)


def _records(path: str):
    """(where, record) for each row of a .csv file (header row; cells may span lines, as in a spreadsheet export) or
    a JSONL file. record is None for a line that is not valid JSON."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        if path.lower().endswith(".csv"):
            csv.field_size_limit(2**31 - 1)  # long transcripts in one cell
            reader = csv.DictReader(f)
            columns = [(c or "").strip().lower() for c in reader.fieldnames or []]
            if "transcript_id" not in columns:
                raise ValueError(f"{path}: no transcript_id column (found: {', '.join(columns) or 'none'})")
            for n, row in enumerate(reader, 2):
                yield f"row {n}", {(k or "").strip().lower(): v for k, v in row.items()}
        else:
            for n, line in enumerate(f, 1):
                if line.strip():
                    try:
                        yield f"line {n}", json.loads(line)
                    except ValueError:
                        yield f"line {n}", None


def read_rows(path: str) -> list[dict]:
    """The rows of a CSV or JSONL file that have a transcript_id. Bad rows and repeated ids are skipped with a
    warning, so one broken row never stops the run."""
    rows: dict[str, dict] = {}
    for where, row in _records(path):
        tid = str(row.get("transcript_id") or "").strip() if isinstance(row, dict) else ""
        if row is None:
            warn(f"{path} {where}: not valid JSON, skipped")
        elif not tid:
            warn(f"{path} {where}: no transcript_id, skipped")
        elif tid in rows:
            warn(f"{path} {where}: transcript_id {tid} repeated, skipped")
        else:
            rows[tid] = {**row, "transcript_id": tid}
    return list(rows.values())


def predict(row: dict, force: bool) -> dict:
    """The answer for one call. A missing transcript or a crash gives "unknown" with a warning, never a stopped run."""
    tid, text = row["transcript_id"], row.get("transcript")
    if not isinstance(text, str) or not text.strip():
        warn(f"{tid}: no transcript text, answered unknown")
        text = ""
    try:
        return {"transcript_id": tid, **classify(text, force=force)}
    except Exception as e:  # noqa: BLE001 - report it and carry on with the other calls
        warn(f"{tid}: failed ({e!r}), answered unknown")
        return {"transcript_id": tid, "gender": "unknown", "score": 0, "speakers": [], "labels_swapped": False,
                "evidence": [], "error": repr(e)}


def result_text(p: dict) -> str:
    """"male (+7)", or for two people "both (male T4-9 +6; female T10-55 -7)"."""
    sp = p["speakers"]
    if len(sp) > 1:
        return f"{p['gender']} (" + "; ".join(f"{s['gender']} T{s['first_turn']}-{s['last_turn']} {s['score']:+g}"
                                              for s in sp) + ")"
    return f"{p['gender']} ({sp[0]['score']:+g})" if sp else p["gender"]


def turn_scores(p: dict) -> str:
    """"T3 +1 sir | T120 +3 my wife": every turn that scored, in call order; noise is marked."""
    if p.get("error"):
        return f"error: {p['error']}"
    return " | ".join(f"T{c['turn']} {c['points']:+g} {c['keyword']}" + (" (noise)" if c.get("noise") else "")
                      for c in p["evidence"] if c["points"])


def write(path: str, preds: list[dict], evidence: bool) -> None:
    """A .jsonl path gets one JSON object per call; anything else gets the CSV."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if path.lower().endswith(".jsonl"):
        keep = ["transcript_id", "gender", "score", "speakers", "error"] + (["labels_swapped", "evidence"] * evidence)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            for p in preds:
                f.write(json.dumps({k: p[k] for k in keep if k in p}, ensure_ascii=False) + "\n")
        return
    with open(path, "w", encoding="utf-8-sig", newline="") as f:  # utf-8-sig so Excel reads it correctly
        w = csv.writer(f)
        w.writerow(["transcript_id", "result", "turn_scores"])
        for p in preds:
            w.writerow([p["transcript_id"], result_text(p), turn_scores(p)])


def evaluate(preds: list[dict], gold_path: str) -> None:
    """Accuracy against labels, then every miss with its turn scores (the error analysis)."""
    gold = {}
    for g in read_rows(gold_path):
        if g.get("gender") in LABELS:
            gold[g["transcript_id"]] = g["gender"]
        else:
            warn(f"{gold_path}: {g['transcript_id']} has label {g.get('gender')!r}, not one of {LABELS}; skipped")
    scored = [p for p in preds if p["transcript_id"] in gold]
    missing = set(gold) - {p["transcript_id"] for p in preds}
    print(f"labels: {len(gold)}, scored: {len(scored)}, labelled but not in the input: {len(missing)}, "
          f"in the input but not labelled: {len(preds) - len(scored)}")
    if not scored:
        return
    right = [p for p in scored if p["gender"] == gold[p["transcript_id"]]]
    answered = [p for p in scored if p["gender"] != "unknown"]
    print(f"accuracy: {len(right)}/{len(scored)} = {len(right) / len(scored):.1%}   answered: {len(answered)}/{len(scored)}")
    pairs = Counter((gold[p["transcript_id"]], p["gender"]) for p in scored)
    print("gold -> predicted: " + ", ".join(f"{g} -> {p}: {n}" for (g, p), n in sorted(pairs.items())))
    for p in scored:
        if p not in right:
            print(f"  miss {p['transcript_id']}: gold {gold[p['transcript_id']]}, got {result_text(p)} | "
                  f"{turn_scores(p)[:200]}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="CSV or JSONL with transcript_id and transcript columns")
    ap.add_argument("--output", default="gender_predictions.csv", help="file to write (default gender_predictions.csv)")
    ap.add_argument("--gold", help="CSV or JSONL with transcript_id and gender columns, to score against")
    ap.add_argument("--force", action="store_true", help="answer male/female instead of unknown when there is a clue")
    ap.add_argument("--evidence", action="store_true", help="with a .jsonl output, include every clue")
    args = ap.parse_args()
    try:
        _table()  # a missing name list fails here, once, with a clear message
        rows = read_rows(args.input)
    except (OSError, ValueError) as e:  # missing file, or a CSV without a transcript_id column
        warn(f"error: {e}")
        return 2
    preds = [predict(r, args.force) for r in rows]
    write(args.output, preds, args.evidence)
    counts = ", ".join(f"{k} {v}" for k, v in sorted(Counter(p["gender"] for p in preds).items()))
    print(f"wrote {len(preds)} calls to {args.output}: {counts or 'no calls in the input'}")
    if args.gold:
        try:
            evaluate(preds, args.gold)
        except (OSError, ValueError) as e:
            warn(f"error: {e}")
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
