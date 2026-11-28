"""gender.py end to end: the CSV and JSONL output, and the edge cases (odd transcripts, broken input files, bad
labels, crashes). The run must never stop on one bad call."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import gender as cli
from gender_detection import names
from gender_detection.gender import classify

ROOT = Path(__file__).resolve().parent.parent


def run(*args):
    return subprocess.run([sys.executable, str(ROOT / "gender.py"), *map(str, args)], capture_output=True, text=True,
                          cwd=ROOT)


def jsonl(path, lines):
    path.write_text("".join(x if isinstance(x, str) else json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    return path


# --- output ---
def test_csv_has_result_and_turn_scores(tmp_path):
    inp = jsonl(tmp_path / "in.jsonl", [
        {"transcript_id": "A", "transcript": "Agent: Yes, sir.\nCustomer: I will ask my wife.\nAgent: Okay, sir."},
        {"transcript_id": "B", "transcript": "Agent: Hello.\nCustomer: Hello."},
        {"transcript_id": "C", "transcript": "Customer: You can talk to my wife.\nCustomer: Hello?\n"
                                             "Agent: Yes, ma'am.\nAgent: Okay, ma'am."},
    ])
    out = tmp_path / "out.csv"
    run("--input", inp, "--output", out)
    got = list(csv.DictReader(open(out, encoding="utf-8-sig")))
    assert list(got[0]) == ["transcript_id", "result", "turn_scores"]
    assert (got[0]["result"], got[0]["turn_scores"]) == ("male (+5)", "T0 +1 sir | T1 +3 my wife | T2 +1 sir")
    assert (got[1]["result"], got[1]["turn_scores"]) == ("unknown", "")
    assert got[2]["result"].startswith("both (male T0-0 +3; female T1-3 -4)")
    assert "handover to a woman" in got[2]["turn_scores"]


def test_jsonl_output(tmp_path):
    out = tmp_path / "out.jsonl"
    run("--input", jsonl(tmp_path / "in.jsonl", [{"transcript_id": "A", "transcript": "Agent: Yes, sir."}]),
        "--output", out)
    rec = json.loads(out.read_text(encoding="utf-8"))
    assert rec["gender"] == "male" and "evidence" not in rec


# --- CSV input ---
def csv_file(path, header, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    return path


def test_csv_input_with_multiline_cells_and_extra_columns(tmp_path):
    inp = csv_file(tmp_path / "calls.csv", ["Transcript_ID", "call_started_at", " Transcript "],
                   [["A", "2025-01-01", "Agent: Hello.\nCustomer: Hi.\nAgent: Yes, sir."],
                    ["B", "2025-01-01", "Agent: Okay, ma'am.\nCustomer: Fine."],
                    ["", "2025-01-01", "Agent: Yes, sir."]])                      # no id: skipped
    out = tmp_path / "out.csv"
    r = run("--input", inp, "--output", out)
    rows = {row["transcript_id"]: row["result"] for row in csv.DictReader(open(out, encoding="utf-8-sig"))}
    assert r.returncode == 0 and rows == {"A": "male (+1)", "B": "female (-1)"}
    assert "no transcript_id" in r.stderr


def test_csv_without_an_id_column_exits_with_a_message(tmp_path):
    inp = csv_file(tmp_path / "calls.csv", ["id", "text"], [["A", "Agent: Yes, sir."]])
    r = run("--input", inp, "--output", tmp_path / "out.csv")
    assert r.returncode == 2 and "no transcript_id column" in r.stderr


def test_csv_gold(tmp_path):
    inp = jsonl(tmp_path / "in.jsonl", [{"transcript_id": "A", "transcript": "Agent: Yes, sir."}])
    gold = csv_file(tmp_path / "gold.csv", ["transcript_id", "gender"], [["A", "male"]])
    r = run("--input", inp, "--output", tmp_path / "out.csv", "--gold", gold)
    assert "accuracy: 1/1" in r.stdout


# --- odd transcripts ---
def test_empty_or_missing_text_is_unknown():
    for text in ("", "   ", None, 42, ["Agent: Yes, sir."]):
        assert classify(text)["gender"] == "unknown"


def test_no_speaker_labels_is_unknown():
    assert classify("Hello sir, how are you?\nYes ma'am.")["gender"] == "unknown"


def test_windows_line_endings_lowercase_labels_and_curly_apostrophes():
    assert classify("agent : Yes, ma’am.\r\nCUSTOMER: Hello.\r\nAgent: Okay, ma’am.")["gender"] == "female"


def test_text_before_the_first_label_is_ignored():
    assert classify("[call started]\nAgent: Yes, sir.")["gender"] == "male"


# --- input files ---
def test_missing_input_file_exits_with_a_message(tmp_path):
    r = run("--input", tmp_path / "nope.jsonl", "--output", tmp_path / "out.csv")
    assert r.returncode == 2 and "error" in r.stderr


def test_empty_input_writes_just_the_header(tmp_path):
    out = tmp_path / "out.csv"
    r = run("--input", jsonl(tmp_path / "in.jsonl", []), "--output", out)
    assert r.returncode == 0 and "no calls" in r.stdout
    assert list(csv.reader(open(out, encoding="utf-8-sig"))) == [["transcript_id", "result", "turn_scores"]]


def test_bad_lines_are_skipped_and_the_rest_still_run(tmp_path):
    inp = jsonl(tmp_path / "in.jsonl", [
        "this is not json\n",
        {"transcript": "Agent: Yes, sir."},                         # no transcript_id
        {"transcript_id": "A", "transcript": "Agent: Yes, sir."},
        {"transcript_id": "A", "transcript": "Agent: Yes, ma'am."},  # repeated id
        {"transcript_id": 7, "transcript": None},                   # number id, no text
        "[1, 2, 3]\n",                                              # not an object
    ])
    out = tmp_path / "nested" / "dir" / "out.csv"                   # folder does not exist yet
    r = run("--input", inp, "--output", out)
    rows = {row["transcript_id"]: row["result"] for row in csv.DictReader(open(out, encoding="utf-8-sig"))}
    assert r.returncode == 0 and rows == {"A": "male (+1)", "7": "unknown"}
    for message in ("not valid JSON", "no transcript_id", "repeated", "no transcript text"):
        assert message in r.stderr


def test_one_crashing_call_does_not_stop_the_run(monkeypatch):
    monkeypatch.setattr(cli, "classify", lambda *a, **k: 1 / 0)
    p = cli.predict({"transcript_id": "A", "transcript": "Agent: Yes, sir."}, force=False)
    assert p["gender"] == "unknown" and cli.turn_scores(p).startswith("error: ZeroDivisionError")


def test_missing_name_list_gives_a_clear_error(monkeypatch, tmp_path):
    monkeypatch.setattr(names, "NAMES_CSV", tmp_path / "missing.csv.gz")
    names._table.cache_clear()
    try:
        assert "rebuild it with scripts/build_names.py" in str(_raises(names._table))
    finally:
        names._table.cache_clear()


def _raises(fn):
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        return e
    raise AssertionError("no error raised")


# --- labels file (error analysis) ---
def test_gold_with_bad_labels_and_misses_is_reported(tmp_path):
    inp = jsonl(tmp_path / "in.jsonl", [{"transcript_id": "A", "transcript": "Agent: Yes, sir."},
                                        {"transcript_id": "B", "transcript": "Agent: Okay, ma'am."},
                                        {"transcript_id": "C", "transcript": "Agent: Hello."}])
    gold = jsonl(tmp_path / "gold.jsonl", [{"transcript_id": "A", "gender": "male"},
                                           {"transcript_id": "B", "gender": "male"},     # a miss
                                           {"transcript_id": "C", "gender": "M"},        # not a valid label
                                           {"transcript_id": "Z", "gender": "female"}])  # not in the input
    r = run("--input", inp, "--output", tmp_path / "out.csv", "--gold", gold)
    assert r.returncode == 0
    assert "accuracy: 1/2" in r.stdout and "labelled but not in the input: 1" in r.stdout
    assert "miss B: gold male, got female (-1) | T0 -1 ma'am" in r.stdout
    assert "not one of" in r.stderr


def test_missing_gold_file_exits_with_a_message(tmp_path):
    inp = jsonl(tmp_path / "in.jsonl", [{"transcript_id": "A", "transcript": "Agent: Yes, sir."}])
    r = run("--input", inp, "--output", tmp_path / "out.csv", "--gold", tmp_path / "nope.jsonl")
    assert r.returncode == 2 and "error" in r.stderr
