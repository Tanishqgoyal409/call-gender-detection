# Gender detection

Works out the gender of the person a clinic agent is talking to, from the call transcript alone. There's no
machine-learning model and no API, just English-language rules and public name lists. 50 calls take under a second.

## Run

```bash
python gender.py --input calls.csv
python gender.py --input data/inputs_50.jsonl --gold data/gender_gold.jsonl   # also score it
```

The input can be a CSV, such as a spreadsheet exported to CSV, with `transcript_id` and `transcript` columns. Other
columns are ignored, and a transcript may run over several lines inside its cell. A JSONL file with the same fields
works too. This writes `gender_predictions.csv`. We keep that file in the repo as the current results; every run overwrites it,
so rerun and commit it after changing a rule.

| transcript_id | result | turn_scores |
|---|---|---|
| AVT-003 | male (+7) | T3 +1 sir \| T120 +3 my wife \| T126 +3 my wife |
| AVT-008 | both (male T4-9 +6; female T10-55 -7; male T79-94 +3) | T4 +3 male family role \| T39 -1 ma'am \| … |

`result` is `male`, `female`, `both` or `unknown`. `turn_scores` shows each scored turn: the points (+ male, − female)
and the reason. With `--gold`, every miss is printed with its turn scores, which is the error analysis.

## How it decides

1. Split the transcript into agent and customer turns.
2. Score the agent's sir (+1) or ma'am (−1), once per turn and only when it addresses the caller. What the caller
   calls the agent is ignored.
3. Score what the caller says about themselves (±3): "my wife", "I am her father", "I'm a housewife", "after my
   delivery". A hand-over such as "talk to my wife" scores the next speaker (±2).
4. Score the caller's own name (±2, or ±3 with Mr./ma'am), but only when the call shows it's theirs: they say it, or
   the agent uses it and they don't object. Gender comes from 73,277 names that public datasets agree on.
5. Add up the points per stretch of turns pointing the same way. Two genders make the call `both`; no clue at all
   makes it `unknown`.

## Edge cases

A bad call never stops the run. Each case below gets a warning on stderr and the rest carry on:

- invalid JSON lines, rows without a `transcript_id`, and repeated ids are skipped;
- an empty, missing or non-text transcript is answered `unknown`;
- a call that raises an error is answered `unknown`, with the error in `turn_scores`;
- a missing input, labels or name-list file stops with a clear message and exit code 2;
- labels that aren't `male`/`female`/`both`/`unknown` are skipped and reported.

Transcripts may use Windows line endings, lowercase labels and curly apostrophes (`ma’am`).

## Results on the 50 example calls

35 male, 14 female, 1 both, 0 unknown. All 50 match the draft labels. That's a training score, since the rules were
built on these calls. The agent's sir/ma'am alone decides 47 of them.

## Files

- `gender.py`: the file you run. It reads your calls and writes the results CSV.
- `gender_detection/gender.py`: the main logic. It finds the clues in each line of a call, gives each one + or −
  points, and decides male, female, both or unknown.
- `gender_detection/names.py`: checks whether a name in the call is really the caller's, and whether it's a male
  or female name.
- `gender_detection/text.py`: the word lists, like sir, ma'am, wife and husband, and the code that splits a call into
  agent and customer lines.
- `data/`: the 50 sample calls, their expected answers, and the list of names with their gender.
- `scripts/build_names.py`: only needed to rebuild the name list from the original downloads.
- `tests/`: checks that everything works. Run them with `python -m pytest`.

Needs Python 3.12; `pytest` only for the tests.
