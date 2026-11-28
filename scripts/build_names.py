"""Build data/names/name_gender_sources.csv.gz: first-name gender counts and shares from three public datasets.

    python scripts/build_names.py --rolls in_rolls_state_year_fn_naampy_x1k.csv.gz \
        --wgnd wgnd_2_0_name-gender-code.csv --uci gender+by+name.zip

Sources (all allow reuse; see data/names/SOURCES.md):
  rolls  Indian electoral rolls, first names by state and birth year with n_female / n_male. Harvard Dataverse,
         doi:10.7910/DVN/WZGJBM, file in_rolls_state_year_fn_naampy_x1k.csv.gz (id 4965695). CC0 1.0.
  wgnd   World Gender Name Dictionary 2.0 (WIPO), name x country x gender with a weight (share of its sources).
         Harvard Dataverse, doi:10.7910/DVN/MSEGSJ, file wgnd_2_0_name-gender-code.tab (id 4750348). CC0 1.0.
         Kept as two columns sets: India, and the average over all other countries.
  uci    "Gender by Name", UCI Machine Learning Repository dataset 591 (US 1880-2019, UK, Canada, Australia baby
         name records) with counts. doi:10.24432/C55G7X. CC BY 4.0.

Output columns: name, rolls_f, rolls_m, wgnd_in_f, wgnd_in_m, wgnd_world_m_share, wgnd_world_countries, uci_f, uci_m.
Names are lower-case ASCII letters only. A name is kept when a source with real support knows it: 1,000+ roll
records, 100+ UCI records, or WGND entries in 3+ countries outside India. WGND India is kept as a column for those names.
Only names that get a gender by the rule in gender_detection/names.py (decide()) are written: shared, disputed and
unsure names are dropped, since they could never give a gender.
"""
import argparse
import collections
import csv
import gzip
import io
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from gender_detection.names import decide  # noqa: E402  (the same rules the classifier uses)
from gender_detection.text import NOT_A_NAME  # noqa: E402

OUT = ROOT / "data" / "names" / "name_gender_sources.csv.gz"
MIN_ROLLS, MIN_UCI, MIN_COUNTRIES = 1000, 100, 3


def clean(name: str) -> str:
    n = name.strip().strip("\"'").lower()
    return n if n.isascii() and n.isalpha() else ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rolls", required=True)
    ap.add_argument("--wgnd", required=True)
    ap.add_argument("--uci", required=True)
    a = ap.parse_args()

    rolls = collections.defaultdict(lambda: [0, 0])
    with gzip.open(a.rolls, "rt", encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            n = clean(r["first_name"])
            if n:
                rolls[n][0] += int(float(r["n_female"] or 0))
                rolls[n][1] += int(float(r["n_male"] or 0))

    wgnd_in = collections.defaultdict(lambda: [0.0, 0.0])
    world = collections.defaultdict(dict)          # name -> {country: [f, m]}
    with open(a.wgnd, encoding="utf-8", errors="replace", newline="") as f:
        for r in csv.DictReader(f):
            n, g = clean(r["name"]), r["gender"]
            if not n or g not in ("F", "M"):
                continue
            w = float(r["wgt"] or 0)
            if r["code"] == "IN":
                wgnd_in[n][0 if g == "F" else 1] += w
            else:
                world[n].setdefault(r["code"], [0.0, 0.0])[0 if g == "F" else 1] += w

    uci = collections.defaultdict(lambda: [0, 0])
    with zipfile.ZipFile(a.uci) as z:
        with io.TextIOWrapper(z.open("name_gender_dataset.csv"), encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                n = clean(r["Name"])
                if n:
                    uci[n][0 if r["Gender"] == "F" else 1] += int(r["Count"])

    # Keep a name only when a source with real support knows it (same minimums as gender_detection/names.py). WGND India
    # has ~2.5 million entries without counts, mostly one-off spellings, so it is an extra vote for names another
    # source keeps, not a reason to keep a name on its own.
    def usable(n):
        return (sum(rolls[n]) >= MIN_ROLLS if n in rolls else False) or \
               (sum(uci[n]) >= MIN_UCI if n in uci else False) or \
               (len(world[n]) >= MIN_COUNTRIES if n in world else False)
    names = {n for n in set(rolls) | set(wgnd_in) | set(world) | set(uci) if usable(n)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(OUT, "wt", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["name", "rolls_f", "rolls_m", "wgnd_in_f", "wgnd_in_m", "wgnd_world_m_share",
                    "wgnd_world_countries", "uci_f", "uci_m"])
        kept = 0
        for n in sorted(names):
            shares = [m / (fe + m) for fe, m in world[n].values() if fe + m > 0] if n in world else []
            row = (*rolls[n], *(round(x, 4) for x in wgnd_in[n]),
                   round(sum(shares) / len(shares), 4) if shares else None, len(shares), *uci[n])
            if n in NOT_A_NAME or decide(row)["sign"] == 0:  # common word, or shared / disputed / unsure name
                continue
            w.writerow([n, *("" if v is None else v for v in row)])
            kept += 1
    print(f"kept {kept:,} of {len(names):,} names (only those that give a gender) in {OUT}")


if __name__ == "__main__":
    main()
