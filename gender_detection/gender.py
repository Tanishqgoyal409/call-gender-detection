"""Gender of the person or people the agent is talking to, from the transcript alone. No model of any kind.

Each clue gives points to the turn where it occurs, plus for male and minus for female:
  address    the agent calls the caller sir / ma'am / madam / uncle / aunty (once per agent turn, only as an address:
             not "the madam will tell you" or "reports for Ma'am and Sir"). What the caller calls the agent is ignored.
  relation   "my wife", "my husband", "I am Renu's husband", "I am her daughter"; the agent saying "your husband".
  self       "I'm a housewife", "I am a retired army man", "as a mother".
  body       "after my delivery", "I had a C-section", "I am pregnant", "my prostate". Not "my wife's delivery".
  handover   "you can talk to my wife": scored on the caller's next turn, where the new person speaks.
  name       the caller's own name, when names.py shows it is theirs.

Clues pointing the same way in a row form a stretch, and points are added per stretch, never across the whole call, so
two people on the line (a husband who hands the phone to his wife) give "both" instead of cancelling out.
"""
import re

from gender_detection.names import caller_names
from gender_detection.text import (APOS as A, HONORIFICS, I_AM, KIN_FEMALE, KIN_MALE, LEAD_WORDS, REPORTED_SPEECH,
                                   Turns, alternation, fix_roles, parse_turns, sentences, sign_of)

W_ADDRESS = 1.0         # per agent turn that addresses the caller
W_STATEMENT = 3.0       # a caller's statement about themselves (relation, self, body)
STATEMENT_CAP = 6.0     # at most this much per kind and direction in one call (long calls repeat "my wife")
W_HANDOVER = 2.0        # the next speaker after a hand-over
W_NAME = 2.0            # first use of a caller name, gender from the name list
W_NAME_HONORIFIC = 3.0  # first use of a caller name said with Mr./Mrs./sir/ma'am
W_NAME_REPEAT = 0.5     # each later use of the same name
MIN_SCORE = 1.0         # a stretch needs at least this many points for a gender: one undisputed "sir" is enough
MIN_STRETCH = 2.0       # a stretch weaker than this (and with fewer than 2 clues) between others is noise

# --- address: the agent's sir / ma'am ---
ADDRESS_RE = re.compile(rf"\b(?:{alternation(HONORIFICS)})\b", re.I)
PAIR = re.compile(rf"(?:{alternation(HONORIFICS)})\s+(?:and|or)$|^(?:and|or)\s+(?:{alternation(HONORIFICS)})\b", re.I)
NOT_ADDRESS_BEFORE = {"the", "that", "this", "our", "your", "his", "her", "a", "an", "to", "told", "tell", "ask",
                      "asked", "with", "by", "for", "of", "if", "when", "other", "senior", "doctor"}
PUNCT = ",.!?;:-…\"'()"


def address_hits(text: str) -> tuple[int, int, list[str]]:
    """(male?, female?, words) for the forms of address in one agent turn."""
    male = female = 0
    words = []
    for m in ADDRESS_RE.finditer(text):
        before, after = text[:m.start()].rstrip(), text[m.end():].lstrip()
        prev = (re.findall(r"[A-Za-z']+", before) or [""])[-1].lower()
        joined = bool(before) and before[-1] in PUNCT
        if prev in NOT_ADDRESS_BEFORE and not joined:      # "the madam will tell you"; but "covered in that, sir"
            continue
        if PAIR.search(before) or PAIR.search(after):      # "reports for Ma'am and Sir": people talked about
            continue
        if not (not before or joined or prev in LEAD_WORDS or not after or after[0] in PUNCT):
            continue                                       # "if ma'am has had tears": a mention inside a sentence
        if sign_of(m.group(0)) > 0:
            male = 1
        else:
            female = 1
        words.append(m.group(0))
    return male, female, words


# --- statements about oneself ---
OWNER = rf"(?:[A-Z][a-z]+(?:\s[A-Z][a-z]+)?{A}s\s|his\s|her\s|the\s|their\s|your\s|patient{A}s\s)"
DESCRIBERS = r"(?:[\w-]+\s+){0,3}?"
SELF_MALE = (r"man|guy|gentleman|boy|widower|bachelor|businessman|salesman|policeman|serviceman|army\s*man|watchman|"
             r"workman|chairman|headmaster|husband|father|dad|grandfather|son")
SELF_FEMALE = (r"woman|lady|girl|widow|housewife|homemaker|businesswoman|saleswoman|policewoman|chairwoman|"
               r"headmistress|actress|waitress|wife|mother|mom|mum|grandmother|daughter")
BODY_FEMALE = (r"periods?|menstrual\s+\w+|menses|menstruation|menopause|pregnancy|delivery|deliveries|c-section|"
               r"caesarean|cesarean|uterus|womb|ovary|ovaries|pcos|pcod|breasts?|hysterectomy|miscarriage|"
               r"gyn(?:a)?ecologist|gynae|mammogram")
BODY_MALE = r"prostate|testicles?|scrotum|vasectomy|hydrocele|beard"


def _self(nouns: str) -> re.Pattern:
    # "a"/"an" only: "I am the father of Riya" is already a relation clue and must not count twice.
    return re.compile(rf"\b(?:{I_AM}\s+(?:a|an)\s+{DESCRIBERS}|(?:as|being)\s+a\s+{DESCRIBERS})(?:{nouns})\b(?!{A}s)", re.I)


def _body(parts: str, states: str) -> re.Pattern:
    return re.compile(rf"\bmy\s+(?:own\s+)?(?:{parts})\b|\bI\s+(?:had|have|got|went\s+through|am\s+going\s+through|"
                      rf"underwent)\s+(?:a\s+|my\s+)?(?:{parts})\b" + (states and rf"|{states}"), re.I)


FEMALE_STATES = (rf"\b(?:{I_AM}|I\s+was|when\s+I\s+was)\s+(?:\w+\s+)?(?:pregnant|expecting\s+a\s+baby|breastfeeding|"
                 rf"menopausal|post-?menopausal)\b|\bsince\s+I\s+(?:delivered|gave\s+birth)\b|\bI\s+gave\s+birth\b")

# (cue, +1 male / -1 female, pattern, keyword). Agent rules are about the caller's spouse.
CALLER_RULES = [
    ("relation", 1, re.compile(rf"\bmy\s+(?:wife|missus|mrs)\b", re.I), "my wife"),
    ("relation", -1, re.compile(r"\bmy\s+husband\b", re.I), "my husband"),
    ("relation", 1, re.compile(rf"\b{I_AM}\s+(?:speaking\s+as\s+)?{OWNER}(?:{KIN_MALE})\b"), "male family role"),
    ("relation", -1, re.compile(rf"\b{I_AM}\s+(?:speaking\s+as\s+)?{OWNER}(?:{KIN_FEMALE})\b"), "female family role"),
    ("self", 1, _self(SELF_MALE), "self: man"),
    ("self", -1, _self(SELF_FEMALE), "self: woman"),
    ("body", 1, _body(BODY_MALE, ""), "body: male"),
    ("body", -1, _body(BODY_FEMALE, FEMALE_STATES), "body: female"),
]
AGENT_RULES = [
    ("relation", 1, re.compile(r"\byour\s+(?:wife|missus)\b", re.I), "agent: your wife"),
    ("relation", -1, re.compile(r"\byour\s+husband\b", re.I), "agent: your husband"),
]

# --- hand-over: "let me give the phone to my wife", "my husband will talk to you" ---
_TO = rf"(?:my\s+(?P<kin>{KIN_MALE}|{KIN_FEMALE})|(?P<kin2>him|her))"
HANDOVER = [
    re.compile(rf"\b(?:give|giving|hand|handing|pass|passing)\s+(?:the\s+)?(?:phone|call|line|it|mobile)\s+(?:over\s+)?"
               rf"to\s+{_TO}\b", re.I),
    re.compile(rf"\bmy\s+(?P<kin>{KIN_MALE}|{KIN_FEMALE})\s+(?:will|wants\s+to|would\s+like\s+to|is\s+going\s+to|can)\s+"
               rf"(?:talk|speak)\s+(?:to|with)\s+you\b", re.I),
    re.compile(rf"\byou\s+(?:can\s+|please\s+)?(?:talk|speak)\s+(?:to|with)\s+{_TO}\b", re.I),
    re.compile(rf"\b(?:please\s+)?(?:talk|speak)\s+(?:to|with)\s+{_TO}\s*,?\s*(?:she|he)\s+is\s+(?:here|on\s+the\s+line)\b",
               re.I),
]


def handover_sign(text: str) -> int:
    """+1 / -1 when this caller turn hands the phone to a man / woman, else 0."""
    for rx in HANDOVER:
        m = rx.search(text)
        if m:
            word = (m.group("kin") or m.groupdict().get("kin2") or "").lower()
            return 1 if word == "him" or re.fullmatch(KIN_MALE, word) else -1
    return 0


# --- putting it together ---
def find_clues(turns: Turns) -> list[dict]:
    """Every clue in the call: {"cue", "points", "turn", "keyword", "text"}."""
    clues: list[dict] = []
    used: dict[tuple[str, int], float] = {}

    def add(cue, points, turn, keyword):
        clues.append({"cue": cue, "points": points, "turn": turn, "keyword": keyword, "text": turns[turn][1][:160]})

    for i, (role, text) in enumerate(turns):
        if role == "agent":
            male, female, words = address_hits(text)
            if male != female:
                add("address", W_ADDRESS if male else -W_ADDRESS, i, words[0].lower())
            rules, said = AGENT_RULES, text
        else:
            rules = CALLER_RULES
            said = " ".join(s for s in sentences(text) if not REPORTED_SPEECH.search(s))
            nxt = next((k for k in range(i + 1, len(turns)) if turns[k][0] == "customer"), None)
            if nxt is not None and handover_sign(text):
                sign = handover_sign(text)
                add("handover", sign * W_HANDOVER, nxt, "handover to a " + ("man" if sign > 0 else "woman"))
        for cue, sign, rx, keyword in rules:
            # "my wife" is the caller's wife even in "my wife ... and she said"; only a self or body claim can be
            # someone else's words ("she said I am pregnant").
            if rx.search(text if cue == "relation" else said) and used.get((cue, sign), 0) < STATEMENT_CAP:
                used[(cue, sign)] = used.get((cue, sign), 0) + W_STATEMENT
                add(cue, sign * W_STATEMENT, i, keyword)

    for n in caller_names(turns):
        first = W_NAME_HONORIFIC if n["reason"].startswith("honorific") else W_NAME
        for k, turn in enumerate(n["turns"]):
            add("name", n["sign"] * (first if k == 0 else W_NAME_REPEAT), turn,
                f"name {n['name']}" + (" again" if k else ""))
    return sorted(clues, key=lambda c: c["turn"])


def stretches(clues: list[dict]) -> list[list[dict]]:
    """Clues that point the same way in a row, in call order. A weak stretch between others is noise and set aside
    (its clues get "noise": True); a caller's own statement is never noise."""
    runs: list[list[dict]] = []
    for c in (c for c in clues if c["points"]):
        if runs and (runs[-1][0]["points"] > 0) == (c["points"] > 0):
            runs[-1].append(c)
        else:
            runs.append([c])
    while len(runs) > 1:
        weak = [k for k, r in enumerate(runs) if all(abs(c["points"]) < W_STATEMENT for c in r)
                and (len(r) < 2 or sum(abs(c["points"]) for c in r) < MIN_STRETCH)]
        if not weak:
            break
        k = min(weak, key=lambda k: (sum(abs(c["points"]) for c in runs[k]), k))
        for c in runs.pop(k):
            c["noise"] = True
        merged: list[list[dict]] = []
        for r in runs:  # neighbours of the same direction join up again
            if merged and (merged[-1][0]["points"] > 0) == (r[0]["points"] > 0):
                merged[-1] += r
            else:
                merged.append(r)
        runs = merged
    return runs


def gender_of(score: float) -> str:
    return "male" if score >= MIN_SCORE else "female" if score <= -MIN_SCORE else "unknown"


def classify(transcript: str, force: bool = False) -> dict:
    """{"gender": male | female | both | unknown, "score", "speakers": [{gender, first_turn, last_turn, score}],
    "labels_swapped", "evidence": [clues]} for one call."""
    turns, swapped = fix_roles(parse_turns(transcript if isinstance(transcript, str) else ""))
    clues = find_clues(turns)
    speakers = []
    for run in stretches(clues):
        score = round(sum(c["points"] for c in run), 2)
        speakers.append({"gender": gender_of(score), "first_turn": run[0]["turn"], "last_turn": run[-1]["turn"],
                         "score": score})
    genders = {s["gender"] for s in speakers} - {"unknown"}
    total = round(sum(s["score"] for s in speakers), 2)
    if len(genders) > 1:
        gender = "both"
    elif genders:
        gender = genders.pop()
    else:
        gender = ("male" if total > 0 else "female") if force and total else "unknown"
    return {"gender": gender, "score": total, "speakers": speakers, "labels_swapped": swapped, "evidence": clues}
