"""The caller's own name, and its gender, only when the transcript shows the name is theirs.

A name is the caller's through one of four patterns. On an outbound call the agent already knows the name, so a caller
who does not object when the agent uses it is taken to be that person.

  P1 self-introduction  the caller says it, anywhere: "My name is Zayan", "Myself Ritesh", "I am Meera speaking",
                        "Call me Tanishq", "Okay sir, Tanishq here". Not "her name is Riya", "Riya here is my daughter",
                        "I am Riya's mother", "she said my name is Riya".
  P2 identity check     the agent asks "Am I speaking with Rivan ji?" and the caller does not object ("Tell me.").
                        "No...", "Who is speaking?" and "I am Renu's husband speaking" do not count.
  P3 name question      the agent asks the caller's own name and the reply is just a name: "Your good name?" -> "Ritesh".
  P4 name address       the agent addresses the caller by name and the caller carries on: "So Vikram ji, ...",
                        "Hi, Leela ma'am.", "Mr. Pranav, ...". A bare "Naren, ..." only adds a use to a name already found.

Objections ("I am not X", "X is not here", "Who is X?", "I am X's husband", "speaking for X", "wrong number") anywhere
after the name is used cancel it. A name is also never the caller's when the call shows it belongs to someone else: the
agent ("My name is Saira, sir", "Vedant from Aster Vale"), a patient or relative, a doctor, a place, or a possessive.

Gender comes from the honorific the agent uses with the name ("Mr. Pranav", "Leela ma'am"), otherwise from the public
name list (data/names/SOURCES.md): a name gets a gender only when every source agrees, none calls it shared, and one is
MIN_SHARE sure.
"""
import csv
import gzip
import re
from functools import lru_cache
from pathlib import Path

from gender_detection.text import (APOS as A, HONORIFICS, I_AM, KIN_ANY, NOT_A_NAME, LEAD_WORDS, REPORTED_SPEECH,
                                   TITLES, Turns, alternation, next_customer, sentences, sign_of)

NAMES_CSV = Path(__file__).resolve().parent.parent / "data" / "names" / "name_gender_sources.csv.gz"
MIN_RECORDS = 1000    # Indian electoral-roll records needed before the rolls get a vote
MIN_UCI = 100         # US/UK/Canada/Australia records needed before that source gets a vote
MIN_COUNTRIES = 3     # WGND countries (outside India) needed before the world average gets a vote
MIN_SHARE = 0.98      # at least one source must give the name this share of one gender
MIXED_BELOW = 0.75    # a source with a majority below this (under 3:1) says the name is used by both genders

# --- building blocks ---
TITLE_WORDS = alternation(t.capitalize() for t in TITLES)   # "Mr", "Mrs": titles are written capitalised
TITLE = rf"(?:(?:{TITLE_WORDS})\.?\s+)?"
NAME = r"([A-Z][a-z]{1,20})"
SURNAMES = r"(?:\s+[A-Z][a-zA-Z]*\.?){0,3}"
HON = alternation(list(HONORIFICS) + ["ji"])
AFTER_NAME = rf"(?=\s*(?:$|[,.!?]|(?i:speaking|here|from|and|{HON})\b))"  # the name ends the phrase: not "Riya's"
END = r"\s*(?:[,.!?]|$)"
LEAD = rf"(?:(?i:{alternation(LEAD_WORDS)})[,.]?\s+)"
SAYS_OWN_NAME = rf"(?i:my\s+(?:good\s+|full\s+)?name\s+is|myself|{I_AM}|call\s+me|it{A}s\s+me,?|this\s+is\s+me,?)"
SAYS_A_NAME = (rf"(?i:my\s+(?:good\s+|full\s+)?name\s+is|(?:her\s+|his\s+|the\s+)?(?:patient{A}?s\s+)?name\s+is|myself|"
               rf"{I_AM}|it{A}s)")
NOT_POSSESSIVE = r"(?:It|That|What|Let|He|She|There|Here|Who|This|Where|How)"
POSSESSIVE = rf"\b(?!{NOT_POSSESSIVE}{A})([A-Z][a-z]+){A}s\b"
DOCTOR = r"\b(?:Dr|Doctor|doctor)\.?\s+([A-Z][a-z]+)"

# A sentence with any of these is (or may be) about someone other than the caller.
OTHER_PERSON = re.compile(rf"\b(?i:{KIN_ANY})\b|\b(?i:her|his|their)\s+(?i:good\s+|full\s+)?(?i:name)\b|"
                          rf"\b(?i:name\s+of\s+the)\b|{DOCTOR}|{POSSESSIVE}")

# P1: the caller names themselves (holds whatever else the sentence says), or presents themselves without "I", which
# could also present someone else ("Riya here is my daughter") and so needs a sentence free of other people.
FIRST_PERSON_NAME = re.compile(rf"\b{SAYS_OWN_NAME}\s+{TITLE}{NAME}{SURNAMES}{AFTER_NAME}")
PRESENTING_NAME = [
    re.compile(rf"\b(?i:this\s+is|it{A}s)\s+{TITLE}{NAME}{SURNAMES},?\s+(?i:speaking|here|this\s+side|{HON})\b"),
    re.compile(rf"(?:^|[,;]\s*){LEAD}?{NAME}{SURNAMES}\s+(?i:speaking|here|this\s+side)\b"),
    re.compile(rf"\b(?i:this\s+side)\s+{TITLE}{NAME}{SURNAMES}{AFTER_NAME}"),
]
# P2: the agent checks who it is talking to. Must be a question.
IDENTITY_CHECK = re.compile(
    rf"\b(?i:am\s+I\s+(?:speaking|talking)\s+(?:with|to)|is\s+this|is\s+it|are\s+you|you\s+are|your\s+name\s+is)\s+"
    rf"(?P<hon>(?:{TITLE_WORDS})\.?\s+)?(?P<name>[A-Z][a-zA-Z]*\.?){SURNAMES}(?:\s+(?i:ji))?"
    rf"\s*(?:,?\s*(?i:right|correct|na))?\s*\?")
# P3: the agent asks the caller's own name (no relative between "your" and "name").
ASKS_OWN_NAME = re.compile(rf"\byour\s+(?:good\s+|full\s+|first\s+)?name\b|\bgood\s+name\s*(?:please|{HON})?\s*\?", re.I)
BARE_NAME_REPLY = re.compile(rf"^\s*(?:(?i:yes|okay|ok|sure)[,.]?\s+)?(?:{SAYS_A_NAME}\s+)?{TITLE}{NAME}{SURNAMES}"
                             rf"\s*(?:,?\s*(?i:{HON}))?\s*[.!]?\s*$")
# P4: the agent addresses someone by name: "Mr. Kartik,", "Pooja ji,", "Leela ma'am.", "Hi Naren,".
ADDRESS_FORMS = [
    re.compile(rf"\b(?P<hon>{TITLE_WORDS})\.?\s+(?P<name>[A-Z][a-zA-Z]*\.?)(?:\s+[A-Z][a-zA-Z]*\.?){{0,3}}{END}"),
    re.compile(rf"\b{LEAD}?(?P<name>[A-Z][a-z]{{1,20}})(?:\s+[A-Z][a-z]+){{0,3}}\s+(?P<hon>(?i:{HON})){END}"),
    re.compile(rf"^{LEAD}(?P<name>[A-Z][a-z]{{1,20}})(?:\s+[A-Z][a-z]+){{0,3}}\s*[,?!]"),
]
BARE_ADDRESS = re.compile(r"^(?P<name>[A-Z][a-z]{1,20})(?:\s+[A-Z][a-z]+){0,3}\s*,")
WRONG_NUMBER = r"\b(?i:wrong\s+number)\b"
LOCAL_OBJECTION = re.compile(rf"^\s*(?i:no|not)\b|\b(?i:who\s+(?:is|are)\s+(?:this|speaking|you|calling))\b|{WRONG_NUMBER}")

# Names the call shows to be someone else's.
BLOCKS = [
    (re.compile(POSSESSIVE), "possessive"),
    (re.compile(DOCTOR), "a doctor's name"),
    (re.compile(rf"\b(?i:{KIN_ANY})\s+(?:(?i:is|named|called)\s+)?{TITLE}([A-Z][a-z]+)"), "a relative or patient"),
    (re.compile(r"\b(?:from|in|at|near)\s+([A-Z][a-z]+)"), "a place"),
]
AGENT_OWN_NAME = [re.compile(rf"\b(?i:my\s+name\s+is|myself|{I_AM}|this\s+is)\s+{TITLE}{NAME}"),
                  re.compile(rf"\b{NAME}(?:\s+[A-Z][a-z]+)?,?\s+(?i:from|calling\s+from|speaking\s+from)\s+"
                             rf"(?:Aster|(?i:the\s+(?:doctor|clinic|hospital|team)|our\s+(?:clinic|hospital|team)))")]
ASKS_OTHER_NAME = re.compile(rf"\b(?:{KIN_ANY})(?:{A}s)?\s+(?:good\s+|full\s+)?name\b|\bname\s+of\s+the\s+(?:{KIN_ANY})\b|"
                             r"\b(?:her|his|their)\s+(?:good\s+|full\s+)?name\b|\bpatient", re.I)
NAME_IN_REPLY = re.compile(rf"\s*(?:{SAYS_A_NAME}\s+)?{TITLE}{NAME}")


def objection_to(name: str) -> re.Pattern:
    """A caller saying the name is not theirs."""
    n = re.escape(name)
    return re.compile(rf"\b(?i:{I_AM}|this\s+is|it{A}s|it\s+is)\s+not\s+{n}\b|\bnot\s+{n}\b|\b{n}\s+(?i:is\s+not|isn{A}t)\b|"
                      rf"\b(?i:who\s+is)\s+{n}\b|\b{n}{A}s\s+(?i:{KIN_ANY})\b|"
                      rf"\b(?i:speaking|calling)\s+(?i:for|on\s+behalf\s+of)\s+{n}\b|{WRONG_NUMBER}")


# --- the name list ---
@lru_cache(maxsize=1)
def _table() -> dict[str, tuple]:
    """name -> (rolls_f, rolls_m, wgnd_in_f, wgnd_in_m, wgnd_world_m_share or None, wgnd_world_countries, uci_f, uci_m)"""
    if not NAMES_CSV.exists():
        raise FileNotFoundError(f"name list missing: {NAMES_CSV} (rebuild it with scripts/build_names.py)")
    with gzip.open(NAMES_CSV, "rt", encoding="utf-8") as f:
        rows = csv.reader(f)
        next(rows)
        return {n: (int(rf), int(rm), float(wf), float(wm), float(ws) if ws else None, int(wc), int(uf), int(um))
                for n, rf, rm, wf, wm, ws, wc, uf, um in rows}


def _votes(row: tuple) -> list[tuple[str, int, float, str]]:
    """(source, +1 male / -1 female, share of that gender, support) for each source that knows the name well enough."""
    rf, rm, wf, wm, ws, wc, uf, um = row
    votes = []
    for source, f, m, ok, support in (("Indian rolls", rf, rm, rf + rm >= MIN_RECORDS, f"{rf + rm:,} records"),
                                      ("US/UK/CA/AU", uf, um, uf + um >= MIN_UCI, f"{uf + um:,} records"),
                                      ("WGND India", wf, wm, wf + wm > 0, "sources"),
                                      ("WGND world", 1 - (ws or 0), ws or 0, ws is not None and wc >= MIN_COUNTRIES,
                                       f"{wc} countries")):
        if ok:
            votes.append((source, 1 if m > f else -1, max(f, m) / (f + m), support))
    return votes


def decide(row: tuple) -> dict:
    """{"sign", "reason"} for a name's source row: a gender only when every source agrees, none calls the name shared
    and one is MIN_SHARE sure. Also used by scripts/build_names.py to keep only names that give a gender."""
    votes = _votes(row)
    said = "; ".join(f"{s}: {sh:.0%} {'male' if g > 0 else 'female'} ({sup})" for s, g, sh, sup in votes)
    if not votes:
        return {"sign": 0, "reason": "not in the name datasets"}
    if any(sh < MIXED_BELOW for _, _, sh, _ in votes):
        return {"sign": 0, "reason": f"used by both genders - {said}"}
    if len({g for _, g, _, _ in votes}) > 1:
        return {"sign": 0, "reason": f"sources disagree - {said}"}
    if not any(sh >= MIN_SHARE for _, _, sh, _ in votes):
        return {"sign": 0, "reason": f"no source is {MIN_SHARE:.0%} sure - {said}"}
    return {"sign": votes[0][1], "reason": f"{'male' if votes[0][1] > 0 else 'female'} - {said}"}


def lookup(name: str) -> dict:
    """{"sign": +1 male / -1 female / 0, "reason"} for a first name."""
    key = name.lower().rstrip(".")
    if key in NOT_A_NAME:
        return {"sign": 0, "reason": "not a personal name"}
    row = _table().get(key)
    return decide(row) if row else {"sign": 0, "reason": "not in the name list (or not one gender)"}


# --- whose name is it ---
def blocked_names(turns: Turns) -> dict[str, str]:
    """Names this call shows to belong to someone other than the caller, with why."""
    blocked: dict[str, str] = {}

    def block(match, why):
        if match:
            blocked.setdefault(match.group(1).lower(), why)

    for i, (role, text) in enumerate(turns):
        if role == "agent":
            for s in sentences(text):
                for rx in AGENT_OWN_NAME:
                    for m in rx.finditer(s):
                        block(m, "the agent's own name")
            reply = next_customer(turns, i)
            questions = [q for q in sentences(text) if q.endswith("?") or re.search(r"\bname\b", q, re.I)]
            if reply and any(ASKS_OTHER_NAME.search(q) for q in questions):
                block(NAME_IN_REPLY.match(reply), "the patient's or a relative's name")
        elif ASKS_OWN_NAME.search(text) and i + 1 < len(turns) and turns[i + 1][0] == "agent":
            block(NAME_IN_REPLY.match(turns[i + 1][1]), "the agent's own name")  # the caller asked the agent's name
        for rx, why in BLOCKS:
            for m in rx.finditer(text):
                block(m, why)
    return blocked


def caller_names(turns: Turns) -> list[dict]:
    """The names shown to be the caller's, each with name, sign (+1 / -1 / 0), reason, patterns and the turns where it
    was given or used, in call order. Blocked or objected names are listed with sign 0."""
    blocked = blocked_names(turns)
    lower_words = {w for _, t in turns for w in re.findall(r"\b[a-z]+\b", t)}  # "look", "alright": words, not names
    found: dict[str, dict] = {}
    bare = []

    def hit(name, pattern, turn, text, hon=None):
        key = name.lower().rstrip(".")
        if key in NOT_A_NAME:
            return
        f = found.setdefault(key, {"name": name.rstrip("."), "patterns": [], "uses": {}, "honorifics": set()})
        if pattern not in f["patterns"]:
            f["patterns"].append(pattern)
        f["uses"].setdefault(turn, text)
        if sign_of(hon or ""):
            f["honorifics"].add(sign_of(hon))

    for i, (role, text) in enumerate(turns):
        if role == "customer":
            for s in sentences(text):
                if REPORTED_SPEECH.search(s):  # "she said my name is Riya" is someone else talking
                    continue
                for rx in [FIRST_PERSON_NAME] + ([] if OTHER_PERSON.search(s) else PRESENTING_NAME):
                    m = rx.search(s)
                    if m:
                        hit(m.group(1), "P1 self-introduction", i, s)
                        break
            continue
        reply = next_customer(turns, i)
        if not any(r == "customer" for r, _ in turns[i + 1:]):
            continue  # nobody answers: nothing is confirmed
        for s in sentences(text):
            if OTHER_PERSON.search(s):
                continue
            check = IDENTITY_CHECK.search(s)
            if check and reply is not None and LOCAL_OBJECTION.search(reply):
                continue  # "Am I speaking with Pooja ji?" -> "No, she is not here."
            if check:
                hit(check.group("name"), "P2 identity check", i, f"{s} -> {reply or ''}", (check.group("hon") or "").strip())
            elif reply and ASKS_OWN_NAME.search(s) and not OTHER_PERSON.search(sentences(reply)[0]):
                m = BARE_NAME_REPLY.match(sentences(reply)[0])
                if m:
                    hit(m.group(1), "P3 name question", i + 1, f"{s} -> {sentences(reply)[0]}")
            for form, rx in enumerate(ADDRESS_FORMS):
                for a in rx.finditer(s):
                    key, hon = a.group("name").lower(), (a.group("hon") or "").lower() if "hon" in rx.groupindex else ""
                    if re.search(r"\b(?:Dr|Doctor|doctor)\.?\s*$", s[:a.start("name")]):
                        continue
                    # Without a title, a word is a name only if the name list knows it, the call never writes it in
                    # lower case and it is not a common word - unless it is said with "ji" ("Arinveer ji").
                    if form and (key in lower_words or key in NOT_A_NAME
                                 or (key not in _table() and hon != "ji" and key not in found)):
                        continue
                    hit(a.group("name"), "P4 name address", i, f"{s} -> {reply or ''}", hon)
            b = BARE_ADDRESS.match(s)
            if b and b.group("name").lower() not in lower_words:
                bare.append((b.group("name"), i, f"{s} -> {reply or ''}"))
    for name, i, text in bare:  # "Naren, how old would you be?" only adds a use to a name already found
        if name.lower() in found:
            hit(name, "P4 name address", i, text)

    out = []
    for key, f in found.items():
        uses = sorted(f["uses"].items())
        later = " ".join(t for r, t in turns[uses[0][0]:] if r == "customer")
        objection = objection_to(f["name"]).search(later)
        info = lookup(f["name"])
        if key in blocked:
            info = {"sign": 0, "reason": f"blocked: {blocked[key]}"}
        elif objection:
            info = {"sign": 0, "reason": f"objection: {objection.group(0)!r}"}
        elif len(f["honorifics"]) == 1:
            sign = next(iter(f["honorifics"]))
            info = {"sign": sign, "reason": f"honorific with the name ({'male' if sign > 0 else 'female'}); "
                                            f"name list: {info['reason']}"}
        out.append({"name": f["name"], "patterns": f["patterns"], "turns": [t for t, _ in uses],
                    "texts": [x for _, x in uses], **info})
    return sorted(out, key=lambda f: f["turns"][0])
