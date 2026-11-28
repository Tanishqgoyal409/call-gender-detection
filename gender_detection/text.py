"""Shared word lists and transcript parsing. Defined once here and used by gender.py (cues) and names.py (names)."""
import re

APOS = "['’]"                        # a straight or curly apostrophe
I_AM = rf"(?:I\s+am|I{APOS}m)"

# Words of address with a fixed gender (the agent to the caller), and titles before a name. +1 male, -1 female.
# Loose words are left out on purpose: "brother" / "bhai" are said to anyone, and "ji" is used for men and women.
HONORIFICS = {"sir": 1, "uncle": 1, "ma'am": -1, "maam": -1, "mam": -1, "madam": -1, "madame": -1, "aunty": -1,
              "auntie": -1}
TITLES = {"mr": 1, "mrs": -1, "ms": -1, "miss": -1}


def alternation(words) -> str:
    """Regex alternation of words, longest first, where a straight apostrophe also matches a curly one."""
    return "|".join(re.escape(w).replace("'", APOS) for w in sorted(words, key=len, reverse=True))


def sign_of(word: str) -> int:
    """+1 / -1 for an honorific or title ("sir", "Mrs."), 0 for anything else ("ji")."""
    w = word.lower().replace("’", "'").rstrip(".")
    return HONORIFICS.get(w) or TITLES.get(w) or 0


# English relation words. Male and female ones give the speaker's gender ("I am her father"); the others only show the
# sentence is about someone else. "mama" is left out: mother in English, maternal uncle in Hindi.
KIN_MALE = (r"husband|son|father|brother|grandson|grandfather|grandpa|nephew|dad|daddy|papa|uncle|"
            r"son-in-law|father-in-law|brother-in-law|stepfather|stepson")
KIN_FEMALE = (r"wife|daughter|mother|sister|granddaughter|grandmother|grandma|granny|niece|mom|mommy|mum|mummy|"
              r"aunt|aunty|auntie|daughter-in-law|mother-in-law|sister-in-law|stepmother|stepdaughter")
KIN_ANY = (rf"{KIN_MALE}|{KIN_FEMALE}|sons|daughters|parents?|in-laws?|grandparents?|cousin|relatives?|friend|"
           r"neighbou?r|colleague|boss|patients?|child|children|kid|baby|family")

# Words that may come right before a form of address or a name: "Okay sir", "Hi Naren,", "So Pooja ji,".
LEAD_WORDS = {"yes", "yeah", "no", "okay", "ok", "hi", "hello", "hey", "thanks", "thank", "you", "see", "look", "sorry",
              "right", "sure", "alright", "please", "well", "so", "and", "but", "good", "morning", "afternoon",
              "evening", "ji", "fine", "exactly", "correct", "great", "listen", "bye", "welcome", "dear", "namaskar",
              "namaste"}

# Capitalised words that are never a caller's name, even if a name list has them ("In", "May", "Monday").
NOT_A_NAME = LEAD_WORDS | set("""
monday tuesday wednesday thursday friday saturday sunday january february march april may june july august september
october november december india god doctor patient hospital clinic sir madam
a an the this that these those it its i me my mine we us our your he him his she her they them their who whom whose
which what where when why how or nor yet if then than because as since while though although in on at by for from to
of off out up down over under with without into onto upon about above below between through during before after again
also only just even still too ever never always often soon now here there is am are was were be been being do does did
done have has had having will would shall should can could may might must not all any each every some many more most
few less least other another such same own both either neither one two three four five six seven eight nine ten first
last next new old bad big small actually basically really absolutely definitely perfect nice very much noted
understood obviously certainly""".split())

REPORTED_SPEECH = re.compile(r"\b(?:she|he|they|her|his)\s+(?:said|says|told|tells|was\s+saying)\b", re.I)
_ABBREVIATION_END = re.compile(r"(?:\b(?:Mr|Mrs|Ms|Dr|St|Sr|Jr|Prof)|\b[A-Z])\.$")
_LABEL = re.compile(r"\s*(Agent|Customer|Caller|Patient|User|Executive|Representative)\s*:\s*(.*)", re.I)
_AGENT_LABELS = {"agent", "executive", "representative"}
_AGENT_INTRO = re.compile(rf"\b(?:{I_AM}|this\s+is)\b[^.?]{{0,30}}\b(?:speaking|calling)\s+from\b|"
                          r"\bhow\s+(?:can|may)\s+I\s+help\b|\bwe\s+(?:have\s+)?received\s+(?:a|an|your)\b", re.I)

Turns = list[tuple[str, str]]


def sentences(text: str) -> list[str]:
    """Sentences, not split after "Mr." / "Dr." / an initial ("Mr. R. S. Dheer")."""
    out: list[str] = []
    for piece in re.split(r"(?<=[.!?])\s+", text):
        if out and _ABBREVIATION_END.search(out[-1]):
            out[-1] += " " + piece
        elif piece.strip():
            out.append(piece.strip())
    return out


def parse_turns(transcript: str) -> Turns:
    """(role, text) per turn, role "agent" or "customer". A line without a speaker label continues the turn before it;
    lines before the first label are dropped."""
    turns: list[list[str]] = []
    for line in transcript.splitlines():
        m = _LABEL.match(line)
        if m:
            turns.append(["agent" if m.group(1).lower() in _AGENT_LABELS else "customer", m.group(2).strip()])
        elif turns and line.strip():
            turns[-1][1] += " " + line.strip()
    return [(r, t) for r, t in turns]


def fix_roles(turns: Turns) -> tuple[Turns, bool]:
    """Swap the labels of a call whose "customer" side is the one introducing itself from the clinic. Catches a call
    swapped as a whole, not single mislabelled lines."""
    intro = {"agent": 0, "customer": 0}
    for role, text in turns:
        m = _AGENT_INTRO.search(text)
        if m and "?" not in text[:m.end() + 1]:
            intro[role] += 1
    if intro["customer"] >= 2 and intro["agent"] == 0:
        return [("customer" if r == "agent" else "agent", t) for r, t in turns], True
    return turns, False


def next_customer(turns: Turns, i: int) -> str | None:
    """The caller's reply right after turn i, if the next turn is the caller's."""
    return turns[i + 1][1] if i + 1 < len(turns) and turns[i + 1][0] == "customer" else None
