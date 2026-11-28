"""caller_names(): a name counts for the caller only when the transcript shows it is theirs."""
from gender_detection.gender import parse_turns
from gender_detection.names import caller_names, lookup, sentences


def names(transcript):
    """{name: sign} for the names shown to be the caller's (sign 0 = found but no gender: blocked, objected,
    missing from the rolls or ambiguous)."""
    return {h["name"]: h["sign"] for h in caller_names(parse_turns(transcript))}


# --- P1: the caller introduces themselves ---
def test_my_name_is():
    assert names("Customer: My name is Vikram.") == {"Vikram": 1}


def test_i_am_x_speaking():
    assert names("Customer: Hello sir, I am Pooja speaking.") == {"Pooja": -1}


def test_myself():
    assert names("Customer: Myself Vikram, sir.") == {"Vikram": 1}


def test_i_am_relative_of_x_is_not_a_name():
    assert names("Customer: Yes, I am Renu's husband speaking.") == {}


def test_someone_elses_name_is_skipped():
    assert names("Customer: It is for my nani, her name is Pooja.") == {}
    assert names("Customer: My mother's name is Kavita.") == {}
    assert names("Customer: Pooja here is my daughter, she has the pain.") == {}
    assert names("Customer: I am Pooja's father.") == {}
    assert names("Customer: She said my name is Pooja, write that.") == {}


def test_own_name_counts_even_when_calling_for_someone_else():
    assert names("Customer: My name is Vikram and I am calling for my father.") == {"Vikram": 1}
    assert names("Customer: I am Pooja, calling about my mother's knee.") == {"Pooja": -1}


def test_own_name_anywhere_in_the_call():
    assert names("Customer: Okay sir, Vikram here.") == {"Vikram": 1}
    assert names("Customer: Hi, this side Vikram.") == {"Vikram": 1}
    assert names("Customer: You can call me Pooja.") == {"Pooja": -1}
    assert names("Customer: Yes, it's me, Vikram.") == {"Vikram": 1}
    t = "Agent: Hello.\nCustomer: Knee pain.\nAgent: Okay.\nCustomer: By the way, I am Vikram, sir."
    assert names(t) == {"Vikram": 1}


def test_this_is_place_is_not_a_name():
    assert names("Customer: Yes, this is Aruna.") == {}
    assert names("Customer: Yes, this is Vikram speaking.") == {"Vikram": 1}


# --- P2: the agent checks who it is talking to and the caller does not object ---
def test_identity_check_with_yes():
    assert names("Agent: Am I speaking with Vikram ji?\nCustomer: Yes, tell me.") == {"Vikram": 1}
    assert names("Agent: And your name is Pooja, right?\nCustomer: Yes, yes.") == {"Pooja": -1}


def test_identity_check_without_yes_still_counts_when_not_objected():
    assert names("Agent: Good morning sir, am I speaking with Vikram ji?\nCustomer: Tell me.") == {"Vikram": 1}


def test_identity_check_answered_by_someone_else():
    # Found, but given no gender: the reply shows it is someone else's name.
    assert names("Agent: Am I speaking with Pooja ji?\nCustomer: Yes, I am Pooja's husband speaking.") == {"Pooja": 0}
    assert names("Agent: Am I speaking with Pooja ji?\nCustomer: No, she is not here.") == {}
    assert names("Agent: Hi, am I speaking to Mr. Vikram?\nCustomer: Who is speaking?") == {}


def test_identity_check_without_reply_or_without_question_mark():
    assert names("Agent: Am I speaking with Vikram ji?") == {}  # no caller turn after it
    assert names("Agent: I was speaking with Vikram yesterday.\nCustomer: Yes.") == {}


# --- P3: the agent asks the caller's own name ---
def test_name_question_bare_reply():
    assert names("Agent: What would be your good name, sir?\nCustomer: Ritesh Arun Vaid.") == {"Ritesh": 1}
    assert names("Agent: Okay, please tell me your name.\nCustomer: Kavita Vedar.") == {"Kavita": -1}


def test_name_question_in_a_sentence_about_the_doctor():
    t = "Agent: The doctor examines first, what is your good name?\nCustomer: Vikram Venn."
    assert names(t) == {"Vikram": 1}


def test_question_about_a_relative_or_patient():
    assert names("Agent: What is your father's good name?\nCustomer: Devendra Vaid.") == {}
    assert names("Agent: Tell me the patient's name.\nCustomer: Pooja.") == {}
    assert names("Agent: And what is her name?\nCustomer: Pooja.") == {}


def test_reply_that_is_more_than_a_name_is_skipped():
    assert names("Agent: What is your name?\nCustomer: Pooja is my daughter, I am calling for her.") == {}


# --- P4: the agent addresses the caller by name and the caller does not object ---
def test_name_with_ji_and_no_objection():
    assert names("Agent: So Vikram ji, where are you speaking from?\nCustomer: From Aruna.") == {"Vikram": 1}


def test_name_with_honorific_gives_gender_without_the_rolls():
    assert names("Agent: Hi, Leela ma'am.\nCustomer: Yes, sir.") == {"Leela": -1}  # rolls: only 95% female
    assert names("Agent: So, see here Mr. Pranav, the procedures are simple.\nCustomer: Okay.") == {"Pranav": 1}
    assert names("Agent: Hi, good morning, am I speaking to Mr. R S Dheer?\nCustomer: Yes.") == {"R": 1}


def test_greeting_then_name():
    assert names("Agent: Hi Vikram, I am calling from Aster Vale Pain Clinic.\nCustomer: Yes.") == {"Vikram": 1}


def test_objection_to_the_name_later_in_the_call():
    t = "Agent: So Pooja ji, how is the pain?\nCustomer: Sorry, I am not Pooja, she is my wife."
    assert names(t) == {"Pooja": 0}


def test_no_about_something_else_is_not_an_objection():
    t = "Agent: So Pooja ji, can you come tomorrow?\nCustomer: It's not possible tomorrow, ma'am."
    assert names(t) == {"Pooja": -1}


def test_name_used_without_any_reply_is_not_confirmed():
    assert names("Agent: So Vikram ji, I will send the details.") == {}


def test_third_person_ji_is_not_an_address():
    assert names("Agent: Tushar ji gave me your number.\nCustomer: Yes.") == {}


def test_ordinary_words_before_sir_are_not_names():
    assert names("Agent: Alright sir.\nCustomer: Okay.\nAgent: Look, we have centers.\nCustomer: Okay.") == {}
    assert names("Agent: In sir, the procedure is simple.\nCustomer: Okay.\nAgent: But sir, wait.\nCustomer: Ok.") == {}


def test_agent_name_given_when_caller_asks_is_blocked():
    t = "Customer: What is your name, sir?\nAgent: Neel, Neel.\nCustomer: Okay, Neel."
    assert names(t).get("Neel", 0) == 0
    t = "Agent: Vedant, Vedant from Aster Vale Care.\nCustomer: Sure.\nAgent: Okay Vedant ji, fine.\nCustomer: Ok."
    assert names(t).get("Vedant", 0) == 0


def test_place_is_not_a_name():
    t = "Customer: I am speaking from Aruna.\nAgent: Okay, Aruna, which area?\nCustomer: East side."
    assert names(t).get("Aruna", 0) == 0


def test_bare_name_only_adds_to_a_known_name():
    assert names("Agent: Naren, how old would you be?\nCustomer: 60.") == {}
    t = "Agent: What is your name?\nCustomer: Vikram.\nAgent: Vikram, how old would you be?\nCustomer: 60."
    res = {h["name"]: h for h in caller_names(parse_turns(t))}
    assert res["Vikram"]["turns"] == [1, 2]


# --- blocks: names shown to be someone else's anywhere in the call ---
def test_agent_own_name_is_blocked():
    t = "Customer: What is your name?\nAgent: My name is Vikram, sir.\nCustomer: Vikram speaking? Okay."
    assert names(t).get("Vikram", 0) == 0


def test_patient_name_blocks_later_self_claim():
    t = ("Agent: Tell me the patient's name.\nCustomer: Pooja.\nAgent: And your name is Pooja, right?\n"
         "Customer: Yes.")
    assert names(t) == {"Pooja": 0}


def test_names_of_both_genders_are_kept_as_two_people():
    t = "Customer: My name is Vikram.\nCustomer: Hello, I am Pooja speaking."
    assert names(t) == {"Vikram": 1, "Pooja": -1}


# --- helpers ---
def test_sentences_do_not_split_after_titles_or_initials():
    assert sentences("Hi, am I speaking to Mr. R. S. Dheer? Yes.") == ["Hi, am I speaking to Mr. R. S. Dheer?", "Yes."]


def test_lookup_thresholds():
    assert lookup("Vikram")["sign"] == 1 and lookup("Pooja")["sign"] == -1
    assert lookup("Kiran")["sign"] == 0        # unisex
    assert lookup("Zzyzx")["sign"] == 0        # in no dataset


def test_lookup_combines_sources():
    assert lookup("Zayan")["sign"] == 1        # missing from the Indian rolls; male everywhere else
    assert lookup("Meera")["sign"] == -1       # rolls only 79% female, the other sources all 100% female
    assert lookup("Sana")["sign"] == 0         # rolls say male, the others female: disputed, so no gender
    assert lookup("Suman")["sign"] == 0        # shared: half female in WGND India
    assert lookup("Monday")["sign"] == 0       # not a personal name
