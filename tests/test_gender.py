"""classify(): the gender of the person or people on the customer side, from rules alone. Each test is a short invented
transcript aimed at one rule."""
from gender_detection.gender import address_hits, classify


def g(transcript, **kw):
    return classify(transcript, **kw)["gender"]


def test_agent_sir_means_male_caller():
    assert g("Agent: Hello sir, I am Mehul from Aster Vale.\nCustomer: Hello.\nAgent: Yes, sir.\nAgent: Okay sir.") == "male"


def test_agent_maam_means_female_caller():
    assert g("Agent: Yes, ma'am.\nCustomer: I have knee pain.\nAgent: Okay, ma'am. Since when?") == "female"


def test_what_the_caller_calls_the_agent_is_ignored():
    # The caller says "sir" to the agent many times; the agent says ma'am to the caller.
    t = "Customer: Sir, sir, tell me.\nCustomer: Yes sir.\nCustomer: Okay sir.\nAgent: Yes, ma'am.\nAgent: Right, ma'am."
    assert g(t) == "female"


def test_mention_of_madam_is_not_an_address():
    assert address_hits("Yes, exactly the madam will tell you.")[:2] == (0, 0)  # the doctor
    assert address_hits("But if ma'am has had tears twice, there is a reason.")[:2] == (0, 0)  # the patient
    assert address_hits("I've already told ma'am about its treatment.")[:2] == (0, 0)
    assert address_hits("See sir, we have complete treatment.")[:2] == (1, 0)
    assert address_hits("Is there a disc bulge, sir?")[:2] == (1, 0)
    assert address_hits("Yes, so it will be covered in that, sir.")[:2] == (1, 0)  # comma: an address after all
    assert address_hits("Whatever reports you have for Ma'am and Sir, carry them.")[:2] == (0, 0)  # the parents


def test_one_turn_counts_once():
    assert classify("Agent: Sir, sir, sir, sir, sir.")["score"] == 1.0


def test_my_wife_and_my_husband():
    assert g("Customer: I will consult my wife and let you know.") == "male"
    assert g("Customer: My husband is away, I will tell you when he is back.") == "female"


def test_i_am_her_son():
    assert g("Customer: I am Renu's husband speaking.") == "male"
    assert g("Customer: I am his daughter, calling for my father.") == "female"
    assert g("Customer: I am Riya's father.") == "male"          # not Riya's name, but the speaker is male


def test_relation_words():
    assert g("Customer: I am Riya's papa.") == "male"
    assert g("Customer: I am her grandfather.") == "male"
    assert g("Customer: I am Riya's mother-in-law.") == "female"
    assert g("Customer: I am his aunt.") == "female"
    assert g("Customer: I am Riya's parent.") == "unknown"       # fits either gender
    assert g("Customer: I am Riya's mama.") == "unknown"         # mother in English, maternal uncle in Hindi


# --- (5) the caller describes themselves with a gendered noun ---
def test_self_described_with_gendered_noun():
    assert g("Customer: I am a retired army man, I have back pain.") == "male"
    assert g("Customer: I am a 60-year-old man.") == "male"
    assert g("Customer: I'm a housewife, so I am home all day.") == "female"
    assert g("Customer: I'm a single mother, so there is more pressure on me.") == "female"
    assert g("Customer: As a mother, I worry about this.") == "female"
    assert g("Customer: I'm a widow and live alone.") == "female"


def test_neutral_or_someone_elses_noun_is_not_a_cue():
    assert g("Customer: I am a teacher.") == "unknown"
    assert g("Customer: My son is a businessman.") == "unknown"
    assert g("Customer: I am a man's best friend.") == "unknown"


# --- (6) the caller's own sex-specific body or history ---
def test_own_female_body_or_history():
    assert g("Customer: The back pain started after my delivery.") == "female"
    assert g("Customer: I am pregnant, is the injection safe?") == "female"
    assert g("Customer: I went through menopause last year.") == "female"
    assert g("Customer: The whole body aches. I had a C-section.") == "female"


def test_own_male_body_or_history():
    assert g("Customer: My prostate was operated last year.") == "male"


def test_someone_elses_body_is_not_the_caller():
    assert g("Customer: Her periods are irregular.") == "unknown"
    assert g("Customer: She said I am pregnant.") == "unknown"
    assert g("Customer: My wife's delivery was last month.") == "male"   # "my wife" -> male; the delivery is hers


# --- (7) the caller hands the phone to someone ---
def test_handover_gives_the_next_speaker_gender():
    t = ("Customer: Wait, let me give the phone to my wife.\nCustomer: Hello?\nAgent: Yes, ma'am.\n"
         "Agent: Okay, ma'am.")
    res = classify(t)
    assert res["gender"] == "both"
    assert [s["gender"] for s in res["speakers"]] == ["male", "female"]


def test_you_can_talk_to_my_husband():
    t = "Customer: You can talk to my husband.\nCustomer: Hello, tell me.\nAgent: Okay, sir.\nAgent: Right, sir."
    assert g(t) == "both"


def test_consulting_is_not_a_handover():
    # She will talk to her husband later; nobody new comes on the line.
    res = classify("Customer: I will talk to my husband and tell you.\nCustomer: Okay, bye.")
    assert res["gender"] == "female" and not any(e["cue"] == "handover" for e in res["evidence"])


def test_loose_terms_are_not_gender_cues():
    # "brother" / "bhai" are said casually; "ji" is used for men and women.
    assert g("Customer: Brother, I can't hear you clearly.\nAgent: Okay, brother, tell me.") == "unknown"
    assert g("Agent: Okay bhai, tell me.\nCustomer: Yes.") == "unknown"
    assert g("Agent: So Arin ji, where is the pain?\nCustomer: In the back.") == "unknown"


def test_agent_your_husband():
    assert g("Agent: So when will your husband be back?") == "female"


def test_self_introduced_name():
    assert g("Customer: My name is Vikram.") == "male"
    assert g("Customer: Hello sir, I am Pooja speaking.") == "female"


def test_name_missing_or_ambiguous_in_rolls_gives_no_points():
    assert g("Customer: My name is Arinveer.") == "unknown"   # in none of the name datasets
    assert g("Customer: My name is Kiran.") == "unknown"      # used by both genders


def test_name_missing_from_indian_rolls_found_in_other_sources():
    assert g("Customer: My name is Zayan.") == "male"         # 100% male in US/UK/CA/AU and 9 WGND countries


def test_answer_to_your_name_question():
    assert g("Agent: What is your good name?\nCustomer: Kavita Vedar.") == "female"


def test_name_of_relative_is_not_the_caller():
    assert g("Agent: What is your father's good name?\nCustomer: Devendra Vaid.") == "unknown"


def test_asked_for_name_but_someone_else_answers():
    # The agent asks for Renu; her husband answers. Renu gets no points for the caller.
    res = classify("Agent: Am I speaking with Renu ji?\nCustomer: I am Renu's husband speaking.")
    assert res["gender"] == "male" and all(e["points"] == 0 for e in res["evidence"] if e["cue"] == "name")


def test_third_person_ji_is_not_the_caller():
    res = classify("Agent: Mr. Kartik, Tushar ji gave me your number.\nCustomer: Yes.")
    assert not any("Tushar" in e["keyword"] for e in res["evidence"] if e["cue"] == "name")


def test_title():
    assert g("Agent: So Mr. Naren, how old would you be?\nCustomer: Sixty.") == "male"
    assert g("Agent: Okay, Mrs. Sharma, when can you come?\nCustomer: Monday.") == "female"


def test_title_of_a_relative_is_not_the_caller():
    assert g("Agent: And your father Mr. Devendra, how old is he?\nCustomer: 72.") == "unknown"


# --- more than one person on the customer side ---
def test_two_people_on_the_line():
    # Husband, then his wife, then the husband again.
    t = ("Customer: Yes, I am Renu's husband speaking.\nCustomer: My wife has knee pain.\n"
         "Agent: Okay, ma'am.\nAgent: Right, ma'am.\nCustomer: Let me talk to my husband.\n"
         "Agent: Correct, sir.\nAgent: Alright, sir.\nAgent: I'm just saying, sir.")
    res = classify(t)
    assert res["gender"] == "both"
    assert [s["gender"] for s in res["speakers"]] == ["male", "female", "male"]


def test_names_of_different_gender_give_both():
    t = ("Agent: Am I speaking with Vikram ji?\nCustomer: Yes.\nAgent: Yes, sir.\nAgent: Okay, sir.\n"
         "Agent: Hi, Pooja ma'am.\nCustomer: Yes.\nAgent: Right, ma'am.")
    assert g(t) == "both"


def test_one_stray_cue_does_not_make_a_second_speaker():
    t = "Agent: Yes, sir.\nAgent: Okay, sir.\nAgent: Right, ma'am.\nAgent: Sure, sir.\nAgent: Fine, sir."
    res = classify(t)
    assert res["gender"] == "male" and len(res["speakers"]) == 1


def test_one_undisputed_sir_is_enough():
    t = "Agent: Hello.\nCustomer: I wanted to ask for my mother.\nAgent: Okay, okay sir. I will share it."
    assert g(t) == "male"


def test_a_name_with_no_gender_is_still_unknown():
    # The name is the caller's, but the rolls do not know it and the agent never says sir/ma'am.
    assert g("Agent: What is your name?\nCustomer: My name is Arinveer.\nAgent: Okay, Arinveer.\nCustomer: Yes.") == "unknown"


def test_no_evidence_stays_unknown_even_forced():
    assert g("Agent: Hello.\nCustomer: Hello.", force=True) == "unknown"


def test_swapped_speaker_labels():
    t = ("Customer: Hi, I am Mehul speaking from Aster Vale Care. How can I help you?\nAgent: I have back pain.\n"
         "Customer: Okay ma'am. We received your enquiry. I am Mehul calling from the team.\nCustomer: Yes, ma'am.")
    res = classify(t)
    assert res["labels_swapped"] and res["gender"] == "female"


def test_unlabelled_line_continues_previous_turn():
    assert g("Agent: Okay\nma'am, tell me.\nAgent: Yes, ma'am.") == "female"
