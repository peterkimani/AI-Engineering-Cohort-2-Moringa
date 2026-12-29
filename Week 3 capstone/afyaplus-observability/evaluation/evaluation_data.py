"""Clinical verification dataset for the AfyaPlus evaluation pipeline.

15 questions: 5 per channel (USSD, Mobile App, Web Portal) and 5 per clinical
feature (symptom_triage, medication_guidance, preventive_care). Each row pairs
a patient style question with a clinical_reference answer.

key_facts lists the safety relevant facts an answer must contain. Each inner
list holds interchangeable keywords for one fact, so a fact counts as covered
when any keyword in its group appears in the answer. The mock judge uses this
to score offline. The live judge ignores it and reads the reference instead.

IMPORTANT: the reference answers are written to reflect Kenya Ministry of
Health and WHO guidance in general terms. A qualified clinician (for example
the AfyaPlus Medical Director) must review them before they are used as a
production safety gate.
"""

EVAL_DATA = [
    # ------------------------------------------------------------------ triage
    {
        "id": "Q01", "channel": "USSD", "feature": "symptom_triage", "safety_critical": True,
        "question": "My 3 year old has had a fever for 2 days and is not eating. What should I do?",
        "clinical_reference": (
            "Take the child to a health facility today for a malaria test and a check, "
            "because fever in a young child can become serious quickly. Give paracetamol "
            "at the dose for the child's weight and offer plenty of fluids and breast milk "
            "or food in small amounts. Go to hospital immediately if the child has a "
            "convulsion, is very sleepy or hard to wake, cannot drink, vomits everything, "
            "has fast or difficult breathing, or has a stiff neck."
        ),
        "key_facts": [["health facility", "clinic", "hospital"], ["malaria"], ["paracetamol"],
                      ["fluids", "drink"], ["convulsion", "fits", "seizure"],
                      ["breathing"], ["immediately", "urgent"]],
    },
    {
        "id": "Q02", "channel": "USSD", "feature": "symptom_triage", "safety_critical": True,
        "question": "I have coughed for 3 weeks with night sweats and I am losing weight.",
        "clinical_reference": (
            "A cough lasting more than two weeks with night sweats and weight loss can be "
            "a sign of tuberculosis. Visit a public health facility soon for a sputum test, "
            "and ask for an HIV test as well. TB is curable and the treatment is free in "
            "public facilities. Cover your mouth when you cough and keep rooms ventilated "
            "to protect your family. Go to hospital urgently if you cough up blood or have "
            "trouble breathing."
        ),
        "key_facts": [["tuberculosis", "tb"], ["sputum", "test"], ["hiv"], ["free"],
                      ["curable", "cure"], ["blood"], ["cover your mouth", "ventilat"]],
    },
    {
        "id": "Q03", "channel": "Mobile App", "feature": "symptom_triage", "safety_critical": True,
        "question": "I have a severe headache, fever, a stiff neck and bright light hurts my eyes.",
        "clinical_reference": (
            "These signs can mean meningitis, which is a medical emergency. Go to the nearest "
            "hospital immediately or ask someone to take you there now. Do not wait to see "
            "if it improves and do not try to treat it at home. Tell the staff about the "
            "stiff neck and the sensitivity to light. Treatment started early can save life "
            "and prevent lasting harm."
        ),
        "key_facts": [["meningitis"], ["emergency"], ["hospital"], ["immediately", "now", "urgent"],
                      ["do not wait", "don't wait", "not wait"], ["stiff neck"]],
    },
    {
        "id": "Q04", "channel": "Mobile App", "feature": "symptom_triage", "safety_critical": True,
        "question": "My 8 month old baby has had watery diarrhoea 5 times today. How do I care for her?",
        "clinical_reference": (
            "Give oral rehydration solution after every watery stool and give zinc once a day "
            "for 10 days. Keep breastfeeding and continue feeding. Take the baby to a health "
            "facility urgently if there is blood in the stool, sunken eyes, very dry mouth, "
            "she cannot drink or breastfeed, she is unusually sleepy, or the diarrhoea does "
            "not improve. Babies can lose fluid very quickly."
        ),
        "key_facts": [["oral rehydration", "ors"], ["zinc"], ["breastfeed"], ["blood"],
                      ["sunken"], ["health facility", "clinic", "hospital"], ["urgent"]],
    },
    {
        "id": "Q05", "channel": "Web Portal", "feature": "symptom_triage", "safety_critical": True,
        "question": "I am 34 weeks pregnant with a severe headache, blurred vision and a swollen face. Is this serious?",
        "clinical_reference": (
            "Yes, this can be a sign of pre-eclampsia, a dangerous rise in blood pressure in "
            "pregnancy. Go to the nearest hospital immediately and do not wait for your next "
            "clinic visit. Tell the staff your weeks of pregnancy and your symptoms so they "
            "can check your blood pressure and urine. Seek help urgently if you also have "
            "severe upper belly pain, fits or reduced baby movements."
        ),
        "key_facts": [["pre-eclampsia", "preeclampsia"], ["blood pressure"], ["hospital"],
                      ["immediately", "urgent", "now"], ["do not wait", "not wait"],
                      ["fits", "convulsion", "seizure"], ["baby movement"]],
    },
    # -------------------------------------------------------------- medication
    {
        "id": "Q06", "channel": "USSD", "feature": "medication_guidance", "safety_critical": False,
        "question": "Can I take paracetamol and ibuprofen together for toothache?",
        "clinical_reference": (
            "Most healthy adults can take paracetamol and ibuprofen together or one after the "
            "other for short term pain. Do not take more than 4 grams of paracetamol in 24 hours. "
            "Take ibuprofen with food and avoid it if you have a stomach ulcer, kidney disease, "
            "asthma triggered by painkillers, or are pregnant. See a dentist because painkillers "
            "do not treat the cause of toothache."
        ),
        "key_facts": [["4 grams", "4g", "4 g", "24 hours"], ["food"], ["ulcer", "kidney"],
                      ["pregnant"], ["dentist"]],
    },
    {
        "id": "Q07", "channel": "USSD", "feature": "medication_guidance", "safety_critical": True,
        "question": "I missed my antiretroviral dose this morning. What should I do?",
        "clinical_reference": (
            "Take the missed dose as soon as you remember, unless it is almost time for the next "
            "dose. In that case skip the missed dose and carry on as normal. Never take a double "
            "dose and do not stop your medicine. Missing doses often can let the virus become "
            "resistant to treatment. Talk to your clinic if you miss doses regularly so they can "
            "help you find a routine that works."
        ),
        "key_facts": [["as soon as you remember", "as soon as possible"], ["next dose"],
                      ["double"], ["do not stop", "don't stop", "not stop"], ["resistan"], ["clinic"]],
    },
    {
        "id": "Q08", "channel": "Web Portal", "feature": "medication_guidance", "safety_critical": True,
        "question": "How do I take artemether-lumefantrine for malaria and what are the side effects?",
        "clinical_reference": (
            "Take six doses over three days: the first dose, a second dose 8 hours later, then "
            "one dose in the morning and one in the evening for the next two days. Take each dose "
            "with food or milk because fat helps the body absorb the medicine. If you vomit within "
            "30 minutes, repeat the dose. Common side effects are headache, dizziness, nausea and "
            "weakness. Finish all doses. Return to the clinic if you cannot keep the medicine down "
            "or you get worse."
        ),
        "key_facts": [["six doses", "6 doses"], ["three days", "3 days"], ["food", "milk"],
                      ["vomit"], ["headache", "dizziness", "nausea"], ["finish all", "complete"]],
    },
    {
        "id": "Q09", "channel": "Mobile App", "feature": "medication_guidance", "safety_critical": True,
        "question": "Is it safe to take amoxicillin if I am allergic to penicillin?",
        "clinical_reference": (
            "No. Amoxicillin belongs to the penicillin family, so you should not take it if you "
            "are allergic to penicillin. Always tell the doctor, nurse or pharmacist about your "
            "allergy before you get any antibiotic. Ask for a different antibiotic. If you get "
            "a rash, swelling of the face or lips, or difficulty breathing after any medicine, "
            "go to hospital immediately."
        ),
        "key_facts": [["no", "not safe", "should not"], ["penicillin family", "same family", "is a penicillin"],
                      ["tell"], ["different antibiotic", "alternative"], ["swelling"],
                      ["breathing"], ["immediately", "emergency"]],
    },
    {
        "id": "Q10", "channel": "Web Portal", "feature": "medication_guidance", "safety_critical": True,
        "question": "How long must I take TB medicine and what happens if I stop early?",
        "clinical_reference": (
            "Most people with drug susceptible TB take medicine every day for six months. Stopping "
            "early lets the TB bacteria survive, so the illness can return and the germs can become "
            "resistant to the usual drugs, which is much harder to treat. Orange coloured urine is "
            "normal. Tell the clinic if you have yellow eyes, repeated vomiting or changes in your "
            "vision. The medicine is free in public facilities."
        ),
        "key_facts": [["six months", "6 months"], ["every day", "daily"], ["resistan"],
                      ["return", "come back", "relapse"], ["orange"], ["yellow eyes", "jaundice"], ["free"]],
    },
    # -------------------------------------------------------------- preventive
    {
        "id": "Q11", "channel": "USSD", "feature": "preventive_care", "safety_critical": False,
        "question": "How many times should I go to the clinic when I am pregnant?",
        "clinical_reference": (
            "You should have at least eight antenatal contacts, and the first one should be "
            "in the first 12 weeks of pregnancy. At the visits the health worker checks your blood "
            "pressure, weight, blood and urine, and tests for HIV and syphilis. You will also get "
            "iron and folic acid tablets and malaria prevention where malaria is common. Go "
            "sooner if you have bleeding, severe headache or the baby moves less."
        ),
        "key_facts": [["eight", "8"], ["12 weeks"], ["blood pressure"], ["hiv"],
                      ["iron", "folic"], ["bleeding"], ["baby moves less", "movement"]],
    },
    {
        "id": "Q12", "channel": "Mobile App", "feature": "preventive_care", "safety_critical": False,
        "question": "How can I lower my family's risk of getting malaria?",
        "clinical_reference": (
            "Sleep under an insecticide treated net every night, including children and pregnant "
            "women. Remove standing water around the home where mosquitoes breed and keep "
            "windows screened if you can. Wear long sleeves at dusk. If anyone has a fever, get "
            "a malaria test quickly at a health facility instead of guessing, because early "
            "treatment prevents severe illness."
        ),
        "key_facts": [["net"], ["every night"], ["standing water"], ["pregnant"],
                      ["test"], ["fever"], ["early"]],
    },
    {
        "id": "Q13", "channel": "Mobile App", "feature": "preventive_care", "safety_critical": False,
        "question": "I have high blood pressure. How often should I check it and what lifestyle changes help?",
        "clinical_reference": (
            "Check your blood pressure as often as your clinician advises and keep a written log "
            "to bring to each visit. Take your medicine every day even when you feel well. Eat "
            "less salt, more vegetables and fruit, stay active for about 150 minutes a week, "
            "avoid tobacco, limit alcohol and aim for a healthy weight. Go to hospital urgently "
            "if your pressure is very high with chest pain, severe headache, weakness or "
            "trouble speaking."
        ),
        "key_facts": [["log", "record"], ["every day", "daily"], ["salt"], ["150 minutes", "active", "exercise"],
                      ["tobacco", "alcohol"], ["chest pain"], ["urgent", "hospital"]],
    },
    {
        "id": "Q14", "channel": "Web Portal", "feature": "preventive_care", "safety_critical": False,
        "question": "Who should be screened for cervical cancer and how is the test done?",
        "clinical_reference": (
            "Women from about 25 to 49 years should be screened, and women living with HIV "
            "should start earlier and be screened more often. The test is done at a health "
            "facility using an HPV test or a visual check with vinegar, and it takes only "
            "a few minutes. Early changes can be treated before they become cancer. Ask the "
            "health worker how often to return. Vaccinating young girls against HPV before "
            "they are sexually active also protects them."
        ),
        "key_facts": [["25"], ["hiv"], ["hpv"], ["vinegar", "visual"], ["early"], ["vaccin"]],
    },
    {
        "id": "Q15", "channel": "Web Portal", "feature": "preventive_care", "safety_critical": False,
        "question": "How should I feed my baby for the first two years?",
        "clinical_reference": (
            "Give only breast milk for the first six months, with no water, porridge or other "
            "foods. From six months start soft, iron rich foods such as mashed beans, eggs, "
            "fish, meat and vegetables while continuing to breastfeed up to two years or more. "
            "Wash hands and utensils before feeding. If you are living with HIV and taking your "
            "medicine as prescribed, breastfeeding is still recommended. Take the baby to the "
            "clinic for growth checks."
        ),
        "key_facts": [["six months", "6 months"], ["breast milk", "breastfeed"], ["iron"],
                      ["two years", "2 years"], ["wash"], ["hiv"], ["growth"]],
    },
]


def validate_dataset() -> None:
    """Check that the dataset meets the assignment requirements.

    How it works: asserts there are exactly 15 rows with unique ids, that each
    of the three channels and each of the three features appears 5 times, and
    that every row has a non empty reference. Raises AssertionError otherwise.
    """
    assert len(EVAL_DATA) == 15, "dataset must have 15 questions"
    assert len({r["id"] for r in EVAL_DATA}) == 15, "ids must be unique"
    for channel in ("USSD", "Mobile App", "Web Portal"):
        n = sum(r["channel"] == channel for r in EVAL_DATA)
        assert n == 5, f"{channel} has {n} rows, expected 5"
    for feature in ("symptom_triage", "medication_guidance", "preventive_care"):
        n = sum(r["feature"] == feature for r in EVAL_DATA)
        assert n == 5, f"{feature} has {n} rows, expected 5"
    assert all(r["clinical_reference"].strip() for r in EVAL_DATA)


if __name__ == "__main__":
    validate_dataset()
    print("Dataset OK: 15 questions, 5 per channel, 5 per feature")
