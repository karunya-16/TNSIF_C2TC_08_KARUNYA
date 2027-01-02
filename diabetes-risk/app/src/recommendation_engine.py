"""Personalised, non-prescriptive health recommendations and pregnancy guidance.

This module is educational. It never prescribes medicines or insulin doses,
never tells anyone to stop prescribed medication, and never diagnoses disease.
Recommendations depend on the assessment pathway, the model-derived risk band
(which is tied to the model's tuned threshold) and the user's inputs (age, BMI,
glucose, blood pressure, pregnancy status).

Validated clinical thresholds are used ONLY in the "screening notes" to help
users understand their own measurements; they are clearly separated from the
model-derived risk category.
"""
from __future__ import annotations

from typing import Any

from config import ADA_THRESHOLDS, RISK_CATEGORY_INFO, RISK_LOW_FACTOR

SOURCES_GENERAL = [
    "American Diabetes Association (ADA). Standards of Care in Diabetes - Diagnosis and Classification of Diabetes; Prevention or Delay of Diabetes and Associated Comorbidities; Older Adults.",
    "World Health Organization (WHO). WHO Guidelines on Physical Activity and Sedentary Behaviour (2020).",
    "World Health Organization. Healthy diet fact sheet.",
    "American Academy of Sleep Medicine & Sleep Research Society. Consensus Statement on the Recommended Amount of Sleep for a Healthy Adult (2015).",
    "WHO Expert Consultation. Appropriate body-mass index for Asian populations (Lancet, 2004).",
    "ACC/AHA Guideline for the Prevention, Detection, Evaluation and Management of High Blood Pressure in Adults (2017).",
]

SOURCES_PREGNANCY = [
    "ADA Standards of Care in Diabetes - Management of Diabetes in Pregnancy.",
    "American College of Obstetricians and Gynecologists (ACOG). Screening and management of gestational diabetes (clinical guidance).",
    "WHO. Recommendations on antenatal care for a positive pregnancy experience (2016).",
    "WHO Guidelines on Physical Activity and Sedentary Behaviour (2020) - pregnancy and postpartum recommendations.",
]

URGENT_HIGH_SUGAR_SIGNS = [
    "Confusion, drowsiness or difficulty staying awake",
    "Deep or rapid breathing, or a fruity smell on the breath",
    "Severe abdominal pain, persistent vomiting or inability to keep fluids down",
    "Very high blood sugar readings together with feeling very unwell",
]

URGENT_LOW_SUGAR_SIGNS = [
    "Shakiness, sweating, confusion, palpitations or sudden severe weakness - if you take insulin or certain diabetes tablets, this can be low blood sugar; follow your clinician's advice and seek urgent help if it does not improve quickly",
]

PEDIATRIC_NOTE = (
    "This tool is validated only for adults (Pima model: women aged 21+; NHANES model: adults aged 20-80). "
    "It is not designed for children or adolescents."
)


# ---------------------------------------------------------------------------
# Risk category (model-derived)
# ---------------------------------------------------------------------------
def band_cutoffs(threshold: float) -> dict:
    low_below = round(float(threshold) * RISK_LOW_FACTOR, 4)
    return {"low_below": low_below, "high_from": round(float(threshold), 4)}


def risk_category(probability: float, threshold: float) -> str:
    """Low / Moderate / High from the model probability and tuned threshold.

    These bands are derived from the model's out-of-fold threshold (Youden's J)
    and are NOT clinical diagnostic thresholds.
    """
    low_below = float(threshold) * RISK_LOW_FACTOR
    if probability >= threshold:
        return "High"
    if probability >= low_below:
        return "Moderate"
    return "Low"


# ---------------------------------------------------------------------------
# Screening notes using validated thresholds (ADA / ACC-AHA)
# ---------------------------------------------------------------------------
def _note(title: str, text: str, tone: str = "info") -> dict:
    return {"title": title, "text": text, "tone": tone}


def screening_notes(pathway: str, inputs: dict) -> list[dict]:
    notes: list[dict] = []
    fpg_dx = ADA_THRESHOLDS["fasting_glucose_diagnostic"]
    ogtt_dx = ADA_THRESHOLDS["ogtt_2h_diagnostic"]
    fpg_pre = ADA_THRESHOLDS["prediabetes_fasting_glucose"]

    if pathway == "pima_female":
        glucose = inputs.get("Glucose")
        if glucose is not None and glucose == glucose:
            if glucose >= ogtt_dx:
                notes.append(_note(
                    "2-hour glucose is in the diabetes range (ADA threshold)",
                    f"Your 2-hour glucose is {glucose:.0f} mg/dL. Under ADA criteria, a 2-hour plasma glucose "
                    f"of {ogtt_dx} mg/dL or more during an oral glucose tolerance test is in the diabetes range "
                    "when confirmed by repeat testing. The Pima dataset does not record which glucose load was "
                    "used. This app cannot diagnose diabetes - please discuss this value with a qualified clinician.",
                    "attention"))
            elif glucose >= 140:
                notes.append(_note(
                    "2-hour glucose is in the impaired glucose tolerance range",
                    f"Your 2-hour glucose is {glucose:.0f} mg/dL. Under ADA criteria, 140-199 mg/dL is in the "
                    "impaired glucose tolerance (prediabetes) range. Ask your clinician whether confirmatory "
                    "testing (fasting glucose, HbA1c or repeat OGTT) is appropriate.", "attention"))
        dbp = inputs.get("BloodPressure")
        if dbp is not None and dbp == dbp:
            if dbp >= 90:
                notes.append(_note(
                    "Diastolic blood pressure is in the high range",
                    f"Your diastolic blood pressure is {dbp:.0f} mm Hg. A diastolic reading of 90 mm Hg or higher "
                    "is in the high blood-pressure range (ACC/AHA 2017). Ask a clinician to check your blood pressure.",
                    "attention"))
            elif dbp >= 80:
                notes.append(_note(
                    "Diastolic blood pressure is mildly raised",
                    f"Your diastolic blood pressure is {dbp:.0f} mm Hg. Under ACC/AHA 2017, 80-89 mm Hg is the "
                    "stage 1 range. A single reading is not a diagnosis - ask a clinician to recheck it.", "info"))
        bmi = inputs.get("BMI")

    elif pathway == "nhanes_male":
        fpg = inputs.get("FastingGlucose")
        if fpg is not None and fpg == fpg:
            if fpg >= fpg_dx:
                notes.append(_note(
                    "Fasting glucose is in the diabetes range (ADA threshold)",
                    f"Your fasting plasma glucose is {fpg:.0f} mg/dL. Under ADA criteria, a fasting plasma glucose "
                    f"of {fpg_dx} mg/dL or more meets a diagnostic threshold when confirmed by repeat testing. "
                    "This app cannot diagnose diabetes - please discuss this result with a qualified clinician promptly.",
                    "attention"))
            elif fpg >= fpg_pre:
                notes.append(_note(
                    "Fasting glucose is in the prediabetes range",
                    f"Your fasting plasma glucose is {fpg:.0f} mg/dL. Under ADA criteria, {fpg_pre}-{fpg_dx - 1} mg/dL "
                    "is in the impaired fasting glucose (prediabetes) range. This is not a diagnosis - ask your "
                    "clinician about confirmatory testing, such as HbA1c or a repeat fasting glucose.", "attention"))
            else:
                notes.append(_note(
                    "Fasting glucose is below the diabetes threshold",
                    f"Your fasting plasma glucose is {fpg:.0f} mg/dL, below the ADA prediabetes cut-off of {fpg_pre} mg/dL. "
                    "A single value does not rule out diabetes, and screening recommendations still depend on age and "
                    "other risk factors.", "info"))
        sbp, dbp = inputs.get("SystolicBP"), inputs.get("DiastolicBP")
        if sbp is not None and dbp is not None and sbp == sbp and dbp == dbp:
            if sbp >= 140 or dbp >= 90:
                notes.append(_note(
                    "Blood pressure is in the high range",
                    f"Your blood pressure is {sbp:.0f}/{dbp:.0f} mm Hg. Under ACC/AHA 2017, 140/90 mm Hg or higher is in "
                    "the stage 2 hypertension range. Ask a clinician to check your blood pressure and discuss what it "
                    "means for you.", "attention"))
            elif sbp >= 130 or dbp >= 80:
                notes.append(_note(
                    "Blood pressure is mildly raised",
                    f"Your blood pressure is {sbp:.0f}/{dbp:.0f} mm Hg. Under ACC/AHA 2017, 130-139/80-89 mm Hg is the "
                    "stage 1 range. A single reading is not a diagnosis - ask a clinician to recheck it.", "info"))
        bmi = inputs.get("BMI")
    else:
        return notes

    if bmi is not None and bmi == bmi and bmi >= 25:
        notes.append(_note(
            "BMI is in the overweight or obesity range",
            f"Your BMI is {bmi:.1f} kg/m2. For many adults, 25 kg/m2 or above is the overweight range and 30 or above "
            "is the obesity range. For people of South Asian heritage, lower thresholds are often used (overweight "
            "from 23 kg/m2, obesity from 25 kg/m2; WHO 2004).", "info"))
    return notes


# ---------------------------------------------------------------------------
# General (non-pregnant) recommendation sections
# ---------------------------------------------------------------------------
def _nutrition_items(age: float, risk: str) -> list[str]:
    items = [
        "Build most meals around fibre-rich vegetables, dal or beans, and whole grains. Indian examples: whole-wheat, "
        "jowar, bajra or ragi roti; brown or hand-pounded rice in a moderate portion; oats; rajma, chana, lobia and "
        "whole moong dal.",
        "Include a protein source at each meal - dal, sprouts, curd (dahi), paneer, eggs, fish or chicken - as it can "
        "help you feel full for longer and slow how quickly glucose enters the blood.",
        "Choose whole fruit (such as guava, apple, papaya, orange or berries) instead of fruit juice, and keep fruit "
        "to 1-2 servings a day. Juices raise blood sugar quickly and contain little fibre.",
        "A simple balanced plate: half vegetables and salad, one quarter protein (dal, beans, egg, fish, paneer), one "
        "quarter whole grains. Example Indian thali: 2 phulka or millet roti + 1 katori dal + mixed vegetable sabzi + "
        "salad + 1 katori curd.",
        "Cook with less oil and salt: steaming, grilling, roasting, pressure-cooking or a light tadka instead of deep "
        "frying. Limit papad, pickles, packaged namkeen and restaurant fried snacks.",
        "Prefer roasted chana, sprouts, nuts (unsalted, small handful), buttermilk (chaas) or plain curd as snacks "
        "instead of biscuits, chips and mithai.",
    ]
    if risk in ("Moderate", "High"):
        items.append(
            "Carbohydrate awareness: keep rice/roti portions moderate, avoid second helpings of refined grains, and pair "
            "carbohydrates with dal, vegetables or curd rather than eating them alone. Do not cut out carbohydrates "
            "completely - ask a dietitian for portions that suit you."
        )
    else:
        items.append(
            "Carbohydrate awareness: choose whole grains and pulses over refined flour (maida) most of the time, and "
            "avoid stacking several carbohydrate foods in the same meal (for example, large portions of rice plus "
            "potato plus roti)."
        )
    if age >= 60:
        items.append(
            "For older adults, make sure meals include enough protein and calcium (dal, milk, curd, eggs, fish, paneer) "
            "to help maintain muscle and bone strength. If chewing or appetite is a problem, ask your clinician or "
            "dietitian for help."
        )
    return items


def _activity_items(age: float, risk: str) -> list[str]:
    items = [
        "Aim for about 150 minutes of moderate activity each week - for example a brisk 30-minute walk, 5 days a week. "
        "If you are not active now, start with 10 minutes and build up gradually.",
        "Break up long periods of sitting: stand or walk for 3-5 minutes every 30-45 minutes, including during work "
        "or screen time.",
        "Add muscle-strengthening activity on 2 days a week: body-weight squats, wall push-ups, resistance bands or "
        "carrying groceries. Use slow, controlled movements and stop if it hurts.",
    ]
    if age >= 60:
        items.append(
            "Include balance and flexibility work (for example heel-to-toe walking, gentle yoga or tai chi) most days "
            "to reduce the risk of falls."
        )
    items.append(
        "Be safe: if you have joint pain, foot numbness, heart disease, or take insulin or medicines that can lower "
        "blood sugar, talk to your doctor before increasing activity. Keep water with you, wear comfortable footwear, "
        "and check your feet regularly."
    )
    if risk == "High":
        items.append(
            "Choose low-impact options such as walking, stationary cycling or swimming. Do not exercise vigorously if "
            "you feel unwell, dizzy or have very high blood sugar readings - seek medical advice first."
        )
    return items


def _lifestyle_items(age: float, risk: str) -> list[str]:
    items = [
        "Sleep: most adults need at least 7 hours of sleep a night, with regular sleep and wake times. Loud snoring, "
        "gasping or daytime sleepiness can be a sign of sleep apnoea - mention it to your clinician.",
        "Hydration: sip water regularly through the day. Water, unsweetened tea or coffee and plain buttermilk (chaas) "
        "are better choices than sugar-sweetened drinks. If your doctor has restricted fluids, follow their advice.",
        "Stress: try 5-10 minutes of slow breathing, meditation, gentle yoga or a relaxing walk each day. Talk to a "
        "counsellor or clinician if you feel low, anxious or overwhelmed for more than a couple of weeks.",
        "Do not use tobacco in any form. If you drink alcohol, keep within national guidelines and never on an empty "
        "stomach if you take medicines that can lower blood sugar - ask your clinician what is safe for you.",
        "Keep a simple record of home readings (weight, blood pressure or glucose if your clinician asks you to "
        "monitor) to discuss at your next visit.",
    ]
    return items


def _medical_items(pathway: str, risk: str, inputs: dict, age: float) -> list[str]:
    items: list[str] = []
    if risk == "High":
        items.append(
            "Your model estimate is at or above the model's screening-positive threshold. This is not a diagnosis, but "
            "it is reasonable to book a non-urgent appointment with a doctor or diabetes clinic to discuss screening."
        )
        items.append(
            "Common screening tests are fasting plasma glucose, HbA1c (glycated haemoglobin) or a 2-hour 75-g oral "
            "glucose tolerance test. Which test (and whether to repeat it) is a decision for your clinician."
        )
    elif risk == "Moderate":
        items.append(
            "Your estimate falls in the model's intermediate band. Mention your risk factors (such as age, BMI, blood "
            "pressure or family history) at your next routine visit, and ask whether a screening test for diabetes is "
            "appropriate for you."
        )
    else:
        items.append(
            "Your model estimate is in the lower band. Keep up routine preventive care, and ask your clinician about "
            "your screening schedule at your next visit."
        )

    items.append(
        "Screening guidance: the ADA recommends screening all adults from age 35 and screening earlier for adults with "
        "overweight or obesity who have one or more risk factors. If results are normal, repeat screening at least every "
        "3 years (or more often if advised); if prediabetes is found, testing is usually repeated yearly."
    )
    if age >= 60:
        items.append(
            "At your age, a clinician will also consider your other conditions and medicines when choosing screening "
            "and treatment. Bring a list of all your medicines to the visit."
        )
    if pathway == "pima_female":
        items.append(
            "Your inputs use the Pima dataset's definitions: glucose is a 2-hour OGTT value, insulin is a 2-hour value "
            "and the pedigree function is a family-history score. If your clinician orders different tests, interpret "
            "them with the clinician rather than substituting them into this form."
        )
    else:
        items.append(
            "Your inputs use NHANES definitions: fasting plasma glucose, resting blood pressure and BMI. This model was "
            "trained on US adults in NHANES; performance in other populations is not established."
        )
    items.append(
        "Seek medical advice promptly if you notice excessive thirst, frequent urination (especially at night), "
        "unexplained weight loss, blurred vision, slow-healing wounds or persistent tiredness. For severe symptoms "
        "(see urgent signs below), seek urgent care."
    )
    return items


def build_recommendations(pathway: str, inputs: dict, probability: float, threshold: float) -> dict:
    """Full recommendation payload for the Pima (female) and NHANES (male) pathways."""
    category = risk_category(probability, threshold)
    age = float(inputs.get("Age", 35) or 35)
    bmi = inputs.get("BMI", inputs.get("PrePregnancyBMI"))
    cutoffs = band_cutoffs(threshold)

    sections = [
        {"key": "nutrition", "title": "Food and nutrition", "items": _nutrition_items(age, category)},
        {"key": "activity", "title": "Physical activity", "items": _activity_items(age, category)},
        {"key": "lifestyle", "title": "Sleep, hydration and stress", "items": _lifestyle_items(age, category)},
        {"key": "medical", "title": "Medical follow-up", "items": _medical_items(pathway, category, inputs, age)},
    ]
    avoid = [
        "Do not start, stop or change any prescribed medicine (including insulin or tablets) based on this report - only your clinician can do that.",
        "Avoid sugar-sweetened drinks, packaged fruit juices, energy drinks and sweetened tea/coffee as everyday drinks.",
        "Avoid tobacco in any form and limit deep-fried, highly processed and very salty foods.",
        "Avoid extreme or 'detox' diets and unsupervised very-low-calorie plans; sustainable changes discussed with a clinician or dietitian work better.",
        "Do not rely on this estimate as a diagnosis: a low estimate does not rule out diabetes and a high estimate does not confirm it.",
    ]
    notes = screening_notes(pathway, inputs)
    if category == "High" and not notes:
        notes.append(_note(
            "Model estimate is above the screening-positive threshold",
            "Your entered measurements did not cross the specific laboratory cut-offs listed in our notes, but the "
            "combined estimate is at or above the model's decision threshold. This is not a diagnosis - discuss "
            "screening with a clinician.", "attention"))

    return {
        "risk_category": category,
        "risk_label": RISK_CATEGORY_INFO[category]["label"],
        "category_explanation": RISK_CATEGORY_INFO[category]["summary"],
        "band_cutoffs": cutoffs,
        "screening_notes": notes,
        "sections": sections,
        "avoid": avoid,
        "urgent_signs": URGENT_HIGH_SUGAR_SIGNS + URGENT_LOW_SUGAR_SIGNS,
        "sources": SOURCES_GENERAL,
        "bmi_note": (
            "BMI is a rough screening measure; it does not directly measure body fat. For people of South Asian "
            "heritage, lower BMI thresholds are often used (overweight from 23, obesity from 25 kg/m2)."
        ) if bmi is not None else None,
        "pediatric_note": PEDIATRIC_NOTE,
    }


# ---------------------------------------------------------------------------
# Pregnancy safety pathway (no ML prediction)
# ---------------------------------------------------------------------------
def _pregnancy_risk_factors(inputs: dict) -> list[dict]:
    age = float(inputs.get("Age", 0) or 0)
    bmi = float(inputs.get("PrePregnancyBMI", 0) or 0)
    prior = str(inputs.get("PriorGDM", "unsure"))
    family = str(inputs.get("FamilyHistory", "unsure"))

    factors = [
        {
            "key": "age", "label": "Age 35 or older", "present": age >= 35,
            "detail": f"Age {age:.0f}",
            "note": "Age is one of several factors linked to a higher chance of gestational diabetes.",
        },
        {
            "key": "bmi", "label": "Pre-pregnancy BMI 30 or above (obesity)", "present": bmi >= 30,
            "detail": f"BMI {bmi:.1f}",
            "note": "Higher pre-pregnancy BMI is a risk factor; lower BMI cut-offs (from 23 kg/m2) are used for people of South Asian heritage.",
        },
        {
            "key": "prior_gdm", "label": "Previous gestational diabetes", "present": prior == "yes",
            "unsure": prior == "unsure", "detail": {"yes": "Yes", "no": "No", "unsure": "Not sure"}.get(prior, prior),
            "note": "A previous diagnosis of gestational diabetes is one of the strongest risk factors for having it again.",
        },
        {
            "key": "family_history", "label": "Parent or sibling with diabetes", "present": family == "yes",
            "unsure": family == "unsure", "detail": {"yes": "Yes", "no": "No", "unsure": "Not sure"}.get(family, family),
            "note": "Diabetes in a close relative is associated with a higher chance of gestational diabetes.",
        },
    ]
    return factors


def build_pregnancy_guidance(inputs: dict) -> dict:
    """Risk-factor awareness + gestational diabetes screening education. Never a diagnosis."""
    factors = _pregnancy_risk_factors(inputs)
    present = [f for f in factors if f["present"]]
    unsure = [f for f in factors if f.get("unsure")]
    count = len(present)

    if count >= 1:
        summary = (
            f"You reported {count} risk factor{'s' if count > 1 else ''} that guidelines link to a higher chance of "
            "gestational diabetes. This does NOT mean you have gestational diabetes - it means it is worth asking "
            "your maternity team whether early screening is appropriate for you, in addition to routine screening."
        )
        tone = "attention"
    else:
        summary = (
            "You did not report the risk factors we asked about. Gestational diabetes can still develop without "
            "these risk factors, so routine screening in pregnancy is still recommended."
        )
        tone = "info"
    if unsure:
        summary += " You were unsure about some history - mention this to your clinician so they can help assess it."

    screening = [
        "Routine screening: the ADA recommends testing for gestational diabetes at 24-28 weeks of pregnancy using a "
        "2-hour 75-g oral glucose tolerance test (OGTT). This involves drinking a glucose drink and having blood "
        "drawn fasting, at 1 hour and at 2 hours.",
        "Earlier testing: if risk factors are present, ask your clinician whether testing at your first prenatal visit "
        "(early screening) is appropriate, with repeat testing at 24-28 weeks if the early test is normal.",
        "Already known diabetes: if you already have type 1 or type 2 diabetes, or diabetes is found early in "
        "pregnancy, your care plan is different - discuss it with your diabetes and maternity teams.",
        "After delivery: if gestational diabetes is diagnosed, the ADA recommends a 75-g 2-hour OGTT at 4-12 weeks "
        "postpartum, followed by lifelong screening for type 2 diabetes (usually every 1-3 years).",
        "Screening decisions are made by your clinician based on your full history, examination and local guidance. "
        "This app does not order tests, diagnose gestational diabetes or replace antenatal care.",
    ]

    education = [
        "What is gestational diabetes? It is diabetes (high blood sugar) first recognised during pregnancy. Hormones "
        "made by the placenta make the body less responsive to insulin, and some people cannot produce enough extra "
        "insulin to compensate.",
        "Why screening matters: if blood sugar is high in pregnancy, treatment (usually nutrition support, activity "
        "and sometimes insulin) lowers the chance of complications such as a very large baby, early delivery, low "
        "blood sugar in the newborn, and caesarean birth.",
        "Symptoms are unreliable: thirst and passing urine more often are common in normal pregnancy too, so you "
        "cannot tell from symptoms alone whether you have gestational diabetes. Screening is the reliable way.",
        "Routine antenatal care still matters: keep all your scheduled antenatal visits, blood-pressure checks and "
        "other tests even if you feel well.",
    ]

    nutrition = [
        "Eat regular, balanced meals and do not skip meals. Many clinicians suggest three meals plus one or two "
        "small snacks each day - ask your maternity team what suits you.",
        "Base meals on vegetables, dal or pulses, whole grains and a protein source: for example roti or rice with "
        "dal, sabzi and curd (dahi); khichdi with moong dal and vegetables; idli or dosa with sambar; eggs, fish or "
        "chicken if you eat them.",
        "Keep carbohydrate portions steady through the day rather than eating large amounts at one meal. Pair "
        "carbohydrates with protein, vegetables or curd.",
        "Choose water, milk or unsweetened drinks most of the time. Limit sugary drinks, packaged juices, sweets and "
        "deep-fried snacks - they raise blood sugar quickly and add little nutrition.",
        "Do NOT try to lose weight, cut calories, fast or skip meals during pregnancy, even if your BMI is high. If "
        "you are worried about weight or food, ask your maternity team or a dietitian for safe, individual advice.",
        "Do not take herbal or 'anti-diabetes' supplements during pregnancy without checking with your clinician - "
        "some can be harmful in pregnancy.",
    ]

    activity = [
        "If your pregnancy is uncomplicated and your clinician agrees, aim for about 150 minutes a week of moderate "
        "activity such as brisk walking - for example 20-30 minutes on most days. Start gently if you were not active "
        "before pregnancy.",
        "Safe options usually include walking, prenatal yoga, stationary cycling and swimming. Avoid contact sports, "
        "activities with a risk of falling, scuba diving and exercising in very hot conditions.",
        "Pelvic floor (Kegel) exercises can be done daily. Avoid holding your breath or straining, and stop any "
        "activity that causes pain, dizziness, contractions or fluid leakage.",
        "Ask your clinician before exercising if you have complications such as bleeding, placenta praevia, risk of "
        "preterm birth, high blood pressure or pre-eclampsia, or if your clinician has advised rest.",
    ]

    lifestyle = [
        "Aim for regular rest and sleep, and keep hydrated with water through the day.",
        "Do not smoke, and avoid alcohol and tobacco in any form during pregnancy - ask for support if you need help "
        "to stop.",
        "Make time for relaxation and gentle breathing or meditation, and tell your clinician if you feel persistently "
        "low or anxious.",
        "Do not start, stop or change any medicine (including insulin, tablets or supplements) based on this report. "
        "Only your maternity or diabetes team should adjust treatment.",
    ]

    urgent_warnings = [
        "Vaginal bleeding or fluid leaking from the vagina",
        "Severe or persistent abdominal pain, or painful regular contractions before term",
        "Severe headache, vision changes (blurring or flashing lights), or sudden swelling of the face, hands or feet - these can be signs of pre-eclampsia",
        "Persistent vomiting or inability to keep fluids down",
        "Fever, or a marked reduction or absence of your baby's usual movements",
        "Symptoms of very high blood sugar: extreme thirst, confusion, drowsiness, deep or rapid breathing or a fruity smell on the breath",
        "If you take insulin or diabetes tablets and feel shaky, sweaty, confused or your heart races (possible low blood sugar), follow the advice your clinician gave you and seek urgent help if you do not improve quickly",
    ]

    return {
        "risk_factors": factors,
        "risk_factor_count": count,
        "summary": summary,
        "summary_tone": tone,
        "screening": screening,
        "education": education,
        "sections": [
            {"key": "nutrition", "title": "Food and nutrition during pregnancy", "items": nutrition},
            {"key": "activity", "title": "Staying active during pregnancy", "items": activity},
            {"key": "lifestyle", "title": "Rest, hydration and medicines", "items": lifestyle},
        ],
        "avoid": [
            "Do NOT try to lose weight, restrict calories, fast or skip meals during pregnancy.",
            "Do NOT start, stop or change any medicine, insulin dose or supplement based on this report.",
            "Do NOT use this tool to diagnose gestational diabetes - only a healthcare professional can do that.",
        ],
        "urgent_warnings": urgent_warnings,
        "sources": SOURCES_PREGNANCY,
        "next_steps": [
            "Continue routine antenatal care and ask your maternity team about gestational diabetes screening at 24-28 weeks.",
            "If any risk factor above applies to you, ask whether early screening at your first prenatal visit is recommended.",
            "Contact your maternity unit or emergency services straight away if any urgent warning sign occurs.",
        ],
    }


def pathway_display_name(pathway: str) -> str:
    return {
        "pima_female": "Female - general diabetes risk assessment (Pima adult-female model)",
        "nhanes_male": "Male - general diabetes risk assessment (NHANES mixed-sex model)",
        "pregnancy": "Pregnancy - gestational diabetes screening guidance (no ML prediction)",
    }.get(pathway, pathway)


def pathway_short_name(pathway: str) -> str:
    return {"pima_female": "Female · general", "nhanes_male": "Male · general", "pregnancy": "Pregnancy · guidance"}.get(pathway, pathway)
