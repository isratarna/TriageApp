# Published guideline sources for the triage rules

Research notes, 2026-12-13. Goal: replace the engineer placeholders in `configs/rules.yaml`
(every rule currently says `source: {placeholder: not from a guideline}`) with rules taken from
published, citable guidelines, then have a clinician approve them.

**Update 15 Dec 2026 (T15).** Every rule now has at least one candidate source, quoted with its page in
`experiments/guidelines/quotes.yaml` and checked against the PDF text by `experiments/guidelines/check_quotes.py`.
The quotes still need a person's confirmation, and section 3.2 needs A's picks, before `configs/rules.yaml` changes.
There is no clinician on the team: rules end as "guideline-derived, PI-approved, not clinician-reviewed".

**Short answer: yes, published rules exist — including Bangladesh's own national guidelines for
both measles (2026) and dengue.** But no official *phone* version exists, so a clinician must
still adapt them.

Legend: ✓ read by us (downloaded and searched the text) · ◐ found, not opened · ✗ could not get

---

## 1. Sources found

### 1.1 Bangladesh (use these first)

| Status | Document | Publisher, year | What it gives us |
|---|---|---|---|
| ✓ | **National Guideline for the Management of Measles** (76 pages, English) | DGHS + UNICEF, 2026 (page dated 22-08-2026) | Case definition (p16); isolation ≥4 days after rash onset (p22); "Fever Corner" screening (p20–23); **three-tier classification table** (p24–25); referral criteria (p31) |
| ✓ | **Pocket Guideline for Dengue Clinical Case Management, 2022 (Revised)** | DGHS, National Malaria Elimination & ATD Control Program | Group A (send home) / B (in-hospital care) / C (emergency) (PDF p4); warning signs (PDF p5); shock signs (PDF p11); criteria for home treatment (PDF p13) |
| ✓ | **National Guideline for Clinical Management of Dengue, 5th edition (2025)** (133 pages) | DGHS | Warning signs (p28); shock signs (p33); who can stay home (p47); return to hospital immediately: adults (p48), **children (p75)**. Printed and PDF pages are the same. The copyright page says both "5th Edition, 2025" and "Printed in May 2020" |
| ✗ | **Bangladesh-adapted IMCI chart booklet (2018)** | DGHS NNHP & IMCI | Cited by other documents; not found online. Ask DGHS IMCI unit / icddr,b |
| — | Holy Family RCMC measles treatment guideline (June 2026) | One medical college, **not national** | Has its own 3-tier triage; not public. Do not cite as DGHS |

Page numbers for the measles guideline are the **printed** page numbers (PDF page = printed + 2).

### 1.2 WHO

| Status | Document | Year | What it gives us | Licence |
|---|---|---|---|---|
| ✓ | **IMCI Chart Booklet** (children 2 months – 5 years) | 2014 | 4 general danger signs → refer urgently (PDF p5); fast-breathing cut-offs and pneumonia (PDF p6); fever + measles classes (PDF p8) | "All rights reserved": cite, do not redistribute |
| ✓ | IMCI: Management of the sick young infant (<2 months) | 2019 | Replaces the <2 months part of the 2014 booklet. Temperature ≥38°C → refer urgently (PDF p5) | CC BY-NC-SA 3.0 IGO |
| ✓ | **Caring for the sick child in the community: manual for the community health worker** | WHO/UNICEF 2011 | The same danger signs with their reasons (PDF p41, p43), from WHO's own site | "All rights reserved": cite, do not redistribute |
| ✓ | **Caring for the sick child in the community (iCCM) – CHW chart booklet** | WHO/UNICEF 2014 | Danger signs for community health workers → refer urgently (PDF p6) | — |
| ✓ | **SMART Digital Adaptation Kit – child health in humanitarian emergencies: decision-support logic (.xlsx)** | 2024, v1.0.0 | IMCI as machine-readable IF/THEN tables, reviewed by the guideline experts. Sheets: classifications ≥2m (317 rows) and <2m (318 rows), treatments. **Measles: yes (65 rows). Dengue: no (0 rows)** | CC BY-NC-SA 3.0 IGO. Site says "demo working specification, not for implementation" → use as a source, not as code |
| ◐ | Measles surveillance standards (case definition), via the Measles Outbreak Toolkit | 2018 | Fever + maculopapular rash + cough/coryza/conjunctivitis | — |
| ✓ | Guide for clinical case management and IPC during a measles outbreak | 2020 | Early triage, airborne precautions | — |
| ◐ | Guidelines for clinical management of arboviral diseases (dengue, chikungunya, Zika, yellow fever) | July 2025 | Newest WHO dengue guidance | CC BY-NC-SA 3.0 IGO |
| ◐ | Dengue 2009 classification (summarised on the CDC page) | 2009 | Warning signs; severe dengue criteria | — |

### 1.3 Phone / remote assessment

| Status | Source | Note |
|---|---|---|
| ✓ | **NICE NG143 – Fever in under 5s** (UK, last updated 26 Nov 2021) | Section 1.3, remote assessment (PDF p18–19): red features → seen face to face within 2 hours; amber → seen face to face, how soon is the assessor's judgement; green → care at home. Under 3 months with ≥38°C is red; 3 to 6 months with ≥39°C is amber (PDF p8, p16) |
| ✗ | Paediatric telemedicine guideline adapted from WHO IMCI, Haiti (BMJ Paediatrics Open, 2024) | Says no telemedicine version of IMCI exists. From the search summary only: phone-reported fever sensitivity 91% / specificity 69%; phone-reported fast breathing sensitivity 47% / specificity 89% |
| ◐ | WHO: How to plan and conduct telehealth consultations with children (2021) | General guidance, not triage rules |
| — | Schmitt-Thompson paediatric telephone triage protocols | Exist (fever, rash protocols) but **commercial / paid** |

---

## 1a. Verified quotes used in the paper (re-read 13 Dec 2026)

- DGHS measles guideline 2026, PDF p14 (printed p12), Core Clinical Recommendations: "All suspected measles cases –
  defined as fever with a generalised maculopapular, non-vesicular rash accompanied by cough, coryza, or
  conjunctivitis – must be immediately notified, isolated, and investigated ... Isolation must be maintained for at
  least four days after the onset of the rash".
- Same, PDF p21 (printed p19): "Diseases Mimicking Measles: ... Dengue (1): Maculopapular rash, diffuse flushing
  eruptions ... during the first 2 to 3 days of fever."
- DGHS dengue pocket guideline 2022 (Revised), PDF p4: "Dengue without warning signs: Group A (Send home). Dengue with
  warning signs: Group B (Referred for in-hospital care). ... Severe dengue: Group C (Require emergency management)."
  PDF p5: probable dengue = fever and 2 of the listed criteria, which include rash.

## 2. Key content (as read in the documents)

### 2.1 Measles – DGHS 2026

- **Clinical case definition (p16):** fever + rash + any of cough, coryza, conjunctivitis.
- **Isolation (p22):** at least 4 days after rash onset; longer for immunocompromised patients.
- **All suspected cases** go to a Fever Corner for screening, vitamin A and samples; then isolation at home or in hospital by severity (p20–23).
- **Three tiers (p24–25):**

| Tier | Signs | Management | Our level |
|---|---|---|---|
| No complications | Alert, feeding adequately | Home, isolation at home 4 days, vitamin A, danger-sign counselling | HOME_CARE_CALLBACK |
| Non-severe complications | Diarrhoea with some dehydration; pneumonia (age-specific fast breathing or lower chest wall indrawing); SpO2 ≥90%; pus from eyes; severe earache / ear discharge; mouth ulcers interfering with feeding; moderate malnutrition; social vulnerability or limited access to follow-up | Admit and observe at UHC / district hospital | FACILITY_24H (or stronger, clinician to decide) |
| Severe or complicated | Unable to drink/breastfeed; persistent vomiting (≥3 per hour); convulsion; lethargy/unconsciousness; severe respiratory distress (grunting, severe chest indrawing); persistent tachypnoea >70/min; SpO2 <90% or cyanosis; shock; severe acute malnutrition; corneal ulceration/opacity; sepsis; immunocompromised | Medical college / tertiary hospital | GO_NOW |

- **"Return immediately" list for caregivers at home (p24) — the most phone-friendly list found:**
  convulsions; lethargy or unconsciousness; respiratory distress, grunting, severe chest wall indrawing;
  inability to drink or breastfeed; vomiting all oral intake; corneal clouding; deep or extensive mouth
  ulcers; dehydration; stridor (measles croup); severe malnutrition.

### 2.2 Dengue – DGHS pocket guideline 2022 (Revised)

- **Group A** – dengue without warning signs → send home.
- **Group B** – dengue with warning signs → referred for in-hospital care.
- **Group C** – severe dengue → emergency management.
- **Warning signs (PDF p5):** severe abdominal pain or tenderness; persistent vomiting >3 times/day;
  persistent diarrhoea >3 times/day; clinical fluid accumulation; mucosal bleed; lethargy, restlessness;
  liver enlargement >2 cm; lab: rising haematocrit with rapid fall in platelets.
- **Shock signs (PDF p11):** cool extremities, delayed capillary refill, lethargy or restlessness,
  fast breathing, fast weak pulse, narrow pulse pressure.
- **Home treatment allowed only if (PDF p13):** drinks well, good urine output, no bleeding, no warning
  signs, stable on examination, no other reason for admission (co-morbidity, pregnancy, social).

### 2.3 WHO IMCI 2014 + iCCM 2014

- **General danger signs** (IMCI): unable to drink or breastfeed, vomits everything, convulsions,
  lethargic or unconscious, convulsing now → VERY SEVERE DISEASE → refer urgently.
- **Fast breathing:** ≥50/min (2–12 months), ≥40/min (12 months – 5 years).
- **Chest indrawing or fast breathing alone** → PNEUMONIA (yellow): oral amoxicillin, **not** urgent
  referral. Danger sign or stridor → SEVERE PNEUMONIA → refer urgently.
- **Fever:** any danger sign or stiff neck → VERY SEVERE FEBRILE DISEASE → refer urgently.
- **Measles signs:** generalised rash + one of cough, runny nose, red eyes.
  Danger sign, corneal clouding, or deep/extensive mouth ulcers → SEVERE COMPLICATED MEASLES → refer urgently.
- **iCCM (community health workers) danger signs → refer urgently:** cough ≥14 days; diarrhoea ≥14 days;
  blood in stool; **fever for 7 days or more**; convulsions; not able to drink or feed; vomits everything;
  **chest indrawing**; unusually sleepy or unconscious; red MUAC; swelling of both feet.
- **Infants <2 months** (DAK "<2m" sheet): "hot to touch" or high measured temperature → POSSIBLE SERIOUS
  BACTERIAL INFECTION OR VERY SEVERE DISEASE → refer to hospital.

---

## 3. Our rules vs published rules

✓ matches · ~ partly / sources disagree · ⚠ ours looks weaker than the guidelines (ask a clinician)

| Rule | Our rule | Published rule | Match | Cite |
|---|---|---|---|---|
| ISO-PH-1..3 | fever + rash + cough / runny nose / red eyes → isolate | Same case definition | ✓ | DGHS measles p16; WHO surveillance standards; IMCI PDF p8 |
| URG-PH-1 | convulsions → GO_NOW | Danger sign → refer urgently | ✓ | IMCI PDF p5; iCCM PDF p6; DGHS measles p24–25 |
| URG-PH-2 | lethargic/unconscious → GO_NOW | Same | ✓ | same |
| URG-PH-3 | unable to drink/breastfeed → GO_NOW | Same | ✓ | same |
| URG-PH-4 | vomits everything → GO_NOW | Same | ✓ | same |
| URG-PH-5 | chest indrawing → GO_NOW | iCCM: danger sign (urgent). IMCI: alone = pneumonia, oral amoxicillin. DGHS measles: lower indrawing = admit; severe = tertiary | ~ | iCCM PDF p6; IMCI PDF p6; DGHS measles p24–25 |
| URG-PH-6 | bleeding → GO_NOW | Mucosal bleed = warning sign → in-hospital (B); severe bleeding → emergency (C) | ~ | DGHS dengue PDF p4–5 |
| URG-PH-7 | cold hands/feet → GO_NOW | Shock sign → emergency | ✓ | DGHS dengue PDF p11 |
| URG-PH-8 | fast breathing → FACILITY_24H | IMCI: pneumonia; DGHS measles: pneumonia in measles → admit | ~ | IMCI PDF p6; DGHS measles p25 |
| URG-PH-9 | persistent vomiting → FACILITY_24H | Dengue: >3/day = warning sign → hospital; measles: ≥3/hour = severe | ⚠ | DGHS dengue PDF p5; DGHS measles p25 |
| URG-PH-10 | abdominal pain → FACILITY_24H | Dengue: *severe* abdominal pain = warning sign → hospital | ⚠ | DGHS dengue PDF p5 |
| URG-PH-11 | dehydration signs → FACILITY_24H | Measles: dehydration → return immediately; some dehydration + diarrhoea → admit | ~ | DGHS measles p24–25 |
| URG-PH-12 | reduced urine → FACILITY_24H | Good urine output required for dengue home care; measles: >6 h gap → more fluids | ~ | DGHS dengue PDF p13; DGHS measles p24 |
| URG-PH-13 | fever + rash → FACILITY_24H | Suspected measles → Fever Corner screening; uncomplicated → home isolation | ~ | DGHS measles p20–24 |
| URG-PH-14 | fever + age <6 months → FACILITY_24H | <2 months with fever → possible serious bacterial infection → refer to hospital. No 6-month cut-off found | ⚠ | WHO IMCI 2019 / DAK "<2m" sheet |

Age in `findings.yaml` is in months.

### 3.1 Findings we already read but have no rule for

| Finding | Published rule | Source |
|---|---|---|
| `mouth_ulcers` (deep/extensive), `eye_clouding` | Severe complicated measles → urgent | IMCI PDF p8; DGHS measles p24–25 |
| `malnutrition` (severe) | Severe measles; iCCM danger sign | DGHS measles p25; iCCM PDF p6 |
| `fever_days` ≥ 7 | iCCM danger sign → refer urgently | iCCM PDF p6 |
| `respiratory_rate` | ≥50 (2–12 m), ≥40 (12 m–5 y); >70 persistent = severe in measles | IMCI PDF p6; DGHS measles p25 |
| `diarrhoea` | Dengue warning sign if >3/day; measles non-severe complication with some dehydration | DGHS dengue PDF p5; DGHS measles p25 |

Signs in the guidelines that we do not read at all:

| Sign | Published rule | Source |
|---|---|---|
| Stiff neck | Very severe febrile disease → refer urgently | IMCI PDF p8; NICE NG143 PDF p16 (red) |
| Stridor | In a calm child: severe pneumonia → refer urgently; measles: return immediately | IMCI PDF p6; DGHS measles PDF p26 |
| Grunting | Measles: return immediately | DGHS measles PDF p26 |
| Blood in stool | Community danger sign → refer | Community manual PDF p41 |
| Swelling of both feet | Severe malnutrition → refer | Community manual PDF p43; IMCI PDF p10 |
| Immunocompromised | Severe measles group | DGHS measles PDF p27 |

### 3.2 Where the sources disagree (settled 16 Dec 2026: the more urgent level)

Quotes are taken from `experiments/guidelines/quotes.yaml` (confirmed by member B, 15 Dec 2026). The PI's picks are in `docs/decisions.md`; "now" below is the level before them.
The 2025 dengue and 2026 measles guidelines send a child back "immediately" for several signs our rules only send within 24 hours.

**Chest indrawing** (URG-PH-5, now `GO_NOW`)

- WHO/UNICEF community manual 2011, PDF p43: "Chest indrawing is a sign of severe pneumonia. This child will need oxygen and appropriate medicine for severe pneumonia. Refer a child with chest indrawing."
- DGHS measles 2026, PDF p26: "Signs requiring Immediate return to a health facility" … "respiratory distress, grunting, severe chest wall indrawing"
- DGHS measles 2026, PDF p27: "Pneumonia (presence of age specific fast breathing or lower chest wall in-drawing)" … "Admit the patient and observe at health facility"
- WHO IMCI 2014, PDF p6: "Chest indrawing or Fast breathing." … "Give oral Amoxicillin for 5 days" … "Advise mother when to return immediately"

Question: the community manual refers the child; measles 2026 says return immediately only for SEVERE indrawing and admits for lower chest indrawing; IMCI 2014 treats at home with oral amoxicillin. Keep GO_NOW, or FACILITY_24H?

**Fast breathing** (URG-PH-8, now `FACILITY_24H`)

- DGHS measles 2026, PDF p27: "Pneumonia (presence of age specific fast breathing or lower chest wall in-drawing)" … "Admit the patient and observe at health facility"
- WHO IMCI 2014, PDF p6: "Chest indrawing or Fast breathing." … "Give oral Amoxicillin for 5 days" … "Advise mother when to return immediately"
- DGHS dengue 2025, PDF p48: "Advise patients to return to the hospital immediately, if they develop any of the following conditions:" … "Difficulty in breathing."

Question: measles 2026 admits; IMCI 2014 treats at home after a clinic visit; dengue 2025 (adult list) says return immediately for difficulty in breathing. Keep FACILITY_24H, or GO_NOW?

**Persistent vomiting** (URG-PH-9, now `FACILITY_24H`)

- DGHS dengue 2025, PDF p28: "Warning signs of dengue fever: (CDC 2024)" … "Persistent vomiting (≥3 episodes in 1 hr or ≥4 in 6 hrs)"
- DGHS dengue 2025, PDF p75: "Advise patients to return to the hospital immediately, if they develop any of the following conditions:" … "Any warning signs"
- DGHS dengue pocket 2022, PDF p5: "Persistent vomiting >3 times/ day"
- DGHS measles 2026, PDF p27: "Severe or Complicated Measles" … "Persistent vomiting (≥3 per hour)"

Question: dengue 2025 counts >=3 in 1 hour or >=4 in 6 hours as a warning sign, and any warning sign means return immediately; the 2022 pocket guide says >3 a day; measles 2026 calls >=3 an hour severe. Keep FACILITY_24H, or GO_NOW? Which count should the question ask about?

**Abdominal pain** (URG-PH-10, now `FACILITY_24H`)

- DGHS dengue 2025, PDF p75: "Advise patients to return to the hospital immediately, if they develop any of the following conditions:" … "Severe abdominal pain"
- DGHS dengue 2025, PDF p28: "Intense continuous abdominal pain or pain when palpating abdomen"
- DGHS dengue pocket 2022, PDF p5: "Seveere abdominal pain or tenderness"

Question: Our finding does not record how severe the pain is. Keep FACILITY_24H, or GO_NOW?

**Dehydration signs** (URG-PH-11, now `FACILITY_24H`)

- DGHS measles 2026, PDF p26: "Signs requiring Immediate return to a health facility" … "dehydration"
- DGHS measles 2026, PDF p27: "Diarrhoea with some dehydration" … "Admit the patient and observe at health facility"
- WHO IMCI 2014, PDF p7: "Give fluid, zinc supplements, and food for some dehydration (Plan B)" … "Advise mother when to return immediately"

Question: measles 2026 lists it under immediate return; its table admits for some dehydration; IMCI 2014 gives fluids at the clinic. Keep FACILITY_24H, or GO_NOW?

**Reduced urine** (URG-PH-12, now `FACILITY_24H`)

- DGHS dengue 2025, PDF p75: "Advise patients to return to the hospital immediately, if they develop any of the following conditions:" … "Not passing urine for more than 6 hours"
- DGHS measles 2026, PDF p26: "Look for urine output, if the gap between 2 urine output is >6 hours, increase fluid intake"
- DGHS dengue pocket 2022, PDF p13: "Clinical and Laboratory Criteria for Patients who can Be Treated at Home" … "Able to tolerate orally well, good urine output and no history of bleeding"

Question: dengue 2025 says return immediately after more than 6 hours without urine; measles 2026 says give more fluids after the same gap. Keep FACILITY_24H, or GO_NOW?

**Fever under 6 months** (URG-PH-14, now `FACILITY_24H`)

- NICE NG143, PDF p8: "Recognise that children younger than 3 months with a temperature of 38°C or higher are in a high-risk group for serious illness." … "Recognise that children aged 3 to 6 months with a temperature of 39°C or higher are in at least an intermediate-risk group for serious illness."
- NICE NG143, PDF p19: "professional in a face-to-face setting within 2 hours." … "Children with 'amber' but no 'red' features should be assessed by a healthcare professional in a face-to-face setting."
- WHO young infant 2019, PDF p5: "High body temperature (38°C* or above) or" … "Refer URGENTLY to hospital."

Question: NICE wants a child under 3 months seen within 2 hours and WHO refers infants under 2 months urgently; from 3 to 6 months NICE asks for a face-to-face check. Split into GO_NOW under 3 months and FACILITY_24H from 3 to 6 months, or keep one rule?

**Fever with rash** (URG-PH-13, now `FACILITY_24H`)

- DGHS measles 2026, PDF p22: "Without further delay, the sick person should be brought to the Fever Corner of the nearest health facility, where they will be screened and assessed to determine the appropriate course of care." … "All patients having fever and/or rash should be screened at the dedicated fever corner of the health facilities"

Question: the measles guideline wants the child brought to a Fever Corner "without further delay", then sends uncomplicated cases home. Our rule says within 24 hours. Keep FACILITY_24H, or GO_NOW?

---

## 4. What does not exist

1. **No official phone version** of IMCI or the DGHS guidelines. Every guideline assumes the child is in
   front of the health worker (counting breaths, looking at the chest, haematocrit, liver size).
   A clinician must decide how each sign is asked and trusted over the phone.
2. **No guideline for choosing measles vs dengue on a call.** Each disease has its own guideline.
3. **`loss_matrix` and `base_rates`** are in no guideline. They need a clinician decision or local data.
4. **Isolation duration** (4 days after rash) is in the guideline but not in our outputs yet.

---

## 5. Next steps (for later)

- [x] Lost files found again and kept in `docs/guidelines/` (git-ignored: cite, do not redistribute). `manifest.json` there lists every file.
- [x] DGHS dengue guideline 5th edition (2025): downloaded and compared with the 2022 pocket guideline. Vomiting is now counted
      per hour (≥3 in 1 h or ≥4 in 6 h, p28), not >3 per day. A child with severe abdominal pain, bleeding, cold limbs or no urine for 6 hours returns immediately (p75).
- [x] NICE NG143 section 1.3 read (see 1.3 above).
- [ ] Haiti telemedicine paper: **unavailable**, medRxiv and DOAJ both refused automated access (HTTP 403, 15 Dec 2026). No rule uses it.
- [ ] Indian guidance: **unavailable**. `ncvbdc.mohfw.gov.in` refuses automated access (robots.txt: HTTP 403) and `wbhealth.gov.in` does not answer.
      A person can download the 2023 dengue guideline in a browser:
      https://ncvbdc.mohfw.gov.in/Doc/National%20Guidelines%20for%20Clinical%20Management%20of%20Dengue%20Fever%202023.pdf
- [ ] `dghs.portal.gov.bd`, `nnhp.dghs.gov.bd` and `old.dghs.gov.bd` do not answer from this network (15 Dec 2026).
- [x] Source (publisher, document, edition, pages, quote) in `configs/rules.yaml` for every rule; quotes confirmed by member B (15 Dec 2026).
- [x] Conflicts in 3.2 settled by the PI (16 Dec 2026): the more urgent level.
- [ ] Take the ~ and ⚠ rows, the missing rules (3.1), and the phone questions (section 4) to a clinician.
- [x] No clinician on the team: never set `status: APPROVED`. The status is `PI_APPROVED` (guideline-derived, PI-approved, not clinician-reviewed).
- [ ] Paper wording until then: "rules derived from WHO IMCI and Bangladesh DGHS guidelines, not yet
      clinician-validated".

---

## 6. Links

**Bangladesh**
- DGHS measles guideline page: https://dghs.gov.bd/pages/miscellaneous-infos/national-guideline-for-the-management-of-measles-e2acni-6a88aa0c180aff5b5536fd3b
- DGHS measles guideline PDF: https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-dghs/2026/7/daee306a-6e29-43c2-9e7e-d605a3995d9e.pdf
- DGHS dengue pocket guideline PDF: https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-dghs/2024/12/9bef3ce862c94ba7a65a6f76eb252d35.pdf
- DGHS guideline list (dengue 5th edition 2025): https://dghs.portal.gov.bd/site/page/aeeaf167-50f2-454a-8937-92c5086486eb
- Old DGHS revised dengue page: https://old.dghs.gov.bd/index.php/en/home/5431-revised-guideline-for-clinical-management-of-dengue
- Bangladesh IMCI materials (NNHP): http://nnhp.dghs.gov.bd/?page_id=49843

**WHO**
- IMCI chart booklet 2014: https://www.who.int/publications/m/item/integrated-management-of-childhood-illness---chart-booklet-(march-2014)
- Sick young infant booklet 2019: https://www.who.int/publications/i/item/9789241516365
- Caring for the sick child in the community: https://www.who.int/publications/i/item/9789241548045
- iCCM CHW chart booklet PDF: https://www.childhealthtaskforce.org/sites/default/files/2019-06/Caring%20for%20Sick%20Child%20in%20the%20Community%20CHW%20Chart%20Booklet%28WHO%2CUNICEF%2C2014%29.pdf
- SMART DAK decision-support logic: https://smart.who.int/dak-ccc/decision-logic.html
- Measles Outbreak Toolkit: https://www.who.int/emergencies/outbreak-toolkit/disease-outbreak-toolboxes/measles-outbreak-toolbox
- Measles clinical case management guide 2020: https://www.who.int/publications/i/item/9789240002869
- Arboviral diseases guidelines 2025: https://www.who.int/publications/i/item/9789240111110
- Telehealth consultations with children: https://www.who.int/publications/i/item/9789240038073
- CDC summary of WHO 2009 dengue classification: https://www.cdc.gov/dengue/hcp/clinical-signs/guidelines.html

**Phone / remote**
- NICE NG143: https://www.nice.org.uk/guidance/ng143/
- NICE 2007 version (older wording): https://heeoe.hee.nhs.uk/sites/default/files/fever_in_children_nice_2007_0.pdf
- Haiti telemedicine guideline: https://doaj.org/article/1cd358c7e6d3423085be53a0bc55e473 (preprint: https://medrxiv.org/content/10.1101/2023.02.15.23285858v1.full-text)
- Schmitt-Thompson protocol index: https://triagelogic.com/wp-content/uploads/2026/08/01-After-Hours-Pediatric-Protocols-2026-Alphabetical-Index.pdf

**Context (2026 outbreak)**
- WHO DON598, Measles – Bangladesh: https://www.who.int/emergencies/disease-outbreak-news/item/2026-DON598
- CDC EID, Bangladesh 2026 (4-day isolation directive): https://wwwnc.cdc.gov/eid/article/32/11/26-1019_article
- TBS, Holy Family RCMC guideline (not national): https://www.tbsnews.net/bangladesh/health/bangladesh-gets-first-institutional-measles-treatment-guideline-1464411
