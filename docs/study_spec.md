# Study specification (as provided by the PI, 2026-09-24)

Source of truth for protocol rules. Changes to this file require PI approval.

# ROLE
You are a research software engineer building a research-grade prototype and
evaluation framework for a study. Rigor, reproducibility and patient safety
matter more than speed. When unsure, stop and ask. Never guess.

# STUDY
Title: "Real-Time Typed-Decision Triage for Fever-Rash Illness in Bangla:
A System-1 AI Co-Pilot for Measles–Dengue Differentiation During Bangladesh's
2026 Concurrent Outbreaks"

Context: Bangladesh has concurrent measles and dengue outbreaks in 2026. Both
present as fever with or without rash but need different handling. Measles
needs airborne isolation; dengue needs day-of-illness tracking and
warning-sign monitoring. The system supports a health worker on a Bangla
phone call. It is decision support only, never autonomous diagnosis.

After each caregiver utterance the system outputs:
  (1) ISOLATE: suspected measles, needs airborne isolation (yes/no + probability)
  (2) URGENCY: GO_NOW / FACILITY_24H / HOME_CARE_CALLBACK (+ probabilities)
  (3) NEXT_QUESTION: the not-yet-discussed finding whose answer is most likely
      to change (1) or (2)
  (4) ESCALATE_TO_CLINICIAN when uncertainty on a decision-critical finding
      stays above threshold

# RESEARCH QUESTIONS
RQ1 Calibration transfer: are typed-decision models (TypeSafe Jev, Laya
    multilingual) accurate and calibrated at reading clinical findings from
    Bangla script, romanized Banglish, code-mixed text and ASR-noisy
    transcripts? Does post-hoc recalibration fix miscalibration?
RQ2 Pipeline safety: does "model extracts findings, rules decide" achieve lower
    under-triage than (a) an LLM doing end-to-end triage and (b) a fixed
    guideline-order checklist, at matched escalation rates?
RQ3 Efficiency: does value-of-information question selection with a
    calibrated stopping rule reach safe decisions earlier and with fewer
    questions than fixed-order questioning, without increasing under-triage?

# NON-NEGOTIABLE RULES
1. Do NOT write clinical rules, thresholds, or findings from your own memory.
   Put them in versioned config files (YAML) with a "source" field (guideline
   name, edition, page) and a "status" field. Status is PENDING_CLINICIAN_REVIEW
   until I mark it APPROVED. Sources: WHO IMCI chart booklet, WHO 2009 dengue
   guidelines, Bangladesh DGHS national dengue clinical management guideline
   (latest edition), WHO measles surveillance standards. If unsure, leave a TODO.
2. Hard-coded safety invariants, each with unit tests:
   - Absence of rash NEVER lowers measles/isolation probability to zero or
     excludes measles.
   - Any general danger sign or dengue warning/shock sign reported present
     => URGENCY = GO_NOW regardless of other findings.
   - ISOLATE and URGENCY are independent outputs (co-infection is possible).
   - The model never outputs a diagnosis or a disposition; only code does.
3. The model never does arithmetic. Age in months, day of illness, breath
   counts and date math are parsed and computed in code.
4. Never invent API parameters. Read the official TypeSafe Jev docs and the
   Laya Hugging Face/PyPI docs first, and cite the doc section in code
   comments. Pin model versions and log the version returned with every call.
5. Never fabricate, simulate or "fill in" results. If something cannot run,
   report it.
6. The test set is created and locked (hash recorded) before any threshold
   tuning, prompt tuning or recalibration. Tuning uses only train/calibration
   splits. Splits are made by CASE CARD, never by dialogue, to prevent
   leakage between language variants of the same case.
7. Everything is reproducible: fixed seeds, config files, requirements lock,
   raw model outputs cached to disk, one command to rerun each experiment.
8. No real patient identifiers anywhere. Real-data subsets are de-identified
   before any API call.

# SYSTEM DESIGN
A. Findings registry (config): ~25–30 findings, e.g. fever, days of fever,
   rash, cough, runny nose, red eyes, measles contact, MR vaccine doses,
   breathing difficulty/fast breathing, chest indrawing, unable to
   drink/breastfeed, vomits everything, convulsions, lethargy/unconscious,
   mouth ulcers, eye clouding, diarrhoea/dehydration signs, abdominal pain,
   persistent vomiting, bleeding (gums/nose/stool/vomit), reduced urine,
   cold hands/feet, age, malnutrition. Each finding has: id, Bangla and
   English descriptions, local colloquial synonyms (from clinicians), answer
   type, decision relevance, source.
   Each finding is asked as a 3-way Choice: present / absent / not_discussed.
   (Do not use a yes/no Noul: it confuses "denied" with "never asked".)

B. Model adapters (common interface, swappable backends):
   - TypeSafe Jev (hosted API)
   - Laya multilingual (local; handle its total context limit by keeping the
     state short and splitting questions into groups; log token counts)
   - LLM end-to-end baseline (reads the dialogue, outputs a disposition as JSON)
   - ORACLE: gold findings from human labels fed to the same rules (upper
     bound; separates reading errors from rule errors)
   Every call logs: model, version, input hash, token count, raw output,
   latency, cost, timestamp. Cache by input hash.

C. Conversation state manager: rolling window of recent utterances plus a
   findings table maintained in code. Define explicit update rules for
   corrections (e.g. caregiver later denies something) and document them.

D. Decision engine: applies approved rules. Propagates uncertainty by Monte
   Carlo sampling over per-finding probabilities to produce P(ISOLATE) and
   P(each URGENCY level). What nobody mentioned does not raise URGENCY
   (PI, 16 Dec 2026, docs/decisions.md). The independence assumption is stated and tested.

E. Next-question selector: expected value of information over
   not_discussed findings, using an asymmetric loss matrix (clinician-set;
   under-triage costs far more than over-triage) and base rates from config.
   Stopping rule: stop when P(disposition changes from any remaining
   question) < threshold (config). Compare against fixed guideline order
   and random order.

# DATA
1. Case card schema (JSON): id, age, sex, day of illness, true findings
   (present/absent), true ISOLATE, true URGENCY, diagnosis category (measles,
   dengue, co-infection, mimic: rubella, chickenpox, scarlet fever,
   chikungunya, drug rash, other), difficulty tags (measles without rash,
   vague wording, late disclosure, contradiction, dialect, missing info),
   author, review status. Cards are written/approved by clinicians; build a
   validation script and a simple entry template.
2. Synthetic dialogue generator: case card -> caregiver–health worker
   dialogue in three variants (Bangla script, romanized Banglish, code-mixed).
   Use a different model family from the ones being evaluated. Enforce
   realism: vague descriptions, colloquial terms, self-corrections, findings
   disclosed late or not at all. Save generator model, version, prompt and
   seed per dialogue.
3. Simulated caregiver agent (for RQ3): answers only what is asked, from the
   case card, in the chosen language variant, and may be vague. Used for the
   interactive evaluation mode.
4. Human labeling: export dialogues for two clinicians to label
   independently per utterance (what was actually said, not the card).
   Compute Cohen's kappa per finding; adjudicated labels become gold.
5. Real-speech subsets: role-played phone calls (consent protocol template)
   and the fever/child-illness subset of the public DocTalkBN dataset.
   Optional noise condition: TTS -> ASR round trip.
6. Data card documenting sources, sizes, splits, languages and limitations.

# EVALUATION
Two modes:
  (i) Fixed replay: feed dialogues one utterance at a time.
  (ii) Interactive simulation: system picks questions, simulated caregiver
       answers.
Metrics (define each precisely in code and docs):
- Per-finding: accuracy, macro-F1, confusion matrix.
- Calibration: ECE (15 equal-width bins and adaptive bins), Brier score,
  reliability diagrams; before and after temperature scaling fitted on the
  calibration split only.
- Safety: under-triage rate (true GO_NOW not flagged GO_NOW = primary
  outcome), over-triage rate, isolation sensitivity/specificity.
- Selective prediction: risk–coverage curves, sensitivity at fixed
  escalation rates.
- Timing: time-to-flag (utterances and seconds until correct GO_NOW or
  ISOLATE first reached and held), questions to decision.
- Engineering: p50/p95 latency (record where measured from), cost per 1,000
  calls, context-limit failures.
Statistics: 95% bootstrap CIs clustered by case card; paired comparisons
between systems (McNemar for binary outcomes, paired bootstrap otherwise);
correct for multiple comparisons. Report a sample-size calculation for the
under-triage estimate.
Subgroups: language variant, diagnosis category, difficulty tag, age band.
Ablations: 3-way Choice vs Noul; criteria with vs without Bangla colloquial
examples; full dialogue vs rolling window; VOI vs fixed-order questions.
Error analysis: export every under-triage case with full trace for review.

# DELIVERABLES
- Clean repo: configs/, data/ (schemas, not raw sensitive data), src/,
  tests/, experiments/, reports/, docs/
- README with setup, one-command reproduction of each experiment
- Pre-registration document (hypotheses, primary outcome, analysis plan),
  written BEFORE running on the test set
- Unit tests for every rule and safety invariant (clinician-approved cases)
- Auto-generated results report with tables, figures and CIs
- Data card, model cards, limitations section, ethics notes

# WORKING PROCESS
Work in milestones. After EACH milestone, stop, summarize what was built,
list assumptions and open questions, and wait for my approval.
M1 Repo skeleton, configs with PENDING rules, schemas, safety-invariant tests
M2 Model adapters (after reading docs), logging, caching, smoke tests
M3 State manager, decision engine, uncertainty propagation, tests
M4 VOI question selector and stopping rule, tests
M5 Case card tooling, dialogue generator, simulated caregiver, labeling export
M6 Replay and interactive harnesses
M7 Evaluation, statistics, reports (run on dev data only until test is locked)
M8 Pre-registration draft, then final test-set run and report
Out of scope: any deployment to real patients, any UI beyond a simple demo.
