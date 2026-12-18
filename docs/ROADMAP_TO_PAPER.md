# Roadmap: from today to a submitted paper

> **API keys and credit (PI decision, 2026-12-11).** No paid Gemini key is used anywhere in this project.
> All LLM work uses only:
>
> - the PI's **one free Gemini key**, for synthetic text only and within its free limits;
> - the PI's **Azure for Students credit** (gpt-4.1-mini, Llama 3.3 70B), capped at $30 in code;
> - the PI's **Jev credit**, capped at **$1 in total** for now (PI, 2026-12-11; more credit may come later).
>   Measured: 1,350 logged Jev calls cost $0.139, about $0.0001 per call, so $1 covers roughly 9,000 calls.
>   Bench limits apply per reader and per run (defaults `--max-calls 80 --max-cost 0.05`): before each Jev run,
>   add up Jev's `cost_usd` in `logs/calls.jsonl` and set `--max-cost` to what is left of the $1.
>
> All three are on the PI's machine only. Real calls never go to the free Gemini tier.

Written 2026-12-11. This file is the short version of `docs/COMPLETION_PLAN.md` (Track 1), with
the plan's assumptions updated to the PI's later rules: no clinician, no native-speaker
annotators or recordings for now, and real calls never used as training data. Details of each
step stay in the plan; this file says what happens, in what order, and what needs the PI.

---

## 1. The paper in one paragraph

**Working title.** Teaching a small local model to read Bangla fever–rash calls, dialects
included.

**Question.** How close does a 322M-parameter model running locally (fine-tuned Laya) come to two
reference readers on real Bangla health call-ins? The two references are a hosted typed-decision
model (Jev) and a frontier LLM used as a reader.

**Sub-questions.**
- Which training ingredients account for the gain: the input format, LLM-written calls, dialect
  conversion and error-targeted rounds?
- How many synthetic calls are enough?
- What does it cost in money and time?

**Contributions.**
1. A measured answer, with paired confidence intervals.
2. A learning curve with a stopping rule.
3. The "unmentioned read as denied" error, with a fix.
4. A dialect consistency test (Probe A).
5. Released model, generator code and benchmark.

**Not claimed.**
- Clinical validity.
- Decision-level triage. That is Track 2 and is dropped from this paper.
- Speech robustness beyond what is measured.

## 2. The one blocker: who labels the test set

Every headline number is accuracy on the real-call test split, about 114 calls. That needs
labels that do not come from the models under test.

**Silver labels are not enough on their own.** These are two LLMs that must agree. If an LLM
writes the labels, then "Laya vs a frontier LLM" partly measures agreement with LLMs, and
reviewers will say so.

**Recommendation: the PI labels the test calls by hand.**

*Inputs:*
- Each call is pre-filled with the silver labels.
- For each of the 23 findings, the PI accepts or corrects.
- About 5 minutes per call, so roughly 10 hours.

*Agreement check:*
- One more Bangla speaker independently labels 30 of those calls, about 3 hours.
- That gives κ, the agreement figure reviewers expect.
- This person needs no clinical training: the task is what the caller said, not a diagnosis.

**Bias control.** Pre-filling biases toward the silver labels. Two options:
- report how often the PI changed a label; or
- label 30 calls blind first and compare.

**If nobody can label:** the paper reports silver-label accuracy and states that limitation in
the abstract. It is weaker, but still a paper.

Decision **D21** below.

## 3. Stages

Times are estimates for one person working with agent sessions. Kaggle GPU time is free.

### Stage 0: tidy and prepare, no keys (about 1 week, can start now)

| # | Task | Output |
|---|---|---|
| 0.1 | Commit the uncommitted work (needs PI permission) | clean `git status` |
| 0.2 | Fix the language-layer fusion: when the lexicon is silent it must not pull predictions (`laya-ft-smart` 0.759 vs `laya-ft` 0.859 on synth-test) | fix plus test; re-bench on synth-dev and probes v1/v2 only |
| 0.3 | Average the 3 P5.1 seeds into one reader | `laya-ft-grammar-ens` bench rows |
| 0.4 | Input-format comparison F1–F4 (P5.2), 2 epochs, one Kaggle run | format chosen and recorded |
| 0.5 | De-identify the 354 real calls into `data/real/`; channel split dev-A / dev-B / test; count calls longer than the 768-token window | split file plus a length table |
| 0.6 | Build and freeze Probe A from `cache/dialect/raw` | hash in `data/bench/FROZEN.sha256` |
| 0.7 | Write `gen-pool`: recipe sampler with pairwise covering, prompt, specification check, leakage report (P5.0c–e) | code plus tests, runs offline with a fake LLM |
| 0.8 | Literature (P2): at least 40 verified references and `paper/positioning.md`. It can run alongside everything else. | `paper/related_work/` |

### Stage 1: pilot (keys needed, about $4, 1–2 days)

- Stage A: 40 specifications × 3 generators. Pass if label-F1 ≥ 0.90 and ≥ 95% of the text is in Bengali script.
- Stage B1/B2: check the dialect converter against held-out native references.
- Silver-label dev-A and dev-B with two model families on Azure: gpt-4.1-mini and Llama 3.3 70B. Never the free Gemini tier.
- Output: the chosen generator and converter, plus a cost per call measured from actual usage.

### Stage 2: learning curve (about 2 weeks, about $11)

- Generate nested pools of 300, 600 and 1,200 calls (2,400 only if the stopping rule has not
  fired). 30% are converted to dialect and pass the faithfulness judge.
- Train on Kaggle: each size × 3 seeds, on top of all template items.
- Score on dev-B with the call-level paired bootstrap, and stop by the E21 rule.
- Output: the learning-curve figure, which is a main result.

### Stage 3: error rounds and dialect (about 1 week)

- Tag the dev-B and Probe A errors: dialect, negation, correction, distractor, long call, numbers.
- Generate 20–50 targeted calls per tag, retrain and re-measure. Stop when a round gains under 1 point.
- Add the mined character rules and word-list cues to the language layer; re-measure Probe A.
- If Laya is still clearly behind Jev, follow P5.7 in order: continued pretraining on Bangla text,
  then the gap is reported as a result.
- Freeze the final model configuration in writing before Stage 4.

### Stage 4: the final test, run once (about 1 week)

1. Test labels (section 2) finished and frozen before any reader sees the test split.
2. Fix the non-inferiority margin δ in code from the test size, and write the registration note
   (hypotheses, δ, metrics, frozen hashes). Optionally post it on OSF; only then may the paper
   say "pre-registered".
3. Run every arm once on the real-call test, Probe A and probe v3, clean and with ASR noise.
   - Laya arms: `laya-bn`, `laya-bn-smart`, `laya-ft-grammar`, zero-shot `laya`.
   - References: `jev`, `jev-smart`, frontier LLM reader.
   - Floors: `lexical`, B2 (plain classifier).
4. Speed and cost (E24): median and p90 latency on the laptop CPU and a T4; cost per 1,000 calls.
   Apply the speed steps of P5.8 if the latency is far over target.
5. Error analysis of the final model, by tag.

### Stage 5: write and submit (2–3 weeks)

1. Ledger script: every number in the paper comes from `runs/` (P9.1). Figures are generated from it.
2. Rewrite `docs/paper_draft.md` to the outline in section 4. Mark the current draft superseded.
3. Audits:
   - numbers against the ledger;
   - citations resolve;
   - claim–evidence matrix (`peer-review` skill);
   - the "must not claim" list (plan section 10).
4. Simulated review, then one outside human reader.
5. Reproduction from a clean clone. Release the model, generator code, Probe A and the synthetic
   corpus, as the licences allow (D23).
6. The PI submits.

**Total: about 8–10 weeks**, if the test labels (section 2) are done during Stages 2–3.

## 4. Paper outline (Track 1)

| § | Content | Comes from |
|---|---|---|
| 1 Introduction | Bangla dengue and measles call-ins; why a local reader (privacy, cost, offline); the false-denial error; contributions | `study_spec.md`, positioning |
| 2 Related work | Bangla clinical NLP, dialect resources, LLM-written training data, typed-decision models, small vs large models | Stage 0.8 |
| 3 Task and system | 23 findings, 3-way reading; Laya; language layer; smart reader | code, `decisions.md` |
| 4 Training data | Recipe sampler, generators, faithfulness judge, dialect conversion, real-call statistics only | Stages 1–2, manifest |
| 5 Evaluation data | Real-call split by channel, test labels and κ, Probe A, probe v3 | Stage 0.5, section 2 |
| 6 Results | Main comparison; learning curve; ingredient ablations; dialect gap; ASR noise; speed and cost | ledger |
| 7 Error analysis | Error tags; what LLMs still get right that Laya misses | Stage 4.5 |
| 8 Limitations, ethics | No clinician; broadcast calls (public, de-identified); silver vs human labels; no recorded speech | `limitations_and_ethics.md` |

**Main figure:** accuracy against the number of synthetic calls, with Jev and the LLM reader as
horizontal lines.

**Main table:** every arm on the real-call test, with paired confidence intervals.

## 5. Decisions for the PI

| # | Decision | Recommendation |
|---|---|---|
| D16–D20 | Learning curve, channel split, dialect plan, $15 budget, Claude Haiku only via API key (plan section 12) | Approve |
| D21 | Test labels: the PI corrects silver labels on about 114 calls (about 10 h), plus a second speaker on 30 calls for κ | Yes; this is what makes the headline credible |
| D22 | Drop Track 2 (decision study) from this paper; replace probe v4 (D1) with the real-call test | Yes |
| D23 | Release terms: check the Gemini and Groq model terms on publishing generated training data; Laya base licence for the released checkpoint | Check during Stage 1, record in `decisions.md` |
| D24 | Venue | A Bangla or low-resource NLP workshop, or an ACL-family Findings track. Check deadlines on the day; they set the calendar. |
| D25 | Ethics: ask the institution in writing whether public broadcast call-ins need review, and keep the answer | Ask now; replies take weeks |
| — | Keys: done. Free `GEMINI_API_KEY` plus Azure credit (`AZURE_OPENAI_*`, `AZURE_AIS_*`) in `.env`; no paid Gemini | — |
| — | Permission to commit | Needed for Stage 0.1 |

## 5a. The 48-hour version (PI request, 2026-12-11)

**What it produces.** A short paper: workshop or arXiv preprint, about 4–6 pages. It is not the
full study.

**Cuts.**

| Cut | Effect on the paper |
|---|---|
| Learning curve reduced to 3 points (0 / 600 / 1,200), 1–2 seeds each | Wider confidence intervals; no formal stopping rule |
| No dialect-converter pilot; at most one error round | Dialect results are thinner |
| PI hand-labels about 40 of the test calls (about 3 hours); the rest keep silver labels | Headline on 40 human-labelled calls, the full test on silver labels; no κ |
| Gemini standard API instead of Batch | Fast, but about twice the cost |
| No OSF registration, no outside reader | Do not say "pre-registered" |

**Day 1.**
1. Me: language-layer fix; de-identify and split the real calls; build Probe A; a minimal
   `gen-pool`.
2. PI: put the keys in `.env`; label the test calls.
3. Afternoon: generate the calls; silver-label dev-B and the test split.
4. Evening and overnight: train on Kaggle, both GPUs.

**Day 2.**
1. Score on dev-B and pick the configuration.
2. Run every arm once on the test split.
3. Measure speed.
4. Write from the results ledger with about 15–20 verified references.
5. Check the numbers against the ledger.
6. The PI reads.

## 6. What could change the plan

| If | Then |
|---|---|
| LLM-written calls stop helping early (flat curve at 300) | The flat curve is the finding; put the effort into error rounds and dialect |
| Many real calls exceed the 768-token window | Chunking or evidence-turn input (P5.2 format F3) matters more than data volume; test it first |
| Laya passes Jev on dev-B | Stages 3–4 become ablations; spend the time on speed and the LLM comparison |
| Laya stays behind Jev after Stage 3 | Report the gap honestly with error tags; it is still a result |
| No test labeller | Silver-label results, limitation stated up front |
