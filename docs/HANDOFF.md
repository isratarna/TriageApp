# Handoff: Laya fine-tuning, Kaggle, dialect and training-data plan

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

Written 2026-12-09 08:00 and updated 09:15 (local, BST) at the end of a long session.
**Start with sections 2a and 2b.** Paste this file into a new
session to continue. Repo: `c:\Users\User\Downloads\realtime rash` (private GitHub
Aalvee-Aarham/realtime-triage, branch `main`). Sibling data repo:
`C:\Users\User\Downloads\doctor patient convo dataset`.

**Goal (PI):** finish `docs/COMPLETION_PLAN.md`. First priority: fine-tune Laya, with no
compromise on accuracy, so that it **beats Jev and comes close to a top-tier LLM (Gemini) on real
Bangla fever and rash calls**, dialect included.

---

**2026-12-11: the stage-by-stage path to the paper is in `docs/ROADMAP_TO_PAPER.md`.** Read it after this file.

**2026-12-11 update: training-call generation is running on Azure.**

- **Writer.** gpt-4.1-mini on Azure OpenAI.
  - Resource `aoai-nw-4970`, resource group `rg-hack`, deployment `mini`, PI's Azure for Students $100 credit.
  - Endpoint and key are in `.env` as `AZURE_OPENAI_*`.
- **Code.** `src/triage/gen_pool.py` and `python -m triage gen-pool`; tests in `tests/test_gen_pool.py`.
  - Code samples each call's specification; the model only writes the call.
  - Every output is checked against its specification: turn numbers, final states, numbers, script.
  - The language layer rejects any call that mentions a finding outside the specification.
  - Spend cap: $30 in code, total across runs, kept in `runs/gen/cost.json`.
- **Pilots** (`runs/gen/pilot*`, $0.13 in all). Kept 9/40, then 25/40, then 20/40 after the unlisted-finding filter.
- **Bulk run.** 5,000 attempts into `runs/gen/pool-v1/`, expected about 2,500 kept for about $6.
- **Fine-tuning.** `finetune --extra-calls runs/gen/pool-v1/calls.jsonl` adds these calls on top of the template calls.
- **Known weaknesses.**
  - Regional dialects written by gpt-4.1-mini are not authentic; call them "LLM-styled". Probe A measures real dialect.
  - Some Bangla phrasing is odd.
- **Label judge, added later the same day:** `python -m triage gen-judge`.
  - Main judge: Gemini 3.5 Flash Lite on the one free key, synthetic calls only. Fallback after its daily limit: Llama 3.3 70B on Azure.
  - Deployed on `triage-ais-4970` in resource group `rg-triage`, Japan East; key in `.env` as `AZURE_AIS_*`.
  - A call is kept only if the judge's reading equals the specification on all 23 findings.
  - Comparison on 20 pilot calls, calls fully agreeing: Gemini 11/20, Llama 3.3 8/20, Phi-4 7/20.
  - Most disagreements were extra findings the generated call really mentioned, so the judge catches real errors.
- **Models not available on the student subscription:** DeepSeek, Grok and Kimi (0 quota in the allowed regions:
  uaenorth, eastasia, japaneast, malaysiawest, indonesiacentral); Mistral and Llama 4 (Marketplace offers are not
  sold to Bangladesh billing); Mistral Medium 3 (retired 2026-12-09).
- **Real-call silver labels can therefore be gpt-4.1-mini plus Llama 3.3 70B.** Both are paid on Azure, two families.
- **Kaggle work split into three issues, `docs/issues/`.** Issue 1 is this machine (data, real calls, final choice);
  issue 2 is the learning curve; issue 3 is the recipe sweep.
  - Generic runner: `experiments/kaggle_finetune.py` plus job files in `experiments/kaggle_jobs/`.
  - `kaggle_push.sh <user> <jobs.json> [pilot|full]`.
  - `experiments/summarize_kaggle.py` makes the results table.
  - New options: `bench --set gen-dev`, `finetune --extra-calls`, `finetune --extra-limit`.

## 1. Standing rules (do not break)

1. **Phase gates.** At the end of each phase, stop, summarise and wait for PI approval. **Commit
   only when the PI asks**; nothing is committed yet.
2. **Never fabricate, simulate or fill in results.** Label guesses as guesses.
3. **Never write clinical rules or dialect words from memory.** No clinician is available.
4. **Never invent API parameters, prices or terms.** Read the provider's docs and cite them.
5. **Probe v3 is frozen held-out data.** Never use it for tuning; never add it to Kaggle benches.
6. **Real calls:**
   - Only the **354 usable real calls** count. `rejected_calls.csv` is off-limits.
   - **Real calls are never training data** (PI, 2026-12-09). No real-call text goes to a
     generator, judge, converter or training file. Only aggregate counts from dev-A are used.
   - De-identify real calls before any remote call.
   - Real calls never go to a **free** LLM tier.
7. **API keys:** never rotate several keys or accounts to get around rate limits (Google APIs ToS
   §2(d)). One Gemini key, one Groq key.
8. **Claude as a generator only through an Anthropic API key**, never through the PI's Pro plan:
   - Consumer Terms §3 (effective 2025-10-08) bar using outputs "to develop or train any artificial
     intelligence or machine learning algorithms or models", and bar automated access without an API key.
   - Commercial Terms D.4 (effective 2025-06-17) bar only *competing* models.
9. **Privacy:** never send the PI's personal details to outside services. `.env` is git-ignored and
   never uploaded.
10. **Native speakers and dataset authors:** none available, and none to be emailed, for now. Use
    machine-only checks and silver labels.

---

## 2a. P5.1 RESULT (run COMPLETE 09:02; files in `runs/kaggle-p51-full/`, git-ignored)

Development sets only; mean ± half-range over seeds 0, 1, 2. "Stated" = accuracy on the findings a
case states (present or absent).

**Training:** 39 min per seed. Dev accuracy by epoch:

| Epoch | Dev accuracy |
|---|---|
| 1 | 0.973–0.975 |
| 2 | 0.987–0.988 |
| 3 | 0.986–0.989 |

Epoch 3 adds at most 0.002, so **use 2 epochs from now on.**

**Probe** (29 cases, 45 stated findings, so the CI is about ±0.1):

| Reader | Clean | ASR-0.15 |
|---|---|---|
| zero-shot `laya` | 0.244 | 0.200 |
| `laya-ft` | 0.852 ± 0.044 | 0.793 ± 0.044 |
| `laya-ft-smart` | 0.859 ± 0.011 | 0.837 ± 0.011 |
| `lexical` | 0.889 | 0.800 |
| `jev` | 0.933 | 0.844 |
| `jev-smart` | 0.933 | 0.889 |

The lexical, jev and zero-shot rows come from the earlier run `runs/bench/compare-probe`.

**Verdict:** fine-tuning on templates takes Laya from 0.24 to about 0.86, but it is **not yet at
Jev**. The clean gap is about 3 of 45 findings; on ASR the two are close. With 45 findings the
difference is not significant.

**Other sets:**
- **probe-v1:** laya-ft 0.940 clean; laya-ft-smart 0.976. The second is inflated, because the
  lexicon was tuned on probe-v1 (`dev-focus` run).
- **synth-test** (3,177 stated findings): laya-ft 0.859 and **laya-ft-smart 0.759**. The language
  layer hurts on template text, probably because the lexicon is silent on held-out grammar
  vocabulary and the fusion still pulls predictions. Investigate this before relying on `-smart`.

**Main error type: "missed present"** (stated, but read as not discussed), 0.12–0.13 on the clean
probe:
- vague wording about breathing (`v2-vague-01`);
- code-mixed text (`v2-cm-01`);
- regional rash (`v2-reg-01`, `reg-01`);
- a denial read as not discussed (`v2-neg-02`, `v2-cm-02`).

These are exactly the gaps the realistic-call and dialect data target.

## 2b. Outlook given to the PI, and the immediate to-do (session ended about 09:15, 2026-12-09)

**The PI's question:** after more fine-tuning with Gemini-written data, can Laya beat Jev, or reach
top-tier-LLM (Claude Opus-level) accuracy?

**Answer given (a judgement, not a measurement):**
- **Jev level: optimistic.** The gap is about 3 of 45 stated findings on clean text, and Laya
  nearly matches Jev under ASR noise.
  - The errors are the kinds realistic data fixes.
  - Laya's own README reports a fine-tune going from 0.36 to 0.77, above Jev's published 0.727.
- **Opus or Gemini level: a stretch goal, not a promise.**
  - A fine-tuned encoder can approach LLM accuracy on a narrow 23-finding task in familiar wording.
  - Top LLMs will likely stay ahead on very vague, long or unseen-dialect calls.
  - Measure LLM reference readers instead of guessing: Azure models on the real calls, free Gemini on probes only.
- **Risks:**
  - Gemini-written calls are too clean.
  - Some dialect words are absent from every corpus.
  - The current probe is too small to prove a win; the proof is the about 114-call real test.
- **Early signal:** the $4 pilot plus the first learning-curve point (300 calls) shows whether the gap is closing.

**Immediate to-do, no keys needed (in this order):**
1. **Fix the language-layer fusion.** `laya-ft-smart` scores 0.759 against 0.859 for `laya-ft` on
   synth-test. When the lexicon is silent it must not pull predictions. Develop on synth-dev and
   probe v1/v2 only; never probe v3.
2. **Average the 3 seeds** (probabilities) as one reader. The model zips are still on Kaggle;
   download with `--file-pattern '^laya-ft-grammar-s\d\.zip$'`.
3. **Input-format comparison (P5.2)**, with 2 epochs from now on.
4. **Build and freeze Probe A** from `cache/dialect/raw`.
5. **De-identify the real calls** and make the channel split.
6. **Write the `gen-pool` recipe sampler** and the specification check.

**Waiting on the PI:**
- ~~`GEMINI_API_KEY` (paid tier)~~ superseded on 2026-12-11: no paid Gemini; free Gemini plus Azure credit;
- approval of D16–D20;
- permission to commit.

## 2. Live job: Kaggle run P5.1 (finished; kept for the commands)

- **What is running:** kernel `aalveeaarham2003/laya-p51-finetune`, version 5, **full mode, seeds
  0, 1, 2**. Pushed about 06:48 and still RUNNING at 07:50. Expected to finish about 08:45–09:15.
- **What it does:**
  - fine-tunes `convaiinnovations/laya` (subfolder `multilingual`, mmBERT-base, 321.9M params) on
    the grammar corpus (31,949 train / 3,206 dev items);
  - settings: `--rl-weight 0 --amp --epochs 3 --batch 8 --grad-accum 4`, one process per T4;
  - GPU 0 runs seeds 0 then 2; GPU 1 runs seed 1;
  - then benches `laya-ft` and `laya-ft-smart` on `probe`, `probe-v1` and `synth-test`, conditions
    `clean` and `asr-0.15`.
- **Kaggle login lapses.** The OAuth login expired after about 3 h: at 09:00, `kernels.get` was
  denied and the CLI said "Authentication required". Fix: run `.venv/Scripts/kaggle auth login` in
  the background; the PI signs in in the browser.
- **Check status** (Kaggle CLI 2.2.5 in `.venv`; logged in by OAuth as `aalveeaarham2003`):
  ```bash
  .venv/Scripts/kaggle kernels status aalveeaarham2003/laya-p51-finetune
  ```
- **When COMPLETE, download only the small files:**
  ```bash
  .venv/Scripts/kaggle kernels output aalveeaarham2003/laya-p51-finetune -p "$(cygpath -w runs/kaggle-p51)" --file-pattern '^(p51_results\.zip|train-gpu\d+\.log)$' -q
  ```
  The model zips (`laya-ft-grammar-s{0,1,2}.zip`, about 0.6 GB each) can be downloaded later with
  their own pattern.
- **Then report:**
  - per seed: dev accuracy and NLL per epoch, and training time (`training_manifest.json`, train logs);
  - per bench: stated-finding accuracy for laya-ft and laya-ft-smart, clean and ASR, as mean ±
    spread over the 3 seeds. These are development sets only.
  - Also note whether 2 epochs would have been enough. The research assumed 2.
- **If ERROR:** read `train-gpu*.log`, fix, then re-push. The push script now takes a job file
  (2026-12-11); P5.1's old `kaggle_push.sh <user> full 0,1,2` form no longer exists:
  ```bash
  bash experiments/kaggle_push.sh aalveeaarham2003 experiments/kaggle_jobs/<file>.json pilot
  ```
- **Pilot facts (measured, pilot 4):**
  - training: 0.16–0.17 s/batch, about 11 min per epoch per seed;
  - GPU bench: about 112 ms/case for laya-ft and 35–40 ms for laya-ft-smart. On CPU it was 5,380 ms;
  - dev accuracy after 100 steps was 0.69–0.71. Not a result.
- **Downloaded pilot outputs** are in `runs/kaggle-p51/` (git-ignored).

### Kaggle pipeline: how it works and the traps already fixed
- **`experiments/kaggle_push.sh <user> <jobs.json> [pilot|full]`** (since 2026-12-11; P5.1 used `<user> [pilot|full] [seeds]`):
  - snapshots the tracked files with `git stash create` plus `git archive`. Uncommitted edits are
    included; untracked files and `.env` are not. No commit or GitHub token is needed;
  - uploads the snapshot as the private dataset `<user>/realtime-triage-src`;
  - rewrites the `MODE` and `JOBFILE` lines of `experiments/kaggle_finetune.py` and pushes a
    private GPU (T4) kernel named by the job file's `"kernel"`.
- **Traps fixed:**
  1. On Windows Git Bash, the CLI's upload-state filename breaks on `C:/` paths. Always pass `-p "$(cygpath -w DIR)"`.
  2. Kaggle unzips uploaded zips, so the runner also looks for an extracted folder (`pyproject.toml` + `src/triage`) and copies it to `/tmp/rt`.
  3. The `[train]` extra upgrades torch, which breaks Kaggle's torchvision and the ModernBERT import. The runner uninstalls torchvision and torchaudio, then runs an import-and-GPU sanity check.
  4. The Laya adapter defaulted to CPU. `TRIAGE_LAYA_DEVICE=cuda` is now set in the workers (`src/triage/adapters.py`).
  5. Keep big files out of `/kaggle/working`. The checkout lives in `/tmp/rt`; pilot runs save no model zips.
- **Local tool quirk:** a Bash hook (rtk) rewrites some commands. If a call is rejected with
  "a hook changed this call's input", re-issue exactly the rewritten command.

---

## 3. Uncommitted work (all unreviewed by git)

| File | Change |
|---|---|
| `src/triage/finetune.py`, `src/triage/__main__.py`, `tests/test_finetune.py` | `--seed`, `--amp` (175 tests OK, 2 skipped) |
| `src/triage/adapters.py` | Laya `device=None` → `TRIAGE_LAYA_DEVICE` env → `"cpu"` |
| `docs/decisions.md` | decisions 59–61 (older). Still to add: pilot mode, stash snapshot, cygpath, torchvision removal, `TRIAGE_LAYA_DEVICE`, per-GPU workers |
| `experiments/kaggle_p51_finetune.py`, `experiments/kaggle_push.sh` | new Kaggle runner and push script |
| `docs/research_dialect_data.md` | the PI's deep-research report (copied verbatim). **Read §1, §3, §5 and §6.** |
| `docs/dialect.md` | dialect plan, rewritten from the report, plus the day-one grep result |
| `docs/COMPLETION_PLAN.md` | new data sets D10 and D11; D9 and E21 changed to a learning curve; "How T1 is written" block in P5.3; decisions D16–D20 |

---

## 4. The training plan, agreed in principle (D16–D20 await formal PI approval)

Training data = examples of the form "call + question about one finding + answer (A present /
B absent / C not discussed)". The labels are known because code picks them first.

1. **Recipe (code).** Choose findings and their states, the style (Bangla / Banglish / code-mixed /
   ASR-noised), a hard pattern (negation, correction, sibling distractor, numbers, hedge), persona,
   region and length.
   - Coverage: at least 50 items per finding × label cell. There are 23 three-way findings × 3
     labels = 69 cells (configs/findings.yaml: 27 findings, 4 of them numeric), about 430 calls.
   - Pairwise covering over style × dialect × pattern × label.
   - Length and messiness quotas come from dev-A **counts** only.
2. **Gemini writes the call** from the recipe. The PI is creating a paid Gemini key.
3. **Cross-family check.** gpt-oss-120b on Groq (free key) re-extracts the labels; any mismatch is
   dropped. It checks label faithfulness only, never realism.
4. **Dialect conversion of about 30% of calls**, turn by turn:
   - Gemini gets k = 5–10 retrieved real dialect pairs from CC BY corpora, plus required word and
     character substitutions.
   - Reject a call if Laya plus the language layer, run on a back-normalised copy, disagrees with
     the recipe. Also reject it if a dialect-ID model calls it standard.
   - Sweep the dialect share over 0 / 15 / 30 / 50%.
5. **Items.** Each call gives about 6–10 questions. Add all 31,949 template items and character
   noise on 10–15% of tokens.
6. **Train on Kaggle**, 3 seeds.
7. **Learning curve (E21).**
   - Add 0 / 300 / 600 / 1,200 / 2,400 realistic calls (nested), 3 seeds each.
   - Score on dev-B: macro-F1 over the 3 labels, averaged over the 23 findings, with a call-level
     paired bootstrap (2,000 resamples).
   - Stop when the 95% CI of the gain from N to 2N includes 0 and the gain is under 1 point, or
     when a power-law fit predicts under 1 point for the next doubling, provided danger-sign
     recall has stopped rising.
   - Then 1–3 error-targeted rounds: the generator sees cell descriptors only, never dev text.
8. **Real calls (D10), evaluation only:**
   - 354 calls, de-identified, in `data/real/` (git-ignored).
   - Split by channel into dev-A about 120, dev-B about 120 and test about 114. DD Bangla alone has
     120 calls, so balance Bangladesh and Kolkata calls across splits.
   - Silver labels: two cross-family LLM pre-labels on the **paid** tier must agree.
9. **Compare** laya-ft(-smart) against Jev, Gemini-as-reader and zero-shot Laya on dev-B, then once
   on test.

**Pilot (about $4) before bulk generation:**
- Stage A: 40 recipes × candidate generators (Gemini Flash, gpt-oss-120b, qwen3.8-27b; Claude
  Haiku 5.5 only through an API key). Pass rule: label-F1 ≥ 0.90 and Bengali script ≥ 95%.
- Stage B1: chrF of each dialect converter against about 700 held-out native references at
  k = 0 / 5 / 10, plus a check for output copied from the standard sentence.
- Stage B2: 20 calls × 5 dialects, back-translated and re-labelled.

**Costs.** Gemini prices were read on 2026-12-09 from aistudio.google.com/docs/pricing (Batch, per
1M tokens in / out):

| Model | Batch price | Per call (assumed 1.5K in / 4K out) |
|---|---|---|
| `gemini-3-flash-preview` | $0.25 / $1.50 | $0.0064 |
| `gemini-3.8-flash` (doubles on 2027-01-01) | $0.375 / $1.875 | $0.0081 |
| `gemini-3.1-flash-lite` | $0.125 / $0.75 | $0.0032 |
| `gemini-2.5-flash-lite` | $0.05 / $0.20 | $0.0009 |

- **Total at 1,200 calls: about $15.** That is the pilot about $4, generation about $8, conversion
  about $2.4 and real-call silver labels about $0.70. Judging on Groq is free.
- At 2,400 calls the total is about $25. The paid tier needs a $5 minimum top-up.
- Token counts are assumptions: measure `usage` on the first 3 calls.

**Groq:** 30 RPM, 1K RPD, **8K TPM**, 200K TPD per model, which allows about 40–60 long calls per
day per model. The free-plan limits are unverified; read them in the console.

---

## 5. Dialect: state

- **Downloaded:** 17 CC BY 4.0 Mendeley datasets, 35 MB, sha256 checked, into
  `cache/dialect/raw/<name>/` (git-ignored). Licence records are in `download_report*.json`.
  - Dialect sets: Vashantor, Kothon, merged corpus, ChatgaiyyaAlap, ChattogramSent, Sylheti→Std,
    FeniVerse, BhashaRup, BanglaRegionalTextCorpus, BRWDS, BanglaDial, ANUBHUTI, sm63ryv5dt, and
    ONUBAD (it does have files).
  - Health sets: KU-Bangla-Measles, Symptoms-to-Disease, Colloquial Medical.
  - The downloader and grep scripts were in the old session's scratchpad (temporary). To redo:
    Mendeley's `https://data.mendeley.com/public-api/datasets/<id>` returns `data_licence` and the
    full `files` list (subfolders included) with `download_url` and `sha256_hash`.
- **Not yet fetched:**
  - ChatgaiyyaBench (Hugging Face, `AsifZaman1912/ChatgaiyyaBench`, cc-by-4.0, lexicon plus 656 rules);
  - VAANI (click-through; West Bengal);
  - RegSpeech12 (licence unverified).
  - Dwadash is **NC-SA**: internal use only, never in prompts.
- **Day-one grep** (`cache/dialect/grep_terms.txt`):
  - গুডি appears 10 times, **never meaning rash** (plural suffix ছাত্রগুডি; game piece ছক্কা গুডি).
  - উডছে appears twice ("ফানি উডছে", water rising).
  - The **ঠ/ট→ড sound change is attested** (উডছে = উঠছে, উডি = উঠে), and গুটি / উঠছে occur 67 and 267
    times. So character rules, not the word list, are how Laya learns গুডি উডছে.
  - খাইবার appears 112 times.
- **Leakage hazard:** Vashantor's standard sentences reappear in BhashaRup, the merged corpus,
  BanglaDial and ChatgaiyyaBench. Deduplicate on the standard side before any split.
- **Plan** (`docs/dialect.md` §4):
  1. grep (done);
  2. **Probe A**, a frozen test on held-out native pairs with a clinical or negation word on the
     standard side. Primary metric: the dialect-vs-standard consistency gap. Secondary: accuracy
     against silver labels;
  3. mined word list (SimAlign + eflomal) plus character rules, as **cues in the language layer
     (`configs/bangla.yaml`, `src/triage/bangla.py`, `smart.py`)**, never rewriting the input;
  4. retrieval conversion of 30% of calls;
  5. character noise;
  6. continued pretraining only if a gap remains;
  7. translator offline only;
  8. ASR word error rate per region.

---

## 6. Real calls: facts so far (de-identification not started)

- Source: `dataset/all_calls.csv` in the sibling repo. It has a BOM, so read it with `utf-8-sig`.
- 354 calls: Bangladesh 199, Kolkata 155. 43 channels: DD Bangla 120, Bangladesh Television 90,
  NTV Health 19, ATN Bangla 17, …; 4 have no channel.
- Caller names: 221 calls have a caller name; 137 of those names appear verbatim in the
  transcript; 53 transcripts contain "নাম".
- 0 transcripts contain runs of 7+ digits. Average transcript length is 618 characters.
- Planned output in `data/real/` (git-ignored):
  - replace caller names and "আমার নাম X" patterns;
  - drop `caller_name`, `caller_location` and `summary_en`;
  - keep a coarse dialect-area tag;
  - write a review list.
- Measure what share of calls exceeds Laya's ~768-token state window (adapters.py:67).

---

## 7. Next steps, in order

1. **P5.1 results** (section 2): download, analyse, report to the PI.
2. **No keys needed (can start now):**
   - de-identify the 354 calls, make the channel split and measure token lengths;
   - build **Probe A** from the downloaded corpora, freeze it, and measure the dialect gap of the
     P5.1 models and zero-shot Laya on a Kaggle GPU;
   - write `gen-pool` (P5.0c): the recipe sampler with pairwise covering, the prompt, and the
     specification check (lexical + cross-family LLM), with tests;
   - mine the character rules and word list; add cues to the language layer; re-measure on Probe A.
3. **Needs the PI:**
   - ~~paid `GEMINI_API_KEY`~~ (superseded on 2026-12-11: Azure generation done, see the update at the top);
   - approval of D16–D20;
   - permission to commit.
4. **Later:**
   - bulk generation along the learning curve;
   - training rounds on Kaggle;
   - error-targeted rounds;
   - final test;
   - speed work: ask only about findings the caller touched, int8, drop top layers plus
     self-distillation (about half a day of code plus 2–3 h on Kaggle).

## 8. Useful facts

- Measured: `laya-smart-fast` on probe v3 = 0.88 (44/50 stated findings, Wilson 95% CI about
  0.76–0.94). Zero-shot `laya` = 0.24. Probe v3 is frozen, so this is not for tuning.
- Language layer = `smart.py` + `bangla.py`. In order:
  1. lexicon evidence, polarity, hedges and gating;
  2. a short focused state;
  3. debiased A/B/C options in every rotation (`-fast` uses one rotation);
  4. geometric fusion with lexical probabilities.
- Laya runs on a phone only after shrinking. The plan: int8, ask only about touched findings, and
  a 16/11/8-layer student distilled from the fine-tuned model.
- Memory notes for this project: `C:\Users\User\.claude\projects\c--Users-User-Downloads-realtime-rash\memory\`
  (`patient-calls-dataset.md`, `completion-plan-and-model-split.md`, `no-clinician-constraint.md`,
  `realtime-rash-working-rules.md`).
