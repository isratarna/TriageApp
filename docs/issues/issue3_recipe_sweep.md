# Fine-tune Laya on Kaggle: find the most accurate training recipe (E23)

> **API keys and credit (PI decision, 2026-12-11).** No paid Gemini key is used anywhere in this project.
> All LLM work uses only:
>
> - the PI's **one free Gemini key**, for synthetic text only and within its free limits;
> - the PI's **Azure for Students credit** (gpt-4.1-mini, Llama 3.3 70B), capped at $30 in code;
> - the PI's **Jev credit**, capped at **$1 in total** for now (PI, 2026-12-11; more credit may come later).
>
> All three are on the PI's machine only. Real calls never go to the free Gemini tier.
>
> **This issue needs no API key, no Azure and no Gemini.** It trains on Kaggle's free GPU from data
> committed to the repo. Every API step belongs to issue #2, on the PI's machine. Never ask for, or paste, a key.

**Owner:** teammate B, with their own Claude Code session and their own Kaggle account.
**Time:** about 1 hour of setup and pilot, then about 4–5 hours of unattended Kaggle GPU time (phase 1), then
about 2–3 hours (phase 2).
**Depends on:**
- the training data, `data/train_bn/pool.jsonl`: **final since commit `b890adc`** (800 calls).
  - Run `git pull` before every push.
  - `experiments/kaggle_push.sh` stops with "Your clone is behind GitHub" if you forget.

## For the Claude Code session helping with this issue

You are helping a teammate run fine-tuning jobs on **their own** Kaggle account. Read this whole issue before
doing anything. Then guide the teammate step by step, and check each step's output before the next.

- **This issue is your whole assignment.** The repository's other documents were written for the PI's own
  session: `docs/HANDOFF.md`, `docs/COMPLETION_PLAN.md`, `docs/ROADMAP_TO_PAPER.md` and `docs/issues/issue1_*.md`.
  - Read them only for background.
  - Never run their steps here: `gen-pool`, `gen-judge`, Jev or LLM readers, real-call work, `.env` files.
  - Where they conflict with this issue, this issue wins for your work.
- **Do on your own:** environment checks, the push commands below, status checks, downloads, summaries,
  writing the phase 2 job file, and drafting the comments.
- **Ask the teammate first before you:**
  - start a full run (show them your time estimate from the pilot);
  - re-run a failed job;
  - post anything on GitHub (show the draft).
- **Stop and comment on this issue, without fixing anything, if:**
  - a job fails inside `python -m triage finetune` or `bench`;
  - a fix would need a change under `src/` or `data/`;
  - a result looks broken (rule 3).

  The PI fixes code; you report it with the log lines.
- **While Kaggle runs:** check the status about every 30–60 minutes, not in a tight loop. The kernel keeps
  running if the laptop sleeps or the session closes; only the download needs the laptop.
- **Every number you report must come from a file the run produced** (rule 1). If you are unsure what a
  metric means, say so in the comment rather than guessing.

## Context

This repository builds a small local reader for Bangla phone calls about sick children with fever and
rash. The reader is **Laya**: a 322M-parameter pretrained model (`convaiinnovations/laya`, subfolder
`multilingual`). For each of 23 symptoms ("findings") it reads whether the caller says it is present, absent
or not discussed.

The goal of the paper is to make Laya as accurate as possible and compare it with a hosted model (Jev) and with
frontier LLMs. Laya is fine-tuned on two sources:

- **Template calls.** 31,949 calls written by a grammar (`data/synth/`).
- **LLM-written calls.** 800 realistic calls in `data/train_bn/pool.jsonl`: 727 train, 73 dev.
  - Code sampled what each call must say, so the labels are known by construction.
  - gpt-4.1-mini wrote the calls.
  - Every call passed a format check, a keyword check, and two label checks by other models: Gemini 3.5 Flash
    Lite or Llama 3.3 70B, then gpt-oss-120b.
  - The dev split is the `gen-dev` bench set.

**Your job: find the training settings that give the highest accuracy,** using all of that data. This is
experiment E23 in `docs/COMPLETION_PLAN.md`.

Other work, for orientation:
- Another teammate measures how accuracy grows with the amount of data (issue #3).
- The PI prepares real-call evaluation data and picks the final model (issue #2).

## Rules (do not break)

1. **Never fabricate, estimate or fill in a number.** Every number you report comes from a `metrics.json`
   or log that the Kaggle run produced. If a job fails, report the failure and its log lines.
2. **Never use `probe-v3` or any real-call data.** No file under `data/real/` or `data/raw/` either. They
   are frozen held-out sets. Choose only with the development sets the job files bench on.
3. **Change only the training options listed below** (the command-line options of `python -m triage finetune`).
   - Do not change the training code or the data.
   - If you find a bug, stop, and describe it in a comment on this issue.
   - A result is broken if its `acc. stated` is near what "always not_discussed" would score.
4. **No commits or pushes to the repository.** Results go in comments on this issue. Model files never go into
   git (about 0.6 GB each).
   - You may `git add` new job files locally: the push script uploads only files git knows.
5. **Never put API keys or tokens in a file, a comment or a log.** The Kaggle login stays in the Kaggle CLI's
   own config folder.

## Setup (once, about 30 minutes)

1. **Tools on the laptop:**
   - Git, and on Windows **Git Bash**: run every command below in Git Bash.
   - **Python 3.10 or newer**, reachable as `python` in Git Bash. Check with `python --version`.
     - On Windows, if that opens the Microsoft Store, install Python from python.org with "Add to PATH" ticked.
     - Then turn off the `python.exe` App execution aliases in Windows Settings.
   - No GPU is needed: training runs on Kaggle. Locally, Python only runs the Kaggle CLI and two small scripts.
2. **Repository access:**
   - The PI adds the teammate's GitHub account to the private repo `Aalvee-Aarham/realtime-triage`. Accept the
     invitation email.
   - Then clone:
     `git clone https://github.com/Aalvee-Aarham/realtime-triage && cd realtime-triage`
   - Git asks for a GitHub sign-in in the browser.
   - Optional: the GitHub CLI (`gh auth login`), to post comments from the terminal. Otherwise paste them on
     github.com.
3. **Kaggle account:**
   - Make an account on kaggle.com and **phone-verify** it (Settings → Phone verification). GPU and internet
     inside a kernel need this.
4. **Kaggle CLI:**
   - `python -m pip install "kaggle>=2.2.5"`
   - `kaggle --version` must print `Kaggle CLI 2.2.5` or newer.
   - Run `kaggle auth login` and finish the sign-in in the browser.
   - `kaggle config view` must then show the teammate's username.
   - If a later command says "Permission ... denied" or "Authentication required", the login expired: run
     `kaggle auth login --force`.
5. **Check the data:**
   - `git pull`, then `python -c "print(sum(1 for _ in open('data/train_bn/pool.jsonl', encoding='utf-8')))"`
     must print `800`.

In the commands below, replace `<user>` with the teammate's Kaggle username.

## Phase 1: one seed per recipe

The job file is `experiments/kaggle_jobs/issue3_recipe.json`. It has 8 jobs, seed 0, all on the full pool:

| job | what changes against `rec-base` |
|---|---|
| `rec-base` | nothing: 2 epochs, encoder learning rate 2.5e-5, head learning rate 1e-4, smart-format share 0.5, all templates |
| `rec-lrenc15` / `rec-lrenc40` | encoder learning rate 1.5e-5 / 4e-5 |
| `rec-ep3` | 3 epochs |
| `rec-smart03` / `rec-smart08` | share of training items in the smart-reader input format 0.3 / 0.8 |
| `rec-tpl12k` | only the first 12,000 template calls, so the LLM-written calls weigh more |
| `rec-lrhead2e4` | head learning rate 2e-4 |

### Pilot (about 20–30 minutes)

The pilot runs the first 2 jobs for 100 steps each and benches only `probe`. It proves that the account, GPU,
internet and data work before a long run.

1. Push the pilot. The push itself takes a few minutes: it uploads the repo as a private Kaggle dataset
   `<user>/realtime-triage-src`, then starts the private kernel `<user>/laya-recipe`.
   ```
   bash experiments/kaggle_push.sh <user> experiments/kaggle_jobs/issue3_recipe.json pilot
   ```
2. Check the status until it says `COMPLETE` (or `ERROR`):
   ```
   kaggle kernels status <user>/laya-recipe
   ```
3. Download **only** the results archive and unzip it. On Windows, `-p` needs a Windows path, hence `cygpath -w`:
   ```
   mkdir -p runs/kaggle-laya-recipe-pilot
   kaggle kernels output <user>/laya-recipe -p "$(cygpath -w runs/kaggle-laya-recipe-pilot 2>/dev/null || echo runs/kaggle-laya-recipe-pilot)" --file-pattern '^results\.zip$'
   python -m zipfile -e runs/kaggle-laya-recipe-pilot/results.zip runs/kaggle-laya-recipe-pilot/results
   ```
4. Check `runs/kaggle-laya-recipe-pilot/results/train-gpu0.log` and `train-gpu1.log`:
   - **Training:** a line ending `(… s/batch)`. Every job ends with its bench run, and there is no
     `JOB FAILED` line.
   - **Time estimate:** take N from the line `items: train N ...` and the seconds per batch from the last
     `epoch 1 step ... (S s/batch)` line.
     - With batch 8, one epoch is N ÷ 8 batches, so a 2-epoch job trains for about 2 × (N ÷ 8) × S seconds.
       `rec-ep3` trains 3 epochs; `rec-tpl12k` has fewer items.
     - The pilot's bench is the gap between the `date` lines before and after its bench command. It ran 1 set
       and 1 condition; the full run benches 4 sets × 2 conditions, so allow about 8 times that.
     - There are 4 jobs per GPU.
5. **If the estimate is over 11 hours**, split the job file, because Kaggle stops a session at 12 hours.
   - Give each part its own `"kernel"` name (for example `laya-recipe-a`, `laya-recipe-b`).
   - Run `git add` on the parts. Do not commit.
   - Push the second after the first finishes.

**If the pilot fails:**
- Download the logs into the same folder: the step-3 command with `--file-pattern '\.log$'`.
- Post the last 30 lines in a comment and stop.

### Full run

1. `git pull`, then check the line count again (setup step 5).
2. Push the full run:
   ```
   bash experiments/kaggle_push.sh <user> experiments/kaggle_jobs/issue3_recipe.json full
   ```
3. Check the status about once an hour.
   - Kaggle's weekly GPU quota is about 30 hours, so start no other GPU work on this account.
   - Each finished model is zipped in the kernel output (about 0.6 GB each). Do **not** download them; the PI does.
4. **Collect the results** when `COMPLETE`:
   ```
   mkdir -p runs/kaggle-laya-recipe
   kaggle kernels output <user>/laya-recipe -p "$(cygpath -w runs/kaggle-laya-recipe 2>/dev/null || echo runs/kaggle-laya-recipe)" --file-pattern '^results\.zip$'
   python -m zipfile -e runs/kaggle-laya-recipe/results.zip runs/kaggle-laya-recipe/results
   python experiments/summarize_kaggle.py runs/kaggle-laya-recipe/results > runs/kaggle-laya-recipe/summary.md
   ```
   - `summary.md` has one row per job, bench set, reader and condition.
   - Readers: `laya-ft` is the model alone. `laya-ft-smart` adds the rule-based language layer.
   - Conditions: `clean` is the text as written; `asr-0.15` adds simulated speech-recognition errors.
5. **Post the phase 1 comment** (format below).

## Phase 2: confirm the best two recipes with more seeds

1. **Pick the top 2 recipes** by **macro-F1 of `laya-ft` on `gen-dev`, clean**.
   - Break a tie within 0.005 with `acc. stated` on `probe`, clean.
   - **If `rec-base` is not in the top 2,** keep it anyway as a third arm, because it is the reference.
   - Show the ranking to the teammate before writing the file.
2. **Write `experiments/kaggle_jobs/issue3_recipe_p2.json`.**
   - Use the chosen recipes with seeds 1 and 2, and the **same `args` as in phase 1** with only `--seed` changed.
   - For example, if the top 2 were `rec-ep3` and `rec-lrenc15`:
   ```json
   {
    "kernel": "laya-recipe-p2",
    "issue": "4: training recipe sweep (E23), phase 2",
    "jobs": [
     {"name": "rec-ep3-s1", "args": "--epochs 3 --seed 1 --extra-calls data/train_bn/pool.jsonl"},
     {"name": "rec-ep3-s2", "args": "--epochs 3 --seed 2 --extra-calls data/train_bn/pool.jsonl"},
     {"name": "rec-lrenc15-s1", "args": "--epochs 2 --seed 1 --lr-encoder 1.5e-5 --extra-calls data/train_bn/pool.jsonl"},
     {"name": "rec-lrenc15-s2", "args": "--epochs 2 --seed 2 --lr-encoder 1.5e-5 --extra-calls data/train_bn/pool.jsonl"},
     {"name": "rec-base-s1", "args": "--epochs 2 --seed 1 --extra-calls data/train_bn/pool.jsonl"},
     {"name": "rec-base-s2", "args": "--epochs 2 --seed 2 --extra-calls data/train_bn/pool.jsonl"}
    ]
   }
   ```
3. `git add experiments/kaggle_jobs/issue3_recipe_p2.json` (do not commit).
4. Run it exactly as in phase 1: pilot, full run, collect into `runs/kaggle-laya-recipe-p2`, summarise.
   - Kernel `laya-recipe-p2`.
   - The pilot is optional here if phase 1's pilot passed, because only the job file changed.
5. **Report the mean and the min–max over seeds 0, 1 and 2.** Seed 0 comes from phase 1. One seed can mislead;
   three seeds show whether a recipe is really better. Compute them with a few lines of Python over the
   `metrics.json` files, never by hand.

**Optional, only if phase 2 leaves over 4 hours of GPU quota this week:**
- Combine the two best changes in one recipe (for example `--epochs 3 --lr-encoder 1.5e-5`), with 3 seeds.
- Use a job file `issue3_recipe_p3.json` and kernel `laya-recipe-p3`.
- Ask the teammate first.

## Hand the models back

- On kaggle.com, open each kernel (`laya-recipe`, `laya-recipe-p2`) → Share → add the Kaggle user
  **aalveeaarham2003** as a collaborator (view access is enough).
- The PI's machine then downloads the model zips for the final evaluation on real calls. That evaluation happens
  only on the PI's machine (rule 2).

## What to post as comments on this issue

1. **After phase 1:**
   - the full `summary.md` table;
   - a ranking of the 8 recipes by macro-F1 of `laya-ft` on `gen-dev` (clean), with `acc. stated` on `probe`
     (clean and `asr-0.15`) beside it.
2. **After phase 2:** per chosen recipe, the mean and min–max over 3 seeds of the same metrics, for `laya-ft` and
   `laya-ft-smart`.
3. **Anything abnormal:** a failed job, or a seed near the "always not_discussed" baseline.
4. **The kernel versions** (from `kaggle kernels status` or the kernel page) and the exact command lines you ran.

**Say which recipe ranks first on development data, but do not call it final.** The PI chooses the final
recipe with the paired bootstrap on real development calls.

## Done when

- Phase 1 and phase 2 have finished.
- Both comments are posted.
- The kernels are shared with aalveeaarham2003.
