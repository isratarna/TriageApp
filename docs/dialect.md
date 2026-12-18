# Bangla dialects: what we measured, what data exists, and the plan

Status: revised 2026-12-09 after the deep-research report
[`research_dialect_data.md`](research_dialect_data.md), which holds the sources for every claim below.
The plan in section 4 is a **proposal waiting for PI approval**; nothing in it is built yet.
All accuracy figures in section 5 are guesses, not results.

## 1. What we measured

Probe v3 holds only two dialect items. Both use Dhaka-area colloquial forms (`v3-dialect-01`, `v3-dialect-02`).
Probe v3 is frozen held-out data. These numbers were read from stored runs and must not be used for tuning.

Stated findings correct, out of 3 (from `runs/bench/compare-probe-v3/rows.jsonl`, clean condition):

| Reader | Correct | Missed |
|---|---|---|
| zero-shot `laya` | 1 | rash ("গা ভরা গুডি উডছে"), unable to feed ("খাইবার পারে না") |
| `laya-smart` | 1 | rash, unable to feed |
| `lexical` | 1 | rash, unable to feed |
| `jev-smart` | 1 | rash, unable to feed |
| `jev` | 2 | rash |

**No reader recognises the dialect form of "rash".** The problem is vocabulary that no reader has
seen; it is not specific to Laya. Two items cannot support any claim, which is why we need a dialect test set (section 4).

## 2. Dialect in the 354 real calls

The 354 calls come from `dataset/all_calls.csv` in the patient-calls repo. Counts by `caller_location`:

| Area | Callers |
|---|---|
| Chittagong area, incl. 6 from Cox's Bazar camps | about 15 |
| Sylhet and Sunamganj | about 8 |
| Noakhali | 3 |
| Barishal, Bhola, Patuakhali | 3 |
| Location not given | 104 |

Callers on TV tend to shift toward standard Bangla. The transcripts (Gemini or YouTube captions)
probably spell dialect words in standard form. **The real calls will therefore say little about
dialect.** They need a dedicated dialect test set.

## 3. Public resources

Full table of more than 40 datasets, with quoted licences: [`research_dialect_data.md` §7](research_dialect_data.md).
None of them were downloaded during the research. Read each licence again on the download page.

**Licence tiers**:
- **CC BY / Apache / CC0**: free to use, including as examples in API prompts.
- **NC**: internal training and analysis only.
- **SA**: anything derived from it carries the same licence.
- **No licence**: excluded.

Never send NC text or the real calls through the free Gemini tier.

### Dialect ↔ standard text to use first (all CC BY 4.0, native-written)

| Dataset | Content | Use |
|---|---|---|
| [Vashantor](https://data.mendeley.com/datasets/bj5jgk878b) | 2,500 standard × 5 dialects (Chittagong, Noakhali, Sylhet, Barishal, Mymensingh) | retrieval, lexicon, Probe A, converter pilot |
| [Kothon](https://data.mendeley.com/datasets/2fv6vf9v2z) | 8,000 Chittagonian + 9,300 Sylheti | same |
| [Merged corpus](https://data.mendeley.com/datasets/42gvc83xkg) | 15,376 pairs; Barishal, Chittagong, Sylhet, Noakhali | retrieval, lexicon |
| [ChatgaiyyaAlap](https://data.mendeley.com/datasets/wtms9xbkkw) | Chittagonian pairs + `dictionary.csv` | lexicon seed |
| [ChattogramSent](https://data.mendeley.com/datasets/k6hts2ktxw) | 7,052 Chittagonian items | retrieval, Probe A |
| [Sylheti→Standard](https://data.mendeley.com/datasets/5rmskrvh6g) | 5,002 pairs | retrieval, Probe A |
| [FeniVerse](https://data.mendeley.com/datasets/25r923frfj) | 4,094 Feni triples | retrieval, Probe A |
| [BhashaRup](https://data.mendeley.com/datasets/5h5vkhm9n5) | Vashantor's 2,500 sentences in 7 regions | retrieval (dedupe against Vashantor) |
| [ChatgaiyyaBench](https://huggingface.co/datasets/AsifZaman1912/ChatgaiyyaBench) | `lexicon.json`, 656 Chittagonian rules | lexicon, character rules |
| [BD-Dialect](https://data.mendeley.com/datasets/k769s4vk5z), [BRWDS](https://data.mendeley.com/datasets/6pd2c48m66), [BanglaRegionalTextCorpus](https://data.mendeley.com/datasets/92r62h4k5k) | word lists (950 × 6; 347 × 8 divisions; Rangpur/Barisal/Narail/Khulna) | lexicon seed |
| [BanglaDial](https://data.mendeley.com/datasets/sx6ybcps2n) | 60,729 dialect-labelled sentences, not parallel | dialect-ID model |

Corrections to the first version of this file:
- **Dwadash** is CC BY-NC-SA 4.0: internal lexicon mining only, never in prompts.
- **ONUBAD**'s record lists no files. Its content is reachable through the merged corpus and ChatgaiyyaBench.
- **RegSpeech12**'s licence is unverified (the paper states none).

**Leakage**: Vashantor's standard sentences reappear in BhashaRup, the merged corpus, BanglaDial and ChatgaiyyaBench. Deduplicate on the standard side before any split.

### Health text (lexicon and pretraining only; none has present/absent/not-discussed labels)

- **CC BY**: KU-Bangla-Measles (2,000 fever and rash comments), Descriptive Symptoms-to-Disease, Colloquial Primary Medical Issues.
- **Apache**: doctor_qa_bangla (5,135 child-health rows).
- **NC-SA**: Bangla-HealthNER (31,783 samples with Symptom spans), internal use only.
- **DocTalkBN**: no licence stated, so not usable for now.

### Dialect + health

**Nothing is downloadable.**
- BanglaCHQ-Prantik: no URL.
- BanglaMedBench: dialect files return 404 and the licence reads "TODO".
- The Sylheti symptom-speech corpus: not released.

### West Bengal and speech

- **No West Bengal district dialect text corpus exists.** Nearest substitute: [VAANI](https://huggingface.co/datasets/ARTPARK-IISc/Vaani), CC BY 4.0 behind a click-through, with district-tagged transcripts from 11 West Bengal districts.
- **Speech test sets with a verified licence**: VAANI, IndicVoices, FLEURS bn_in, OpenSLR 37 (SA).

### What the literature says about LLM-written dialect

- **Without examples, LLMs barely write dialect.** Standard→dialect translation without examples scores about 5–12 BLEU. With fixed few-shot prompts the best is 23.67 BLEU (Sylheti, Gemini 2.5 Flash).
- **Retrieved real sentence pairs help most.** They lift scores to about 30–45 BLEU. Retrieval matters more than model size.
- **LLM judges agree with each other more than with humans.** Agreement with human ratings is low (CCC 0.40–0.51) even where two LLM judges agree with each other at 0.86. Agreement between judges is not evidence of correctness.

## 4. Plan (pending PI approval)

The public corpora carry no labels for our task, so Laya cannot train on them directly. They serve
as raw material. Order of work: measure first, then add components one at a time. Keep a component
only if it shrinks the dialect gap across 3 seeds, at a cost of at most about 1 point of macro-F1 on standard Bangla.

1. **Day-one grep (highest value, no keys needed).** Download the CC BY corpora above. Search for
   the forms that broke every reader (গুডি, উডছে, খাইবার) and the standard words for the 23
   three-way findings. Count, per dialect, how many sentences have a symptom or negation word on
   the standard side; that count is the size Probe A can reach. **If the clinical forms appear in no
   corpus, nothing below will teach them, and the paper must say so plainly.**
2. **Probe A: frozen dialect test (no native speakers).** Native-written dialect sentences from
   held-out pairs whose standard side has a clinical or negation word.
   - Never used for retrieval, lexicon mining or training. Deduplicated on the standard side.
   - Primary metric: the **consistency gap**, meaning how often a reader's answer on the dialect
     side differs from its answer on the standard side. No labels needed. Reported per dialect.
   - Secondary metric: accuracy against silver labels on the standard side (`lexical` and two LLM
     teachers must agree, else drop).
   - A dialect with fewer than about 100 clinical sentences is reported as too small.
   - First measurement: the P5.1 models and zero-shot Laya, on a Kaggle GPU.
3. **Clinical dialect word list, used as cues in the language layer.**
   - Pool the parallel pairs. Align words with SimAlign and eflomal; keep pairs both aligners find
     at least twice.
   - Learn character rules (for example ট/ঠ→ড) to catch unseen inflections.
   - Keep only the standard synonyms of the 23 findings plus negation and hedge words.
   - Add them as **extra cues in `configs/bangla.yaml`**. Do not rewrite the caller's text.
     Optionally run the reader on a normalised copy as well and fuse the two outputs.
   - Hold some entries out of training so that generalisation is measured.
   - No dialect word is ever written from memory.
4. **Convert some generated calls into dialect, turn by turn.**
   - For each turn, retrieve k = 5 or 10 similar pairs (BM25 + Bengali sentence embeddings, CC BY
     corpora only). List the word-list substitutions as required. Forbid adding or dropping
     findings, negations or numbers.
   - Reject a converted call if Laya plus the language layer, run on a back-normalised copy,
     disagrees with the call's specification labels. Also reject it if a dialect-ID model trained
     on Vashantor or BanglaDial judges it standard.
   - Start with 30% of the realistic calls converted. Sweep 0 / 15 / 30 / 50%.
   - The converter (model and k) is chosen by the pilot of COMPLETION_PLAN P5.3. The score is chrF
     against held-out native references, plus a copy check that catches output that just repeats
     the standard sentence.
5. **Character noise.** One random character edit on 10–15% of tokens, in template and realistic
   training items. Cheap; helps spelling shifts, not new words.
6. **Continued pretraining (only if a gap remains after steps 3–5).** Train the encoder on pooled
   dialect text, VAANI West Bengal transcripts and the template calls.
7. **A dialect→standard translator, offline only.** Small translators still get 15–32% of words
   wrong (Vashantor's DialectBanglaT5). That is enough to flip a negation, so a translator never
   sits in front of the reader. A BanglaT5 standard→dialect model may serve as an extra generator
   with no quota.
8. **Speech recognition.** Word error rate per region on VAANI, IndicVoices and FLEURS bn_in, plus
   RegSpeech12 once its licence is read. This is plan item D7. Fine-tuning Laya cannot fix a
   recogniser that breaks on dialect.

### Day-one grep result (2026-12-09)

Downloaded: 17 CC BY 4.0 Mendeley datasets (35 MB, sha256 checked) into `cache/dialect/raw/`
(git-ignored). Script and counts: `cache/dialect/grep_terms.txt`.

- **গুডি appears 10 times, never as "rash".** It occurs as a plural suffix (ছাত্রগুডি) or a game
  piece (ছক্কা গুডি). **উডছে appears twice**, as "water is rising" (ফানি উডছে). The clinical sense is
  in no corpus.
- **The sound change is attested.** ঠ→ড occurs in উডছে = উঠছে and উডি = উঠে, so a character rule
  turns গুটি উঠছে (attested 67 and 267 times) into গুডি উডছে. Step 3's character rules are
  therefore the route to this word, not the word list.
- **খাইবার (dialect "to eat") appears 112 times** in everyday contexts, so the verb is learnable.
- **Standard symptom words are common** in KU-Bangla-Measles and Symptoms-to-Disease (জ্বর 826
  and 562; ফুসকুড়ি 24 and 129). Dialect corpora also mention fever (জ্বর in BanglaDial 76,
  ChattogramSent 44). Counts are substring matches (শ্বাস also matches বিশ্বাস), so treat them as
  rough.

## 5. Expected outcome (guesses, not results)

- After fine-tuning: about 0.70–0.85 on dialect test sentences, against 0.85–0.93 on standard Bangla.
- **Words missing from every corpus will stay unread.** If the day-one grep finds no clinical forms, expect the word list to help only with spelling shifts.
- **Heavy Chittagonian and Sylheti will stay partial.** Mild regional speech should work. The paper must not claim full dialect support.
- **Cost**: the converter pilot is about $4 and conversion about $3.4, inside the ≈$15 total in COMPLETION_PLAN P5.3. No people.

## 6. Open actions

PI decision, 2026-12-09: no native speakers and no author emails for now.

| Action | Owner |
|---|---|
| Download the CC BY corpora; day-one grep; count possible Probe A size per dialect | Claude |
| Build Probe A, freeze it, measure the dialect gap of the P5.1 models | Claude |
| Mine the word list; add cues to the language layer; re-measure | Claude |
| Converter pilot (needs one Gemini key and one Groq key in `.env`) | PI: keys; Claude: run |
| Check ONUBAD's "Download All" and RegSpeech12's licence field in a browser | PI (optional) |
| Native-speaker spot-check, if speakers become available later | PI (optional) |
