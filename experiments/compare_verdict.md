## Verdict (2026-10-04, hand-written after reading the tables above)

**Best overall: `jev`.** It has the highest accuracy on stated findings on all three sets (held-out
0.960, probe v2 0.933 tied with `jev-smart`, scripts 1.000), the best calibration (ECE 0.008), the fewest
missed findings, and it loses nothing under simulated speech errors on the held-out set (0.960 ->
0.960). Live it takes about 1 s per caregiver turn (p90 2.9 s; one network outlier at 21 s) and costs
about $0.00015 per turn.

**Safest: `jev-smart`** (and `lexical`). They had zero false "absent" readings on the held-out set,
against 0.009 for `jev` (it read a few findings that were never mentioned as denied). `jev-smart` has
the best macro-F1 (0.974) and the steadiest speed (p90 1.8 s). The price is recall: it only asks the
model about findings that the lexicon or the health worker's question points to, so it misses
phrasings that the lexicon does not know (missed present 0.139 vs 0.028).

**Best without an API (offline, free): `laya-smart-fast`.** Held-out 0.880, near-zero false absent,
but 5.3 s per turn on this laptop's CPU (p90 10 s). Option rotation (`laya-smart`) gives no accuracy
gain on any set and is 1.7x slower: drop it.

**Fastest: `lexical`** (21 ms to read; about 0.5 s per turn including decisions). It is a useful
floor and fallback, but its numbers on the live scripts (0.994) are in-sample: the lexicon was
written from those scripts.

**Not usable: plain `laya`** (zero-shot). Held-out 0.240 with 44% false absent, 17 s per turn.

**How sure is this?** The top four are not separated statistically on the held-out set. With exact
McNemar tests on the same 50 stated findings: `jev` vs `jev-smart` 48 vs 45 correct (p = 0.38), `jev`
vs `laya-smart-fast` 48 vs 44 (p = 0.22), `jev` vs `lexical` 48 vs 43 (p = 0.13). `jev` leads on
every set, which is consistent but not proof. To separate them, a set of roughly 300+ stated
findings with native-speaker labels is needed. Plain `laya` is clearly worse (CIs do not overlap).

**Recommendation for the live page:** `jev` when the API is available and accuracy matters most;
`jev-smart` when a false "absent" on an unasked danger sign is the error to avoid (the decision
engine treats "absent" as evidence); `laya-smart-fast` offline. The choice between the first two
is a safety trade-off for the PI, not an engineering one.

**Speed note.** About 0.5 s of every turn is the decision engine (Monte Carlo plus next-question
VOI over every caregiver turn so far). It grows with the call (about 1 s at 9 turns).
