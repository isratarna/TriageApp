# Live page trial: observer sheet

For the person who watches (issue #13). Two or three researchers each try the live page alone for the first
time, about 15 minutes each. We are testing the page, not the person.

## Before each person

1. Start the page (README, "Live test page") and open it in a **new private window**, so that nothing from
   the last person is left. Leave it at the top, with the box "New here? Three short tasks" showing.
2. Have one short Bangla recording ready for task 2: **someone on the team reading a script aloud. Never a
   recording of a real patient or a real call.**
3. Write down the reader shown on the page (name and hash): ____________________

## What to say at the start

> "Please do the three tasks at the top of the page, in order. Say aloud what you are thinking. I can't
> help while you work, because we want to see where the page is unclear. You can stop at any time."

## The three tasks, as on the page

| | Task | Text on the page | Done when |
|---|---|---|---|
| 1 | **Play a script** | "The computer plays a short call. Watch the findings appear on the right." | Findings appear on the right |
| 2 | **Open a clip** | "Any short Bangla recording with no patient information, for example yourself reading a script." | The clip's words are on the page and were read |
| 3 | **Compare two readers** | "Reads the same call with another reader and lists the findings they disagree on." | They can say where the two readers disagree, or that they agree |

## While they work

- **Do not** point, explain a word, name a button or say whether something is right. The page asks them to
  confirm that there is no real patient information: let them find and tick that box themselves.
- If they ask, say only: "What would you try if I were not here?"
- If they are stuck for 2 minutes, write "stuck", give one hint, and write down the hint. The task then
  counts as **done with help**.
- Stop them at once if they are about to open a real patient's recording or type real patient details.

## Afterwards, ask

1. What was the most confusing moment?
2. What did you expect to happen that did not?
3. In your own words, what is this page for, and what must it not be used for?

## Notes

Write P1, P2 or P3, **never a name**, and no voice or screen recording.

| Person | Task | Done alone / with help / not done | Minutes | Where they stopped, and their words | Change to make |
|---|---|---|---|---|---|
| P1 | 1 | | | | |
| P1 | 2 | | | | |
| P1 | 3 | | | | |
| P2 | 1 | | | | |
| P2 | 2 | | | | |
| P2 | 3 | | | | |
| P3 | 1 | | | | |
| P3 | 2 | | | | |
| P3 | 3 | | | | |

Answers to the three questions: P1 ____ P2 ____ P3 ____

When everyone is done, put the "Change to make" column on PR #23. The PR is merged after those points are fixed.

## First notes, 16 December 2026 (one researcher)

Not a full run of the sheet: the notes came as four remarks, without times or which tasks were finished.

| What they said | Change made |
|---|---|
| The next question asks seven danger signs at once | One question at a time; a sign already answered is not asked again |
| It is in English, and a health worker may not know English | The question, the main results and the page open in Bangla |
| The call part is unclear: what goes where, and who speaks? | Three instruction lines in the call box, and "Whose words come next?" above the choice |
| It does not tell the speakers apart | Not solved. Tap the name on a turn to change it. Guessing from the words was tried on dev-A and dropped: the best rules found 12-44% of the health worker's turns and mislabelled 6-38% of the caregiver's |
| Fever was missed when speech recognition wrote যর | Unambiguous misspellings are corrected before mmBERT reads (dev-A, one seed: 153 to 154 of 184 right; on recognised speech 117 to 118) |

A native Bangla speaker (member B) checked the new Bangla wording on 16 December 2026 and changed one text: the
question about not eating or drinking. This was a language check, not a clinical review.
