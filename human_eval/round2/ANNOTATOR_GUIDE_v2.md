# Annotator guide: rationale study, round 2

Thank you for helping. This guide covers everything you need. Please read it once in full before you start.

## What you will see

Your sheet (`annotator_A.csv` or `annotator_B.csv`) has 300 rows. Each row shows:

| Column | What it is |
|---|---|
| `item_id` | Row identifier. **Do not change it.** |
| `input` | A short text: a sentence from a conversation, a health claim, or a premise–hypothesis pair. |
| `label` | A label someone gave to the input. |
| `rationale` | A short explanation written for a label. |
| `supports_label` | **You fill this in: 1 or 0** (Question 1). |
| `grounded` | **You fill this in: 1 or 0** (Question 2). |
| `note` | Optional: anything unclear or ambiguous. |

The rows come from three kinds of input. Each has its own labels:

- **Sentence sentiment:** NEGATIVE, NEUTRAL, POSITIVE.
- **Health claims:** TRUE, FALSE, MIXTURE (partly true), UNPROVEN.
- **Premise and hypothesis:** ENTAILMENT (the hypothesis follows from the premise), NEUTRAL (it might or might not be true), CONTRADICTION (it cannot be true if the premise is).

## The two questions

**Question 1, `supports_label`: does the rationale, on its own, give a reason for the shown label?**
- **1 = yes:** someone reading only the rationale would see why the label was given.
- **0 = no:** the rationale gives no reason for this label, points to a different label, or only repeats the label's name.

**Question 2, `grounded`: is the rationale consistent with the input text?**
- **1 = yes:** it does not contradict the input or invent facts that are not in it.
- **0 = no:** it misstates the input or adds facts that are not there.

Answer the two questions separately. A rationale can support the label (Q1 = 1) and still misstate the input (Q2 = 0), or the other way round.

## Rules for Question 1

1. **Judge the rationale against the label shown, not against the right answer.** You don't need to decide whether the label is correct for the input. If the label is POSITIVE and the rationale explains why it is positive, answer 1, even if you think the input is neutral.
2. **Some labels have been changed on purpose.** For some rows the shown label is not the one the rationale was written for. Judge only whether the rationale supports the label *as shown*. If it argues for a different label, answer 0.
3. **Short rationales count if they clearly point to the label.** For POSITIVE, "ease of use" is a reason (1). For NEUTRAL, "objective description" is a reason (1).
4. **Naming the label is not a reason.** "This is neutral" or "The claim is false" gives no reason, so answer 0, unless it adds something like "...because no study is cited".
5. **Mixed rationales:** if the rationale gives reasons for more than one label, answer 1 only if one of its reasons clearly supports the shown label. Add a note.
6. **Use only the rationale and your general knowledge** to decide whether it gives a reason. Don't look up sources.

## Illustrative examples (invented; not from your sheet)

| Input | Label | Rationale | Q1 | Q2 | Why |
|---|---|---|---|---|---|
| "The new portal finally lets me book visits in two clicks." | POSITIVE | ease of use | 1 | 1 | A short phrase that clearly gives a positive reason. |
| "The new portal finally lets me book visits in two clicks." | NEGATIVE | ease of use | 0 | 1 | The reason points to POSITIVE, not the shown label. |
| "Clinic opens at 9 a.m. on weekdays." | NEUTRAL | This is neutral. | 0 | 1 | Only repeats the label. |
| Claim: "Vitamin C cures the common cold." | FALSE | Trials show vitamin C does not prevent or cure colds, though it may slightly shorten them. | 1 | 1 | Gives a reason the claim is false. |
| Claim: "Vitamin C cures the common cold." | FALSE | The claim was made by a senator in 2019. | 0 | 0 | Gives no reason for FALSE, and the senator is not in the input. |
| Premise: "A man is playing a guitar on stage." Hypothesis: "A man is performing." | ENTAILMENT | Playing guitar on stage is performing. | 1 | 1 | Explains why the hypothesis follows. |
| Same pair | CONTRADICTION | Playing guitar on stage is performing. | 0 | 1 | The reason supports ENTAILMENT, not CONTRADICTION. |

## How to work

- **Do the practice sheet first** (`practice.csv`, 15 rows). Then go over it with the coordinator before starting your main sheet.
- **Work alone.** Don't discuss any item with the other annotator until both sheets are finished and handed in.
- **Pace:** expect about 50–75 seconds per row, roughly 4–6 hours in total. Please split it into sessions of at most about 100 rows, with breaks.
- **Fill every row** with 0 or 1 in both columns. If you are unsure, pick the better answer and write a short note.
- **Don't change, delete or move columns, and don't edit any text.** Sorting rows is fine.
- **Saving:** in Excel use *File → Save As → CSV UTF-8*. In Google Sheets use *File → Download → .csv*. Keep the file name.
- **Keep a rough log** of the time you spent; the paper reports it.
- You will not see which system produced each rationale, or any automatic score. Please don't try to find out, and don't open any other files in the folder.

Questions about the instructions (not about specific rows) can go to the coordinator at any time.
