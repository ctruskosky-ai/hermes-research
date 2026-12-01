# Epanaphora holdout — annotation guide (constructed set, Hermes IR-04)

Prepared 2026-11-29 for task t_15e7a5fc. This guide reproduces the published
annotation instructions of Dubremetz & Nivre (2018), *Rhetorical Figure
Detection: Chiasmus, Epanaphora, Epiphora* (Frontiers in Digital Humanities
5:10, §2.2, §4.1, Table 2) and their fuller form in Dubremetz's doctoral
thesis *Computing Style: The Case of Chiasmus, Epanaphora, Epiphora* (Acta
Universitatis Upsaliensis, Studia Linguistica Upsaliensia 18, 2018, §3.5).
It is used to build a **constructed holdout**, not a replication of the
paper's Table 8 gold: the original judgments were never published.

## 1. What counts as a candidate

A candidate is a sequence of **adjacent sentences** (file lines in the EuroSv
Europarl splits) that share **at least two identical opening word-forms**
(case-insensitive, punctuation ignored; identical words, not lemmas — paper
§4.2). Consecutive sentences extending the same opening bigram form one
maximal-run candidate. Repetition across *non-adjacent* sentences (example 10
in the paper) is not a candidate under this rule.

## 2. Task

Label each candidate as a case of **rhetorical epanaphora**: "the repetition
of a word at the beginning of successive clauses or sentences" (OED) **that
is used to produce a rhetorical effect** — emphasis, clarity, amplification
or emotional effect (Strommer 2011, p. 40, as adopted in the paper §4.1 and
quoted in thesis §3.5.2). The question is deliberately left to annotator
intuition: the authors state there are no existing guidelines and no exact
criterion separating rhetorical from non-rhetorical repetition.

## 3. Categories (paper §2.2, Table 2)

| Category | Meaning here |
|---|---|
| **True** | The repeated opening reads as an intentional stylistic device with a felt effect (emphasis, insistence, rhythm, emotion). |
| **Borderline** | Defensible either way; genuine ambiguity. |
| **False** | Incidental repetition: stock formulae ("I would like to remind the House…"), procedural/parliamentary boilerplate, mid-flow subject repetitions in plain argument, coincidental sentence-initial overlap, headings. |
| **Duplicate** | The candidate is an artefact: the same text repeated mechanically (section titles, correction lines), not a continuous rhetorical sequence. |

Scoring rules (paper §2.2, Table 2 note, §4.3.1): only candidates judged
**True by both annotators** count as positive; **Borderline counts as False**
for scoring; **Duplicate is excluded** from the count.

## 4. Adjudication questions (thesis §3.5.2, verbatim gist)

When undecided, ask:
1. Does this instance resemble a canonical example cited in dictionaries and
   stylistic handbooks?
2. If one of the repeated words were replaced by a synonym, would an effect
   of rhythm, meaning, or emotional impact be lost?
3. If the sentences had to be translated into a very different language
   (e.g. Japanese), would the repetition have to be reproduced at almost any
   cost?

"yes" to these supports True; neutral answers on flat procedural text support
False; mixed answers support Borderline.

## 5. Procedure

- Two annotators label **every** candidate in the pool, independently and in
  randomized order, without seeing machine scores or each other's labels
  (paper §3.5.2 footnote and §4.3.1: randomization avoids bias toward the
  machine).
- Disagreements (any True/Borderline pairing that is not both-True) are
  discussed; the discussion outcome is recorded in notes.
- Inter-annotator Cohen's κ is reported (paper: κ = 0.85 for epanaphora
  judgments).

## 6. Calibrating examples from the paper

- True (paper examples 23, 31): "Paranoid? Paranoid! Who says I'm Paranoid?";
  "Poor old European Commission! Poor old European Council! Poor old Europe!"
- False (paper examples 24–26): "It is right that we should discuss it…" +
  "It is right to say…"; "I would like to thank… / I would like to stress…"
  (repetition of polite form); flat "The problem is… / The problem is…" in
  an unmarked report.
- False/borderline mix (example 27): "And so what? And now what?" — the
  DoS feature exists precisely to help the model separate such cases.

## 7. Deviations from the published protocol (disclose with every score)

1. **Annotators are language models** (Hermes lead model + one isolated
   qwen3.8-flash worker), not the two human literary experts of the paper.
   LLM labels are a proxy; human re-annotation supersedes them.
2. Discussion of disagreements is adjudicated by the pipeline lead from the
   written notes, not by face-to-face expert discussion.
3. Tokenization is spaCy `en_core_web_sm` (UD POS/lemmas) instead of
   Stanford CoreNLP 3.5.2; sentence units are raw file lines, not a second
   parse-level segmentation.
4. Pools are scaled down (≈ top-45 per system instead of top-200), so
   precision/recall are **relative to the constructed pool**, exactly as the
   authors themselves note for their method: "we will never really know what
   the recall of our machine on our corpus is, because the recall at test
   time is only relative to the union of the top candidates of each system"
   (thesis §3.5).

## 8. Never conflate

Scores computed on this holdout must always be labeled **constructed holdout
(Hermes, 2026-11-29)** and never presented as, or compared against, the
paper's published 48.97 F-score as if the same gold were involved.
