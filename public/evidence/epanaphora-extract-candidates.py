#!/usr/bin/env python3
"""IR-04 epanaphora holdout: candidate extraction + published features.

Reproduces Dubremetz & Nivre (2018) §4 extraction on the released EuroSv
splits (github.com/mardub1635/chiasmusDetector/EN-EU-2000-2010-EuroSv-EN.txt).
Rule (final, §4.2): sequences of adjacent sentences sharing >=2 identical
words (not lemmas) at the beginning. Maximal runs = one candidate.

Sentences here = one raw file line (repo README: xml files index character
offsets of Stanford parses over these files), so run-lengths follow the file
lines rather than a second round of sentence splitting. Deviation documented.

Outputs: candidates.jsonl (all fields), pool counts, coverage vs published
2,369 (train) / 1,154 (test).
"""
import json
import re
import sys

import spacy

TRAIN = "cd_euro0to16.txt"
TEST = "cd_euro16to24.txt"
WORDRE = re.compile(r"[A-Za-z0-9]")

nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])


def load_lines(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        return [ln.replace("\r", "").strip() for ln in fh]


def prefix_form_run(a_words, b_words):
    """Number of identical leading word-forms (case-insensitive) between two token lists."""
    k = 0
    while k < len(a_words) and k < len(b_words) and a_words[k].lower() == b_words[k].lower():
        k += 1
    return k


def prefix_lemma_run(a_lems, b_lems):
    k = 0
    while k < len(a_lems) and k < len(b_lems) and a_lems[k] == b_lems[k]:
        k += 1
    return k


def suffix_lemma_run(a_lems, b_lems):
    k = 0
    while k < len(a_lems) and k < len(b_lems) and a_lems[-1 - k] == b_lems[-1 - k]:
        k += 1
    return k


def suffix_pos_run(a_pos, b_pos, a_lems, b_lems):
    """Common trailing POS run, lemmas must differ afterwards (end-tag similarity)."""
    k = 0
    while k < len(a_pos) and k < len(b_pos) and a_pos[-1 - k] == b_pos[-1 - k]:
        k += 1
    # subtract common lemmas (feature is for tags shared while lemmas differ)
    sl = suffix_lemma_run(a_lems, b_lems)
    return max(0, k - sl)


def analyze_frag(name, lines):
    """Extract maximal adjacent runs sharing >=2 leading identical word-forms."""
    # tokenize everything first (word tokens only, excluding punct/space)
    docs = []
    for doc in nlp.pipe(lines, batch_size=1000):
        words = [t.text for t in doc if WORDRE.match(t.text)]
        lems = [t.lemma_.lower() for t in doc if WORDRE.match(t.text)]
        pos = [t.pos_ for t in doc if WORDRE.match(t.text)]
        ends_strong = bool(len(doc)) and (
            doc[-1].text in "!?"
            or (len(doc) >= 2 and doc[-2].text in "!?" and doc[-1].text in "\"'”’)»")
        )
        docs.append((words, lems, pos, ends_strong))

    cands = []
    i = 0
    n = len(docs)
    while i < n - 1:
        # can lines i and i+1 start a run?
        if prefix_form_run(docs[i][0], docs[i + 1][0]) >= 2:
            j = i
            key = [t.lower() for t in docs[i][0][:2]]
            run = [i]
            while j + 1 < n and [t.lower() for t in docs[j + 1][0][:2]] == key:
                run.append(j + 1)
                j += 1
            cands.append(run)
            i = j + 1
        else:
            i += 1

    out = []
    for ci, run in enumerate(cands):
        sents = [docs[k] for k in run]
        ns = len(run)
        strong = sum(1 for s in sents if s[3]) / ns
        avglen = sum(len(s[0]) for s in sents) / ns
        # pairwise features over adjacent pairs inside the run
        pstart = pend = ptags = pdos = pdsc = 0.0
        npr = ns - 1
        for a, b in zip(sents, sents[1:]):
            sl = min(len(a[1]), len(b[1]))
            if sl == 0:
                continue
            lr = prefix_lemma_run(a[1], b[1])
            pstart += lr / sl
            sr = suffix_lemma_run(a[1], b[1])
            pend += sr / sl
            ptags += suffix_pos_run(a[2], b[2], a[1], b[1]) / sl
            # DoS: divergent tokens at first divergence / shared leading lemmas (paper ex.27 analogue)
            d = (1 if lr < len(a[0]) else 0) + (1 if lr < len(b[0]) else 0)
            pdos += d / lr if lr else 0.0
            # start similarity with tags (divergent tags / shared)
            pt = (1 if lr < len(a[2]) and (lr >= len(b[2]) or a[2][lr] != b[2][lr]) else 0)
            pdsc += pdos
        # same strict at start: all runs share first form+lemma by construction (>=2 forms) -> 1
        same_strict = 1
        out.append({
            "id": f"{name}-{ci:04d}",
            "frag": name,
            "lines": run,
            "text": " ".join(lines[k] for k in run),
            "sentences": [lines[k] for k in run],
            "n_sent": ns,
            "strong_punct": round(strong, 4),
            "avg_len": round(avglen, 2),
            "start_sim_lemma": round(pstart / npr, 4) if npr else None,
            "end_sim_lemma": round(pend / npr, 4) if npr else None,
            "end_sim_tag": round(ptags / npr, 4) if npr else None,
            "dos": round(pdos / npr, 4) if npr else None,
            "same_strict_start": same_strict,
            "strommer": (ns >= 3) or (strong > 0) or (avglen < 10),
        })
    return out


def main():
    res = {}
    for name, path in (("train", TRAIN), ("test", TEST)):
        lines = load_lines(path)
        cands = analyze_frag(name, lines)
        # strict validation: every member of a run must share the run's
        # normalized first-2 word-forms with the first member
        violations = []
        for c in cands:
            toks = []
            for s in c["sentences"]:
                doc = nlp(s)
                w = [t.text.lower() for t in doc if WORDRE.match(t.text)]
                toks.append(tuple(w[:2]))
            if any(t != toks[0] or len(t) < 2 for t in toks) or c["n_sent"] != len(c["lines"]):
                violations.append((c["id"], toks))
        if violations:
            print(f"{name}: {len(violations)} INVALID RUNS, first two:", file=sys.stderr)
            for vid, vt in violations[:2]:
                print("  ", vid, vt, file=sys.stderr)
            sys.exit(2)
        with open(f"candidates_{name}.jsonl", "w", encoding="utf-8") as fh:
            for c in cands:
                fh.write(json.dumps(c, ensure_ascii=False) + "\n")
        pre = sum(1 for c in cands if c["strommer"])
        res[name] = {"lines": len(lines), "candidates": len(cands),
                     "strommer_preselected": pre, "validated": True}
        print(name, json.dumps(res[name]), file=sys.stderr)
    with open("extract_counts.json", "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
