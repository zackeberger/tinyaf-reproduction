"""AF, AFL, and SINUS rules for the TinyAF MGB cohort.

Call ``classify(text)`` with the interpretation text for one ECG, or ``None``
when no interpretation is available. It returns a dictionary containing:

- ``AF``, ``AFL``, ``SINUS``, and ``AF_OR_AFL``: each is ``True``, ``False``, or
  ``None`` (unknown).
- ``reason``: a description of the overall result, such as missing text or
  an indeterminate label.
- ``evidence``: how each mention of a rhythm was understood, such as positive,
  negative, uncertain, or historical. For example, "possible AF" supplies
  uncertain evidence for AF.

The function processes the text in four steps:

1. Clean up formatting, repair selected line breaks, and remove signing text.
2. Split the text into clauses and find mentions of AF, AFL, and sinus rhythm.
3. Read the surrounding words to determine what each mention means for the
   current ECG: for example, "no AF", "possible AF", and "history of AF" have
   different meanings.
4. Combine the evidence into a label for each rhythm, then compute AF_OR_AFL.
   SINUS needs its own affirmative evidence; a negative AF label does not
   establish sinus rhythm.
"""

import re

# Identifies this rule definition; update when labeling behavior changes.
RULE_VERSION = "2026-12-10.2"

# AF names, abbreviations, including "fibrilation".
# Word boundaries keep short abbreviations from matching inside other words.
AF = r"\b(?:afib|a[ -]fib|atrial\s*fibrill?ation|atrial\s+fib|af)\b"

# AFL names and abbreviations, including "aflutter" and "a-flutter".
AFL = r"\b(?:atrial\s*flutter|a[ -]?flutter|afl)\b"

# Sinus-origin rhythm terms, including bradycardia/tachycardia/arrhythmia and NSR.
# Bare "sinus" is recognized only before a rhythm alternative (e.g. "sinus or
# ectopic atrial rhythm"); context handling then marks that alternative uncertain.
# Sinus pause, arrest, and sick sinus syndrome alone are not positive matches.
SINUS = (
    r"\b(?:"
    r"sinus\s+(?:rhythm|bradycardia|brady|tachycardia|tachy|(?:brady)?arrhythmia)"
    r"|nsr"
    r"|sinus(?=\s*(?:or|versus|vs|/)\s*(?:ectopic|atrial|junctional|af))"
    r")\b"
)

# Case-insensitive mention patterns, indexed by the three independently read labels.
LEXICONS = {
    name: re.compile(pattern, re.I)
    for name, pattern in [("AF", AF), ("AFL", AFL), ("SINUS", SINUS)]
}

# Combined target lexicon used to locate neighboring mentions when deciding
# whether a connector describes alternative rhythms.
ANY_RHYTHM = re.compile(
    "|".join("(?:" + p + ")" for p in (AF, AFL, SINUS)), re.I
)

# Clause boundaries after selected word wraps have been repaired. Question marks
# remain within clauses because they can express uncertainty about a rhythm.
CLAUSES = re.compile(r"[;\n.!]+")

# Start of the signing/confirmation footer; normalize_text discards it and all
# following text so signer information does not become rhythm evidence.
FOOTER = re.compile(
    r"\b(?:(?:confirmed|reconfirmed|electronically(?:\s+signed)?"
    r"|interpreted|reviewed|signed)\s+by"
    r"|electronically\s+signed\s+in\s+muse\s+system)\b",
    re.I,
)

# Administrative lines usually provide location/referrer details, not findings.
# normalize_text removes them before clause splitting, unless the same line also
# contains a recognized rhythm: some reports append findings to a referrer line.
ADMIN_HEADER_LINE = re.compile(
    r"^[ \t]*(?:(?:loc(?:ation)?|ref|cardiology\s+fellow)[ \t]*:[^\n]*"
    r"|acc[ \t]*\d+\b[^\n]*)$",
    re.I | re.M,
)

# A comparison heading ending at its date/time has no finding of its own.
# Keep comparison lines with an actual statement, including an asserted rhythm.
COMPARISON_HEADER_LINE = re.compile(
    r"^[ \t]*(?:when[ \t]+)?compared[ \t]+with[ \t]+"
    r"(?:(?:the|last|previous)[ \t]+)*(?:ecg|tracing|recording)"
    r"(?:[ \t]+of)?[ \t]*"
    r"(?:\d{1,2}[-/](?:\d{1,2}|[a-z]{3})[-/]\d{2,4}"
    r"(?:[ \t]+\d{1,2}:\d{2}(?::\d{2})?)?)?"
    r"[ \t]*(?:\(unconfirmed\))?[ \t]*,?[ \t]*$",
    re.I | re.M,
)

# Optional modifiers between a context cue and a rhythm name. Probable/probably/
# likely are positive qualifiers, but do not override an outer cue such as "no",
# "history of", or "cannot exclude". This fragment does not itself assign a state.
MODIFIER = (
    r"(?:(?:underlying|coarse|fine|atypical|current|ongoing|paroxysmal"
    r"|probable|probably|likely)\s+)*"
)

# Uncertainty immediately before a mention, including "cannot exclude", "possible",
# "rule out", and a leading question mark; allowed modifiers may intervene.
# Probable/probably/likely alone are positive under the agreed study rules.
UNCERTAIN_PREFIX = re.compile(
    r"(?:\b(?:cannot\s+(?:exclude|rule\s+out)"
    r"|can\s+not\s+(?:exclude|rule\s+out)|could\s+be|may\s+be|might\s+be"
    r"|possible|possibly|suggestive\s+of|suspicious\s+for|suspected"
    r"|rule\s+out|r/o|questionable|question\s+of)\s+|\?\s*)" + MODIFIER + r"$",
    re.I,
)

# Uncertainty immediately after a mention, e.g. "AF?" or "AF cannot be excluded".
UNCERTAIN_SUFFIX = re.compile(
    r"^\s*(?:\?|(?:cannot|can\s+not)\s+be\s+excluded"
    r"|(?:is\s+)?(?:possible|suspected)\b)",
    re.I,
)

# Clear negation immediately before a mention, allowing the shared adjectives.
# Uncertainty is checked first so "cannot exclude" is not treated as absence.
NEGATIVE_PREFIX = re.compile(
    r"\b(?:no(?:\s+evidence)?(?:\s+of)?|without|absence\s+of"
    r"|negative\s+for|not(?:\s+in)?)\s+" + MODIFIER + r"$",
    re.I,
)

# Explicit absence immediately after a mention, e.g. "atrial flutter is absent".
NEGATIVE_SUFFIX = re.compile(r"^\s*(?:(?:is|are)\s+)?absent\b", re.I)

# Historical/resolved context immediately before a mention; it does not establish
# that rhythm as present in the current recording.
HISTORY_PREFIX = re.compile(
    r"\b(?:history\s+of|h/o|prior|previous|previously|formerly|resolved)\s+"
    + MODIFIER
    + r"$",
    re.I,
)

# The named rhythm ended or was replaced, e.g. "AF has resolved" or "AF replaced
# by sinus rhythm". These suffixes contribute negative current-rhythm evidence.
# "No longer with" describes a change in an accompanying finding, not rhythm loss.
RESOLVED_SUFFIX = re.compile(
    r"^\s*(?:(?:has|have|is|was)\s+)?(?:resolved|disappeared"
    r"|no\s+longer(?!\s+with\b)(?:\s+present)?"
    r"|replaced\s+by|been\s+replaced\s+by)\b",
    re.I,
)

# A mention following "replaced/replaces" names the old rhythm: in "sinus rhythm
# has replaced possible AF", AF refers to the replaced rhythm even when its
# earlier identification was uncertain. Modifiers may precede the rhythm name.
REPLACED_PREFIX = re.compile(
    r"\b(?:replaced|replaces)\s+(?:the\s+)?"
    r"(?:(?:possible|possibly|suspected)\s+)?" + MODIFIER + r"$",
    re.I,
)

# A mention that replaces another rhythm, is now present, or is unchanged is
# current positive evidence, including within a comparison statement.
CURRENT_SUFFIX = re.compile(
    r"^\s*(?:(?:has|have)\s+replaced|replaces|(?:is\s+)?now\s+present"
    r"|(?:is\s+)?unchanged|(?:is\s+)?present)\b",
    re.I,
)

# Attach a mention to an earlier recording, e.g. "AF on the previous ECG".
PRIOR_SUFFIX = re.compile(
    r"^\s*(?:on|in)\s+(?:the\s+)?(?:prior|previous)\b", re.I
)

# Explicit attribution to a previous recording, e.g. "previous ECG showed AF".
# Merely introducing a comparison ("Compared with the previous ECG, AF") does
# not make AF historical; an unqualified AF mention there remains positive.
COMPARISON_PREFIX = re.compile(
    r"\b(?:prior|previous)\s+(?:ecg|tracing|recording)"
    r"(?:\s+(?:which|that))?\s+(?:showed|demonstrated|had|has|with)\b",
    re.I,
)

# Broad unusable-rhythm screen imported by the corpus-audit helpers. classify()
# uses CURRENT_UNUSABLE below instead, to distinguish current from prior ECGs.
UNUSABLE = re.compile(
    r"\b(?:uninterpretable|unable\s+to\s+determine\s+(?:the\s+)?rhythm"
    r"|rhythm\s+cannot\s+be\s+determined|undetermined\s+rhythm)\b",
    re.I,
)


def nullable_or(af, afl):
    """Combine Python bool/None AF and AFL labels using the contract's OR rule.

    A true operand makes the endpoint true; two false operands make it false.
    All remaining combinations are unknown (None).
    """
    if af is True or afl is True:
        return True
    if af is False and afl is False:
        return False
    return None


# Treat DX/Diagnosis headers are context, not current-rhythm interpretation.
# classify() ignores these clauses.
CONTEXT_HEADER = re.compile(r"^\s*(?:dx|diagnosis)\s*:", re.I)

# Explicit indication/history headers classify the whole clause as historical.
HISTORICAL_HEADER = re.compile(
    r"^\s*(?:reason(?:\s+for\s+(?:test|study|exam))?|indications?"
    r"|clinical\s+(?:history|indication)|patient\s+history|history)\s*:",
    re.I,
)

# A clause introduced as history or as a description of an earlier recording.
# This also identifies context-only reports with no target rhythm mention.
HISTORICAL_CLAUSE_PREFIX = re.compile(
    r"^\s*(?:(?:on\s+)?(?:the\s+)?(?:prior|previous)\s+(?:ecg|tracing|recording)"
    r"|history\s+of|h/o|previously)\b",
    re.I,
)

# A turn from historical context to a current statement within the same clause.
CURRENT_TRANSITION = re.compile(r"\b(?:but|however|now|currently)\b", re.I)

# An unusable-rhythm statement at the start of a clause. classify() checks its
# context: a current statement makes all labels unknown, even with other rhythm
# mentions; a statement explicitly about a previous ECG does not trigger this.
CURRENT_UNUSABLE = re.compile(
    r"^\s*(?:current\s+)?(?:undetermined\s+rhythm|uninterpretable(?:\s+ecg)?"
    r"|unable\s+to\s+determine\s+(?:the\s+)?rhythm"
    r"|rhythm\s+cannot\s+be\s+determined)\b",
    re.I,
)

# Non-target rhythms used only to recognize alternatives such as "sinus versus
# junctional rhythm". These patterns do not produce additional output labels.
OTHER_RHYTHM = re.compile(
    r"\b(?:atrial\s+tachycardia|(?:ectopic\s+)?atrial\s+rhythm"
    r"|junctional\s+(?:rhythm|tachycardia)|supraventricular\s+tachycardia"
    r"|svt|ventricular\s+tachycardia)\b",
    re.I,
)

# Shared AF/AFL descriptions, including "AF versus AFL" and "atrial fibrillation/
# flutter". Under the agreed study convention, an affirmative match contributes
# positive evidence to BOTH labels. Negation, history, and explicit uncertainty
# still apply to the whole phrase; alternatives to another rhythm stay uncertain.
COMBINED_AF_AFL = re.compile(
    r"\b(?:(?:atrial\s*(?:fibrill?ation|fib)|a[ -]?fib|af)"
    r"\s*(?:/|or|versus|vs\.?)\s*(?:atrial\s*)?(?:flutter|afl)"
    r"|(?:atrial\s*flutter|a[ -]?flutter|afl)"
    r"\s*(?:/|or|versus|vs\.?)\s*(?:atrial\s*)?"
    r"(?:fibrill?ation|a[ -]?fib|af))\b",
    re.I,
)

# An alternative connector immediately before the next rhythm mention. Applied
# only between neighboring mentions so slashes in dates/rate units are not enough.
ALTERNATIVE_LINK = re.compile(
    r"(?:\b(?:versus|vs|or)\b|/)\s*(?:(?:possibly|probable)\s+)?$", re.I
)

# Explicit appearance, recurrence, or persistence after a rhythm mention, possibly
# separated by a short qualifier (e.g. "AF with rapid response has appeared").
# These statements remain current evidence even in a comparison clause.
QUALIFIED_CURRENT_SUFFIX = re.compile(
    r"^\s*(?:(?:with|at)\s+[^,;.!\n]{1,65}?\s+)?"
    r"(?:(?:has|have)\s+(?:now\s+)?"
    r"(?:appeared|developed|returned|recurred|emerged|occurred|persisted)"
    r"|(?:now\s+)?(?:persists|continues)|(?:is\s+)?now\s+present)\b",
    re.I,
)

# Join selected rhythm names split across a newline before clause segmentation.
WORD_WRAP = re.compile(
    r"\b(atrial|sinus)\s*\n\s*"
    r"(fibrill?ation|flutter|rhythm|bradycardia|tachycardia|arrhythmia)\b",
    re.I,
)

# Join a context cue to the rhythm on the next line, preserving its local scope.
PREFIX_WRAP = re.compile(
    r"\b(cannot exclude|cannot rule out|possible|probably|probable|likely"
    r"|no evidence of|history of)\s*\n\s*(?=atrial|sinus|af)",
    re.I,
)

# Join "replaced/replaces" to the following line's rhythm so replacement direction
# remains visible to the mention-context rules.
REPLACEMENT_WRAP = re.compile(
    r"\b(replaced|replaces)\s*\n\s*(?=atrial|sinus|af)", re.I
)

# Preserve resolution attached to a rhythm across a line break, such as
# "ATRIAL FIBRILLATION\nHAS DISAPPEARED", before clause segmentation.
RESOLUTION_WRAP = re.compile(
    r"(" + ANY_RHYTHM.pattern + r")\s*\n\s*"
    r"((?:(?:has|have|is|was)\s+)?(?:resolved|disappeared"
    r"|no\s+longer(?:\s+present)?|replaced\s+by|been\s+replaced\s+by))\b",
    re.I,
)


def select_interpretation(diagnosis_md, diagnosis_pc):
    """Return the original interpretation text and its source, preferring MD.

    Blank or signing-only fields are unavailable, so PC may fill those MD gaps.
    An uncertain or undetermined MD interpretation is still selected; it does
    not permit fallback to a more definite PC interpretation. Return
    ``(None, None)`` when neither source contains text beyond signing metadata.
    """
    for source, text in (
        ("diagnosis_md", diagnosis_md),
        ("diagnosis_pc", diagnosis_pc),
    ):
        if text is not None and FOOTER.split(text, maxsplit=1)[0].strip(
            " \t\r\n;.!"
        ):
            return text, source
    return None, None


def normalize_text(text):
    """Prepare one report string for mention detection without changing its case.

    Remove signing text and administrative/comparison headings, normalize
    carriage returns and "vs.", and repair the specific line wraps above.
    Other clause boundaries remain. Preserve the original text separately.
    """
    text = FOOTER.split(text, maxsplit=1)[0].replace("\r", "\n")
    text = ADMIN_HEADER_LINE.sub(
        lambda match: match.group(0)
        if ANY_RHYTHM.search(match.group(0)) or OTHER_RHYTHM.search(match.group(0))
        else "",
        text,
    )
    text = COMPARISON_HEADER_LINE.sub("", text)
    text = re.sub(r"\bvs\.", "versus", text, flags=re.I)
    text = WORD_WRAP.sub(r"\1 \2", text)
    text = PREFIX_WRAP.sub(r"\1 ", text)
    text = REPLACEMENT_WRAP.sub(r"\1 ", text)
    return RESOLUTION_WRAP.sub(
        lambda match: match.group(1) + " " + re.sub(r"\s+", " ", match.group(2)),
        text,
    )


def state_for_mention(clause, start, end):
    """Classify a rhythm mention's context within one clause.

    Parameters
    ----------
    clause : str
        A clause from the normalized interpretation.
    start, end : int
        Zero-based, end-exclusive character offsets of the matched mention.

    Returns
    -------
    str
        One of historical, context_only, uncertain, negative, or positive.
        Local prefix/suffix checks inspect at most 120 characters on each side.

    Header/history rules take precedence over local uncertainty and negation.
    A resolved or replaced rhythm is negative even if its prior identification
    was uncertain, as in "sinus rhythm has replaced possible atrial flutter".
    Explicit current-rhythm cues take precedence over prior-record attribution.
    An otherwise unqualified mention defaults to positive evidence; classify()
    combines it with the other mentions before assigning a final label.
    """
    left, right = clause[:start][-120:], clause[end:][:120]
    if HISTORICAL_HEADER.search(clause):
        return "historical"
    if CONTEXT_HEADER.search(clause):
        return "context_only"
    if HISTORICAL_CLAUSE_PREFIX.search(
        clause
    ) and not CURRENT_TRANSITION.search(left):
        return "historical"
    if HISTORY_PREFIX.search(left) or PRIOR_SUFFIX.search(right):
        return "historical"
    if RESOLVED_SUFFIX.search(right) or REPLACED_PREFIX.search(left):
        return "negative"
    if UNCERTAIN_PREFIX.search(left) or UNCERTAIN_SUFFIX.search(right):
        return "uncertain"
    if (
        NEGATIVE_PREFIX.search(left)
        or NEGATIVE_SUFFIX.search(right)
        or re.search(r"\bnon[-\s]+$", left, re.I)
        or re.match(
            r"^\s+(?:is\s+)?not\s+(?:present|seen|evident)\b", right, re.I
        )
    ):
        return "negative"
    if CURRENT_SUFFIX.search(right) or QUALIFIED_CURRENT_SUFFIX.search(right):
        return "positive"
    if COMPARISON_PREFIX.search(left):
        return "historical"
    return "positive"


def is_context_only_clause(clause, states):
    """Whether a clause supplies only history, indication, or DX context.

    ``states`` contains the context states of target rhythm mentions in this
    clause. A clause whose target mentions are all historical supplies no current
    rhythm evidence. A non-context interpretation without target mentions, such
    as "Normal ECG", remains usable under the agreed negative-label convention.
    """
    if CONTEXT_HEADER.search(clause) or HISTORICAL_HEADER.search(clause):
        return True
    if HISTORICAL_CLAUSE_PREFIX.search(
        clause
    ) and not CURRENT_TRANSITION.search(clause):
        return True
    return bool(states) and all(state == "historical" for state in states)


def has_alternative_neighbor(clause, start, end, mentions):
    """Whether a neighboring rhythm is linked to this span by or/versus/slash.

    The span may cover a whole AF/AFL phrase. Ignore mentions inside that span,
    and inspect only the nearest non-overlapping mention on either side. This
    preserves uncertainty for "sinus versus AF/AFL" while allowing affirmative
    "AF/AFL" itself to contribute positive evidence to both target labels.
    """
    before = [m for m in mentions if m.end() <= start]
    after = [m for m in mentions if m.start() >= end]
    return bool(
        (before and ALTERNATIVE_LINK.search(clause[before[-1].end() : start]))
        or (after and ALTERNATIVE_LINK.search(clause[end : after[0].start()]))
    )


def classify(text):
    """Extract nullable rhythm labels from one selected interpretation.

    Parameters
    ----------
    text : str or None

    Returns
    -------
    dict
        AF, AFL, SINUS, and AF_OR_AFL as Python bool/None values; a report-level
        reason; and evidence mapping each individual label to mention states.
        Evidence contains states, not source-text spans or patient identifiers.

    Notes
    -------
    - DX/Diagnosis header clauses are ignored.
    - Missing/empty text, a context-only report, or an explicit current-unusable
      rhythm statement yields four unknown labels.
    - Historical unusable-rhythm statements do not override a usable current
      interpretation.
    - Positive/negative contradictions make the affected label unknown; otherwise
      positive evidence wins over uncertain or context-only mentions.
    - Without positive evidence, uncertainty stays unknown.
    - Negative evidence wins over context-only mentions.
    - Historical/absent mentions in a usable interpretation yield false.
    - SINUS is evaluated separately, never inferred from negative AF/AFL.
    """
    if text is None or not text.strip():
        return dict(
            AF=None,
            AFL=None,
            AF_OR_AFL=None,
            SINUS=None,
            reason="missing_interpretation",
            evidence={},
        )
    text = normalize_text(text)
    clauses = CLAUSES.split(text)
    # A signature/footer is not an interpretation. Check again after normalization
    # so empty or separator-only residual text does not become negative evidence.
    if not any(clause.strip() for clause in clauses):
        return dict(
            AF=None,
            AFL=None,
            AF_OR_AFL=None,
            SINUS=None,
            reason="empty_interpretation_after_normalization",
            evidence={},
        )
    # An explicitly undetermined current rhythm cannot supply negative labels.
    # Reuse mention-context checks so a previous ECG's unusable rhythm is ignored.
    for clause in clauses:
        unusable = CURRENT_UNUSABLE.search(clause)
        if unusable is None:
            continue
        state = state_for_mention(clause, unusable.start(), unusable.end())
        if state in ("positive", "uncertain"):
            return dict(
                AF=None,
                AFL=None,
                AF_OR_AFL=None,
                SINUS=None,
                reason="unusable_current_rhythm_interpretation",
                evidence={},
            )
    evidence = {key: [] for key in LEXICONS}
    has_current_interpretation = False
    for clause in clauses:
        if not clause.strip():
            continue
        if CONTEXT_HEADER.search(clause):
            continue
        clause_states = []
        combined = list(COMBINED_AF_AFL.finditer(clause))
        mentions = sorted(
            list(ANY_RHYTHM.finditer(clause))
            + list(OTHER_RHYTHM.finditer(clause)),
            key=lambda m: m.start(),
        )
        for key, pattern in LEXICONS.items():
            for match in pattern.finditer(clause):
                if key in ("AF", "AFL") and any(
                    c.start() <= match.start() < c.end() for c in combined
                ):
                    continue
                state = state_for_mention(clause, match.start(), match.end())
                if state == "positive" and has_alternative_neighbor(
                    clause, match.start(), match.end(), mentions
                ):
                    state = "uncertain"
                evidence[key].append(state)
                clause_states.append(state)
        for match in combined:
            state = state_for_mention(clause, match.start(), match.end())
            if state == "positive" and has_alternative_neighbor(
                clause, match.start(), match.end(), mentions
            ):
                state = "uncertain"
            evidence["AF"].append(state)
            evidence["AFL"].append(state)
            clause_states.append(state)
        if not is_context_only_clause(clause, clause_states):
            has_current_interpretation = True
    if not has_current_interpretation:
        return dict(
            AF=None,
            AFL=None,
            AF_OR_AFL=None,
            SINUS=None,
            reason="context_only_interpretation",
            evidence=evidence,
        )
    labels = {}
    for key, states in evidence.items():
        if "positive" in states and "negative" in states:
            labels[key] = None
        elif "positive" in states:
            labels[key] = True
        elif "uncertain" in states:
            labels[key] = None
        elif "negative" in states:
            labels[key] = False
        elif "context_only" in states:
            labels[key] = None
        else:
            labels[key] = False
    labels["AF_OR_AFL"] = nullable_or(labels["AF"], labels["AFL"])
    labels["reason"] = (
        "indeterminate"
        if any(labels[k] is None for k in LEXICONS)
        else "determinate"
    )
    labels["evidence"] = evidence
    return labels


def label_row(ecg, identity):
    """Stage-4 adapter; preserve the reviewed single-interpretation rules."""
    row = dict(ecg_key=ecg["ecg_key"], diagnosis_source=None, AF=None, AFL=None,
               AF_OR_AFL=None, SINUS=None, label_extraction_status="skipped")
    if not identity["patient_metadata_eligible"]:
        return row
    text, source = select_interpretation(ecg["diagnosis_md"], ecg["diagnosis_pc"])
    result = classify(text)
    row["diagnosis_source"] = source
    for label in ("AF", "AFL", "AF_OR_AFL", "SINUS"):
        row[label] = result[label]
    if result["reason"] == "missing_interpretation":
        status = "missing_interpretation"
    else:
        status = "partial_ambiguous" if any(row[label] is None for label in ("AF", "AFL", "AF_OR_AFL", "SINUS")) else "successful"
    row["label_extraction_status"] = status
    return row


def run(root, config_path="config.json"):
    from . import common as c
    from collections import Counter
    import pyarrow as pa

    schema = pa.schema([("ecg_key", pa.string()), ("diagnosis_source", pa.string()),
                        *((name, pa.bool_()) for name in ("AF", "AFL", "AF_OR_AFL", "SINUS")),
                        ("label_extraction_status", pa.string())])
    with c.stage_run(root, config_path, 4, [1, 3]) as (config, info):
        if config["label_rule_version"] != RULE_VERSION:
            raise ValueError("configured label rule version differs from code")
        info.update(rule_version=RULE_VERSION, hospitals={})
        for hospital in c.HOSPITALS:
            statuses, sources = Counter(), Counter()
            nulls = {name: Counter() for name in ("AF", "AFL", "AF_OR_AFL", "SINUS")}
            def records():
                for ecg, identity in c.joined_rows(root, hospital, [1, 3], {
                    1: ["ecg_key", "relative_path", "ecg_group", "diagnosis_md", "diagnosis_pc"],
                    3: ["ecg_key", "patient_metadata_eligible"],
                }):
                    try:
                        row = label_row(ecg, identity)
                    except Exception as exc:
                        c.log_error(root, 4, hospital, ecg["relative_path"], ecg["ecg_group"], "label_extraction_failed", exc)
                        row = dict(ecg_key=ecg["ecg_key"], diagnosis_source=None, AF=None, AFL=None,
                                   AF_OR_AFL=None, SINUS=None, label_extraction_status="error")
                    status = row["label_extraction_status"]
                    statuses[status] += 1
                    sources[str(row["diagnosis_source"])] += 1
                    for label in nulls:
                        if row[label] is None:
                            nulls[label][status] += 1
                    yield row
            count = c.write_rows(c.path(root, 4, hospital), schema, records())
            evaluated = statuses["successful"] + statuses["partial_ambiguous"]
            info["hospitals"][hospital] = dict(rows=count, statuses=dict(statuses), diagnosis_sources=dict(sources),
                nulls={label: {"count": sum(values.values()), "rate": sum(values.values()) / count if count else None,
                               "by_status": {status: values[status] for status in ("missing_interpretation", "skipped", "error", "partial_ambiguous")},
                               "ambiguity_among_evaluated_rate": values["partial_ambiguous"] / evaluated if evaluated else None}
                       for label, values in nulls.items()})


if __name__ == "__main__":
    from . import common as c
    args = c.cli(__doc__)
    run(args.root, args.config)
