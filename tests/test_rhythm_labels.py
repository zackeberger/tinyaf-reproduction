"""Synthetic rhythm-label regression cases from the reviewed candidate.

These contain no patient text and are not an independently adjudicated reference
set or a direct test of every nullable-OR combination.
"""

import pytest

from src.datasets.private.extract_labels import classify


# Expected tuple order: AF, AFL, SINUS.
CASES = [
    (
        "Compared with the previous ECG dated 1/2/2000, "
        "sinus rhythm has replaced AF",
        (False, False, True),
    ),
    (
        "Sinus rhythm with intermittent AF at 80 beats/min",
        (True, False, True),
    ),
    ("No AF or AFL", (False, False, False)),
    ("AF or AFL", (True, True, False)),
    ("History of AF/AFL. Normal sinus rhythm", (False, False, True)),
    ("Sinus tachycardia vs. atrial flutter", (False, None, None)),
    ("Sinus or ectopic atrial rhythm", (False, False, None)),
    ("Sinus versus atrial rhythm", (False, False, None)),
    ("Sinus vs AF", (None, False, None)),
    (
        "History of possible atrial fibrillation. Normal sinus rhythm",
        (False, False, True),
    ),
    (
        "Previous ECG showed possible atrial flutter. Normal sinus rhythm",
        (False, False, True),
    ),
    (
        "Atrial fibrillation. Sinus rhythm has replaced atrial fibrillation",
        (None, False, True),
    ),
    (
        "Sinus rhythm. Atrial fibrillation has replaced sinus rhythm",
        (True, False, None),
    ),
    ("Previous ECG has undetermined rhythm", (None, None, None)),
    (
        "Normal sinus rhythm. Previous ECG has undetermined rhythm",
        (False, False, True),
    ),
    (
        "Current undetermined rhythm precludes rhythm comparison",
        (None, None, None),
    ),
    (None, (None, None, None)),
    ("Confirmed by TEST", (None, None, None)),
    ("  \nConfirmed by TEST", (None, None, None)),
    (";\nConfirmed by TEST", (None, None, None)),
    ("Electronically signed by TEST", (None, None, None)),
    ("Reviewed by TEST", (None, None, None)),
    ("Current undetermined rhythm", (None, None, None)),
    (
        "Current undetermined rhythm. History of AF",
        (None, None, None),
    ),
    ("Undetermined rhythm. History of atrial flutter", (None, None, None)),
    ("Uninterpretable ECG. History of sinus rhythm", (None, None, None)),
    ("Current undetermined rhythm. DX: AF", (None, None, None)),
    ("Undetermined rhythm. No AF", (None, None, None)),
    ("Normal sinus rhythm. Current undetermined rhythm", (None, None, None)),
    (
        "Undetermined rhythm on the previous ECG. Normal sinus rhythm",
        (False, False, True),
    ),
    (
        "Uninterpretable ECG on the previous recording. Atrial flutter",
        (False, True, False),
    ),
    (
        "Compared with the previous tracing, atrial fibrillation has appeared",
        (True, False, False),
    ),
    (
        "Compared with the previous tracing, atrial fibrillation "
        "with rapid ventricular response has appeared",
        (True, False, False),
    ),
    ("DX: AF\nNormal sinus rhythm", (False, False, True)),
    ("DX: AF\nAtrial fibrillation", (True, False, False)),
    ("Indication: AF\nNormal sinus rhythm", (False, False, True)),
    ("Atrial fibrillation or flutter", (True, True, False)),
    (
        "History of atrial fibrillation/flutter. Normal sinus rhythm",
        (False, False, True),
    ),
    (
        "Atrial fibrillation/flutter is no longer present. Normal sinus rhythm",
        (False, False, True),
    ),
    (
        "Sinus tachycardia versus supraventricular tachycardia",
        (False, False, None),
    ),
    ("Sinus brady", (False, False, True)),
    ("Non-sinus rhythm", (False, False, False)),
    ("Sinus rhythm is not present", (False, False, False)),
    ("Atrial\nfibrillation", (True, False, False)),
    ("Sinus\nrhythm", (False, False, True)),
    ("Cannot exclude\natrial fibrillation", (None, False, False)),
    (
        "Normal sinus rhythm has replaced\natrial flutter",
        (False, False, True),
    ),
    ("Normal sinus rhythm", (False, False, True)),
    ("Sinus bradycardia", (False, False, True)),
    (
        "Marked sinus bradycardia with sinus arrhythmia",
        (False, False, True),
    ),
    ("Sinus tachycardia with first degree AV block", (False, False, True)),
    ("Respiratory sinus arrhythmia", (False, False, True)),
    ("NSR with premature atrial complexes", (False, False, True)),
    ("Sinus rhythm with ventricular pacing", (False, False, True)),
    ("Ventricular paced rhythm", (False, False, False)),
    ("Atrial paced rhythm", (False, False, False)),
    ("Sinus arrest", (False, False, False)),
    ("Sick sinus syndrome", (False, False, False)),
    ("Sinus pause", (False, False, False)),
    ("Possible sinus rhythm", (False, False, None)),
    ("Sinus rhythm or ectopic atrial rhythm", (False, False, None)),
    ("Sinus tachycardia versus atrial flutter", (False, None, None)),
    ("No sinus rhythm", (False, False, False)),
    ("History of sinus rhythm", (None, None, None)),
    ("Sinus rhythm on the previous ECG", (None, None, None)),
    ("Atrial fibrillation has replaced sinus rhythm", (True, False, False)),
    ("Sinus rhythm has replaced atrial fibrillation", (False, False, True)),
    ("Sinus rhythm is replaced by atrial flutter", (False, True, False)),
    (
        "Atrial flutter has been replaced by sinus rhythm",
        (False, False, True),
    ),
    (
        "Sinus rhythm. Atrial fibrillation has resolved",
        (False, False, True),
    ),
    ("Cannot exclude atrial fibrillation", (None, False, False)),
    ("Possible atrial flutter", (False, None, False)),
    ("No atrial fibrillation", (False, False, False)),
    ("History of atrial fibrillation. Sinus rhythm", (False, False, True)),
    ("Atrial fibrillation. No atrial fibrillation", (None, False, False)),
    ("Atrial fibrillation. Possible atrial flutter", (True, None, False)),
    ("Atrial fibrillation/flutter", (True, True, False)),
    ("Atrial flutter/fibrillation", (True, True, False)),
    ("AF with rapid ventricular response", (True, False, False)),
    ("A-fib", (True, False, False)),
    ("Atrial fibrilation", (True, False, False)),
    (
        "Atrial flutter. Atrial fibrillation has resolved",
        (False, True, False),
    ),
    (
        "Sinus rhythm with intermittent atrial fibrillation",
        (True, False, True),
    ),
    ("Sinus rhythm. Cannot exclude anterior infarct", (False, False, True)),
    (
        "Sinus rhythm. Possible left atrial enlargement",
        (False, False, True),
    ),
    ("Normal ECG", (False, False, False)),
    ("Undetermined rhythm", (None, None, None)),
    ("Uninterpretable ECG", (None, None, None)),
    ("", (None, None, None)),
    ("Sinus rhythm. Confirmed by TEST", (False, False, True)),
    (
        "Compared with the previous ECG, atrial fibrillation "
        "has replaced sinus rhythm",
        (True, False, False),
    ),
    ("Probable AF", (True, False, False)),
    ("Probably atrial fibrillation", (True, False, False)),
    ("Likely AFL", (False, True, False)),
    ("Likely\natrial flutter", (False, True, False)),
    ("AF is probable", (True, False, False)),
    ("Probable sinus rhythm", (False, False, True)),
    ("Likely sinus bradycardia", (False, False, True)),
    ("No probable AF", (False, False, False)),
    ("Not likely AF", (False, False, False)),
    ("Cannot exclude probable AF", (None, False, False)),
    ("Possible AF", (None, False, False)),
    ("AF. Possible AF", (True, False, False)),
    ("Possible AF. AF", (True, False, False)),
    ("AF. Cannot exclude AF", (True, False, False)),
    ("AF. No AF. Possible AF", (None, False, False)),
    ("AFL. Possible AFL", (False, True, False)),
    ("Sinus rhythm. Possible sinus rhythm", (False, False, True)),
    ("No AF. Possible AF", (None, False, False)),
    ("DX: AF", (None, None, None)),
    ("Diagnosis : atrial fibrillation", (None, None, None)),
    ("DX: hypertension", (None, None, None)),
    ("DX: AF\nNormal ECG", (False, False, False)),
    ("DX: sinus rhythm\nAtrial fibrillation", (True, False, False)),
    ("Diagnosis : atrial fibrillation\nNormal sinus rhythm", (False, False, True)),
    ("DX: AF\nAtrial flutter", (False, True, False)),
    ("DX: Possible AF\nNormal sinus rhythm", (False, False, True)),
    ("History of AF", (None, None, None)),
    ("History of hypertension", (None, None, None)),
    ("Indication: AF", (None, None, None)),
    ("History of AF. Normal ECG", (False, False, False)),
    ("History of probable AF", (None, None, None)),
    ("History of probable AF. Normal sinus rhythm", (False, False, True)),
    ("Previous ECG showed AF. Normal sinus rhythm", (False, False, True)),
    ("Compared with the previous ECG, AF", (True, False, False)),
    ("Compared with the previous ECG, AFL", (False, True, False)),
    ("Compared with the previous ECG, sinus rhythm", (False, False, True)),
    (
        "Compared with the previous ECG which showed AF. Normal sinus rhythm",
        (False, False, True),
    ),
    ("Sinus rhythm. AF", (True, False, True)),
    ("AF versus AFL", (True, True, False)),
    ("AF/AFL", (True, True, False)),
    ("Probable AF/AFL", (True, True, False)),
    ("Possible AF/AFL", (None, None, False)),
    ("AF/AFL cannot be excluded", (None, None, False)),
    ("No AF/AFL", (False, False, False)),
    ("History of AF/AFL", (None, None, None)),
    ("Sinus rhythm versus AF/AFL", (None, None, None)),
    ("AF/AFL versus sinus rhythm", (None, None, None)),
    ("Junctional rhythm versus AF/AFL", (None, None, False)),
    ("AF/AFL versus SVT", (None, None, False)),
]


@pytest.mark.parametrize("text, expected", CASES)
def test_reviewed_rhythm_cases(text, expected):
    """Check the individual labels and reviewed combined-endpoint assertions."""
    actual = classify(text)
    assert tuple(actual[key] for key in ("AF", "AFL", "SINUS")) == expected
    if expected == (None, None, None):
        assert actual["AF_OR_AFL"] is None
    if True in expected[:2]:
        assert actual["AF_OR_AFL"] is True
