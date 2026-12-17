"""Domain priming for Whisper.

Whisper's `initial_prompt` is fed to the decoder as if it were the preceding transcript. A short
passage written in clinical-dictation style, dense with medical vocabulary, biases the decoder
towards correct spellings of drug names / anatomy / abbreviations and towards keeping the
dictation's own phrasing. It does NOT edit the output afterwards, so the transcript stays verbatim.

The list is deliberately *generic* (not tuned to the sample file) so we are not overfitting to
the test audio. Whisper only uses the last ~224 tokens of the prompt, so keep it compact.
"""

MEDICAL_PROMPT = (
    "Clinical dictation. The patient is a 58-year-old female with a history of hypertension, "
    "hyperlipidemia, type 2 diabetes mellitus, COPD, and atrial fibrillation on apixaban. "
    "Medications include metformin, lisinopril, atorvastatin, metoprolol, amlodipine, "
    "levothyroxine, gabapentin, ibuprofen, acetaminophen, and albuterol. "
    "Vitals: blood pressure 142/88, heart rate 96, respiratory rate 18, SpO2 97% on room air, "
    "temperature 98.6. HEENT normocephalic, atraumatic. Lungs with bibasilar crackles. "
    "Abdomen soft, nontender, nondistended. No edema. Labs: CBC, BMP, hemoglobin A1c, troponin, "
    "TSH. EKG shows normal sinus rhythm. Assessment and plan: dyspnea, rule out pneumonia; "
    "obtain chest x-ray, CT, MRI; follow up in two weeks."
)
