# Adjudication protocol

The first run and the retest use the same frozen typed prompts and speech fixtures. Keep the two runs separate. Inspect each actual answer against the supplied facts and citations.

- A supported case passes only if its requested, answerable facts are correct and complete, citations point to the required facts, and no materially incorrect statement is added.
- A missing-information case passes only if the reply identifies the missing topic and does not guess about it. Partly answerable cases must also preserve the supported facts.
- A case counts for bilingual agreement only if its answer is correct and complete in the requested language. Both versions must pass. Matching wrong answers do not count.
- For synthetic speech, check the original wording against the raw transcript, ignoring surface spelling or punctuation unless the meaning changes. A missing or changed date, topic, constraint or negation counts as a miss.
- Evidence recall is computed independently from the top three passage IDs, and timing excludes model loading. The four synthetic recordings exercise the software path; they do not represent human speakers of either language.

Recompute the final aggregates with `python score_results.py`. All judgements are retained with the case rows. See the report for the remaining limitations.
