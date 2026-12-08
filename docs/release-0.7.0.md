# Release 0.7.0

Contract answers that are checked before they are returned, on [0.6.0](release-0.6.0.md). The full list is in
[CHANGELOG.md](../CHANGELOG.md).

## Contract resolution (`context_runtime.contracts`, `graph` extra)

- **Decisions per fact.** `resolution_response` returns the runtime-contracts v0.3.20 `aos.resolution-response/v1`
  envelope with one `FactDecision` per fact. A consumer renders figures only through `validate_resolved.present()`.
- **Source verification.** `verify_response_against_sources(response, documents[, locations])` re-derives every presenting
  fact from the stored documents by the rules. A decision must name every document of its family. A figure that cannot be
  re-derived is withheld.
- **Real-document linking.** Amendments, statements of work, exhibits, schedules and notices are linked to their
  agreement from the forms real documents use: headings "… TO <agreement>", recitals with a date, initials, and contract
  ids in words. A reference that does not resolve to exactly one base keeps the document an unknown member, and its
  figures are withheld.
- **Fail closed.** A sentence no rule read that refers to an instrument of the contract withholds the slots it could
  change. So does a document of the reader scope that could belong to the contract but is not a member. A derived figure
  is withheld while an input it names changes, wherever the derivation is stated.
- **Model-assisted reading (opt-in).** A local model may propose slot mappings for value sentences no rule read. A
  proposal sets a value only after a named person's signed, verified confirmation. With no model available, those
  figures are withheld.
- **Deterministic time.** Resolution never reads the wall clock; `link_scope(..., clock=...)` injects one.

## Upgrading from 0.6.0

- The `graph` and `context-state` extras pin runtime-contracts v0.3.20.
- Behaviour change: more figures are withheld than in 0.6.0. Withholding is the intended outcome for unsupported
  structures. A presented figure is one the rules derive as current from the documents.

**Not established:** coverage of contract figures on independently written real-language contracts. On the
independent evaluation set, every question is withheld or correctly abstains, and no figure is wrong.

## Verification

The full test suite passes in CI on ubuntu, windows, macos-15 and macos-26 at the merge of #117. The graph tests ran with
no skips (476 of 476).
