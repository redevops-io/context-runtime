# Release 0.6.0

Contract facts, dependency closure and opt-in graph planning on [0.5.2](release-0.5.2.md). The full list is in
[CHANGELOG.md](../CHANGELOG.md).

## Contract facts (`context_runtime.contracts`, `graph` extra)

- **Extraction and verification** ([contract-facts-extraction.md](contract-facts-extraction.md)). Registered contractual
  documents are read, by rules only, into the runtime-contracts v0.3.19 `x-contracts` graph items. Every item is grounded in
  a verbatim span and re-checked by a deterministic verifier. `ContractIndexer` writes one registration's scope as a whole.
- **Resolution** ([contract-resolution.md](contract-resolution.md)). `resolve_context` decides, for the slots a question or
  its passages touch, which value is in force as of a date. It returns the runtime-contracts `ResolvedContext` that every
  answer-producing consumer renders from. `ReaderScopeResolver` binds each answer to one snapshot of one reader's
  registrations.
- **Disclosed limit.** An amending document that states a new value in other words, without change wording, may not be
  recognised as a change. Every in-force fact of an amended contract carries `UNRECOGNISED_WORDING`, and a consumer must
  show it with the value.

## Dependency closure (`context_runtime.context_planning`)

`verify_dependencies` reports every kept item whose dependency is not kept whole
([dependency-closure.md](dependency-closure.md)). It needs no optional extra.

## Upgrading from 0.5.2

- The `graph` extra pins runtime-contracts v0.3.19. The DuckDB graph provider stores `Node.value`.
- Behaviour changes from the earlier unreleased work: the estimator evaluates the analytical representation before the
  bucket; a graph-family method with nothing bound fails (`UnboundRepresentationError`) or abstains instead of falling
  through to BM25; plan-cache keys use schema `v3-graph`, so persisted plans of the earlier schema are planned again once.

**Not established:** the extractor's recall on real contracts (no labelled real-contract set has been measured), and
recognition of changes worded without change wording (the disclosed limit above).

## Verification

The full test suite passes locally on Python 3.12 with the `dev`, `test`, `control-plane` and `duckdb` extras and
runtime-contracts v0.3.19, and in CI on the release pull request.
