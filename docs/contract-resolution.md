# Contract facts: resolution and the resolved context

`context_runtime.contracts` resolves contract facts: for each slot (a defined term or captioned fact of one contract family) it
decides which value is in force as of a date, from the verified statements and changes the extractor wrote
([contract-facts-extraction.md](contract-facts-extraction.md)). Its output is the runtime-contracts v0.3.19 `ResolvedContext`,
the one contract every answer-producing consumer renders from. It calls no model; model-assisted reading happens when a reader scope is linked, never per question.

## Pipeline

| step | when | module | what it does |
|---|---|---|---|
| `link_scope(reader_scope, registrations)` | a registration is added, re-indexed, revoked, or the reader's authorised set changes | `scope.py` | Links the reader's registrations together and indexes every slot's events, doubts, precedence clauses and coverage |
| `resolve_context(question_or_slots, reader_scope, as_of, snapshot, passages)` | per question | `context.py` | Resolves only the slots the question names or the passages' lines state or change, and returns a `ResolvedContext` |
| `resolve_events(events, rules, as_of)` | per touched slot | `resolve.py` | The status and value of one slot as of one date |
| `ReaderScopeResolver` | per question | `context.py` | Keeps one reader scope's snapshot current and binds each answer to one snapshot |

A registration enters as `RegistrationFacts`: its graph scope, that scope's snapshot id, and the extraction of each document
version. `ContractIndexer.registration(provider, scope)` gives it while the provider's scope holds exactly the indexer's last
commit, and reports it unavailable otherwise (see Coverage). Nothing is extracted or read again.

## Reader scopes (decisions D-A9, D-A10)

A reader scope is the set of registrations one reader (a person, or an agent) may read. The linker links the union of those
registrations only, so:

* an amendment registered in one folder changes a contract registered in another only for a reader of both folders; each
  chain step names the scopes it spans;
* a registration the reader may not read adds, changes and withholds nothing, and no evidence, basis, gap or detail names it;
* membership rests on the instrument's own words (title and date of the base, or its contract id); a register listing only
  corroborates. An instrument joined only by a measurement-only `LinkPolicy` rule never sets a value: its changes make the slots
  they name `unresolved`.

The output for a reader scope equals the output of the same system indexed with only that scope's registrations.

## Resolution rules

The semantics are those of the ER-01 amendment workload (rules R1-R10), under the runtime-contracts chain rules where the two
differ.

| rule | behaviour |
|---|---|
| time (R1) | An event applies when its effective date is known and on or before `as_of`. The effective date is the instrument's own (on signature, a date, N days after signature, N days after a notice a family document states was given, the later of several, retroactive), else its signing date. An event effective after `as_of` is listed as `scheduled` and never applied |
| conditions (R1) | A change that waits for a condition no family document states as met, or that has no date at all, makes the slot `conditional` from the earliest date it could take effect, with both values as candidates. A satisfaction statement with a date makes it apply from the date it gives |
| order (owner decision S1; R3, R10) | The later-signed change supersedes the earlier-signed one; each applies from its own effective date, so a retroactive change applies from the date it names. Two changes of one slot from different instruments that take effect on the same day are ordered only by a verified precedence clause in force on `as_of` ("the later-signed instrument prevails", "the earlier …", or a ranked clause naming both instruments); without one, unless the two commute (equal sets, two deletions), the slot is `conflicted`. When the answer is for a date before the controlling document was signed, the fact's basis says it was set retroactively, by which document and when; `resolve_context(..., known_on=D)` answers from the documents signed by `D` instead |
| relative (R4) | A relative change applies to the value in force; with none in force the slot is `unresolved` |
| restatement (R5) | A verified "restates and supersedes" ends every slot of the family at the restatement's effective date; what the restatement states again applies from then on, and a slot it does not state again is `not_stated` (never in force from the base again). A restatement that repeats an old value therefore wins only if it supersedes after the change it repeats over |
| deletion (R6) | A deletion makes the slot `deleted` (value `none`); a later set reinstates it |
| patch, revocation (R7) | A patch replaces the changed change's value from the patch's effective date; a void patch removes it. A revocation voids every change of the revoked instrument, including its own revocations: a revocation of a revocation reinstates, to any depth. A cycle of revocations is `unresolved` |
| sunset (R8) | An instrument that ceases to apply on a date stops applying then; the value in force without it applies again |
| reference (R9) | A set-by-reference takes the referenced slot's value as of `as_of`, when that value is stated (not computed or deleted) |

Shapes the contract cannot check are `unresolved`, never answered: a relative change between a change and a later patch of it,
a patch dated on or before what it changes, a reference to a computed or deleted value.

## Unresolved and unread items

Nothing that may change a slot is ignored.

* A change the linker could not resolve, or that the verifier refuted, makes its candidate slots `unresolved` from the date it
  could apply. A change whose stated old value does not match its target also makes every slot of the family that stated that
  old value `unresolved` (the old value names the slot meant). When its candidates are not known (no candidate, an instrument or clause that states no slot, a target of
  another kind), it makes **every slot of the family** `unresolved`, with one narrowing: a change that states a new value (a
  set, a patch) can change only a slot whose stated values are of the same kind (money, duration, percent, count, date), so a
  slot whose every stated value is of another kind is left alone. Slots with no typed value, or that once stated "none", are
  always included, and so is every slot for a change without a new value (a relative change, a deletion, a revocation).
* An instrument that names a family instrument by title only, with no date or parties that contradict it, and whose membership
  cannot be established, makes the slots its changes name `unresolved`, and only when it is registered in the base's own folder
  (owner decision S2). Title-only documents in other folders are ignored; references by title and date or by contract id link
  across every folder the reader may read. One that names another date or other parties is another contract and has no effect.
* A change whose new value is of another kind than every original statement of its slot (a duration for a money slot) cannot
  be a change of that slot: the slot is `unresolved`.
* A model proposal that passed the verifier makes the slot it names `unresolved` (`proposed_only`), with the proposed value as a
  labelled candidate. It sets a value only after a named person accepted it (below). With model-assisted reading (P5,
  [contract-facts-extraction.md](contract-facts-extraction.md#model-assisted-reading-p5)) a value sentence no rule read makes
  only the slots it could change `incomplete`, instead of the whole family.

## Person confirmation (decision D-A7, "allow, after a person confirms")

A model proposal never sets a figure in force by itself. `confirm.pending(snapshot)` lists what a person may confirm, each as a
`confirm.Shown` record of exactly what the person is shown: the sentence span and its text, the document's content hash, the
slot, the operation and value, the model id, revision, artifact and prompt version, the verifier version, and the content hash
of every document of the family. `confirm.decide(store, shown, person, "accept" | "reject")` records the named person's
decision with the time (append-only, `JsonlConfirmationStore`, written under the platform's cross-process lock). A decision
takes effect only when it is signed by the approvals layer and the store's `verify_record` callback verifies it
(`ConfirmationStore.applies`): a store without the callback applies nothing, and an `unsigned:` record is never applied. Two things can be confirmed: a `verified_model` set or delete
(its slot named by the sentence's own words), and a model's "no change" reading of a sentence (which then stops withholding
the slots it could change).

`link_scope(..., confirmations=store)` applies an acceptance only while its binding (a digest of everything shown) is current:
a change of any family document, of the verifier version, of the model, its revision or artifact, or of the prompt voids it, and
the slot is withheld again with its candidate. An accepted change is an event of its slot like any other: its evidence keeps
the `model` extractor, is `verified_human`, and carries the runtime-contracts `HumanConfirmation` record; effective dates,
conditions, conflicts, precedence and the reader scope apply to it unchanged. A rejection keeps the slot withheld and says so.
`ReaderScopeResolver` relinks when the store records a decision.

A registration's graph writes the confirming person's edge only for an acceptance that applies now: the reading's latest decision
is that acceptance, it was given under the current verifier, and every family document its binding names is the current
version. A rejection of the same reading, a changed document or a new verifier leaves the edge inactive; the graph decides
this again on every build, so after every decision and every document change. A DuckDB store refuses to write an active model
edge, and refuses to activate one on review.

Activation is decided in one place, `context_runtime.activation`: graph writing, traversal (the DuckDB provider), dependency
closure, effective-state resolution and rendering all call it, and `tests/test_activation_guard.py` fails if a graph module
reads or writes activation another way. An unconfirmed model item is inactive everywhere.

## Analysis completeness

Every fact carries `analysis` (runtime-contracts `FactAnalysis`): one `DocumentAnalysis` per document of its family, scoped to
this slot, with the reasons it was analysed in part and the number of sentences that could change the slot and are unresolved
or wait for a person. The context carries the same per document for the families it touches. Reasons: `truncated` (a length,
count or work bound, or value sentences never offered to the model), `timeout`, `not_processed` (an unavailable registration),
`unread_candidates`, `model_negative` (only the model's "none" says a sentence leaves the slot alone), `unconfirmed` (a model
proposal or "none" waiting for a person, counted once it could apply), `model_unavailable` and `model_not_used`. A value is
shown only on a complete analysis (every reason withholds); the runtime-contracts constructor enforces it.

The analysis instant (`analysed_at`) is never read from the wall clock: it is the clock passed to `link_scope(..., clock=...)`,
else the latest decision recorded in the confirmation store, else a fixed epoch. Resolution depends only on `as_of`, the
snapshot and the recorded decisions.

## Coverage

A slot is `incomplete` (its lines are withheld) when any instrument of its family was read in part, or, with model-assisted
reading, when a value sentence of an amending member that could change that slot was neither proposed for a slot nor cleared as
a decoy (its completeness then records that member as partial for this slot only). Read in part means: a document longer than
the extractor's bound, a work budget exceeded, a sentence with change wording no rule reads, or a value an amending
instrument states without change wording. In an instrument other than the base, every sentence that states a typed value or
uses structural wording (inserted, added, a new Section, renumbered, "Section 3 becomes …", moved, superseded, ceases to apply)
and that no rule reads counts too, with one
exception: a value sentence whose subject the extractor can name ("The professional services Day Rate is USD 1,200") is kept
as a statement of that subject, and counts only when the subject is, or names, a slot of the family. In a restatement every
such value sentence counts (a table row or an unnumbered sentence restating a figure). This holds whatever the partial instrument's effective date, because an unread
sentence can carry its own date. A registration of the reader scope whose facts are not available (not indexed yet, emptied by
a failed re-index, a restart) makes every slot of the reader scope `incomplete`. Neither is ever read as "no amendments".

## What no rule read never counts as nothing

`contracts/unread.py` holds two rules that the scope builder and the source verifier both apply. Neither is a vocabulary of
verbs: a reference is enough, and both only withhold.

* **Unread references.** A sentence of a family document that no rule read keeps the family's slots incomplete when it refers to
  a family instrument: a member's title, a kind word or its plural ("the Variation", "all prior Amendments"), a self-word ("this
  Amendment"), or a numbered paragraph, clause, section or article. All slots are kept incomplete. A sentence that only names a
  slot's term or label keeps that slot incomplete. A base reference read outside the document's opening does not make its sentence
  read. In the base agreement, its own "this Agreement" and clause numbers do not count: a base sentence counts when it names
  another family instrument, or names a slot's term together with change or lifecycle wording. A few non-operative drafting forms
  (the saving clause, counterparts, governing law, the defined-terms clause) state nothing.
* **Unknown members.** A document of the reader scope that is not a member but could belong to the family keeps it incomplete:
  the slots it names, or every slot. It could belong when it has the same parties, names the base agreement by title, initials or
  date, cites one of the base's numbered clauses, or names a slot's term. A document is left out only when it is provably about
  another agreement: other parties, and no reference to the family's terms or base. Its own heading is not a reference.

## Lifecycle: revocation, expiry, withdrawal

A revocation, an expiry or a void patch is applied only when its controlling sentence matches one of the runtime-contracts
`LIFECYCLE_TEMPLATES` in full ("Amendment No. 1 dated 2023-01-01 is revoked.", "This Amendment ceases to apply on 2024-02-01.",
"Paragraph 1 of Amendment No. 1 is withdrawn and of no effect."). An expiry's evidence is its whole sentence. The fact also
carries the heading of every instrument a revocation or withdrawal names, which is what the contract resolves the title against.
Any other lifecycle wording about a family instrument leaves the slot unresolved.

## The source verifier

`resolution_response` checks every answer against the stored documents before it is returned
(`source_verify.verify_response_against_sources`), and a consumer or a conformance runner can run it again:

* each evidence item's document, hash, offsets and value are read from the source;
* the verifier receives every stored document of the reader scope, not only the producer's family;
* each presenting fact is resolved again from the stored documents by the deterministic rules (extractor, linker, resolver;
  no model, no confirmation; the unread-reference and unknown-member rules included). A different status or figure drops the
  fact. This covers a swapped value, a moved effective date, a relabelled controlling change and a revocation target. In a fact
  that relies on a person's confirmation, only the confirmed relationship is exempt: every rule-read change of its chain must be
  one the documents' rules give, and a fact whose rule part cannot be re-derived is withheld;
* the fact's own decision must depend on every document of its family, as re-derived from the source;
* each lifecycle step is read again with the same templates, and its title is resolved against the stored documents' own
  headings;
* for every fact, a stored document the fact's decision leaves out withholds the fact if one of its acting lifecycle sentences
  targets an instrument the fact relies on, or if it could belong to the agreement (the unknown-member rule above);
* precedence wording that is negated, excepted, scoped, time-limited or names more than one order is ambiguous: the extractor
  does not read it, and the verifier refuses a clause with such words. A heading that states two signing dates gives no
  signing date and marks its document partial.

## The resolved context

Each `ResolvedFact` carries the slot, `as_of`, the status, the value (only `in_force` and `deleted`), every statement and
change of the slot as labelled evidence with its provenance (scope, source, version, content hash, verbatim span, extractor,
verification state), the chain in the order it applies, the basis (later effective, precedence clause naming the clause,
relative change, patch, deletion, reference, sole statement), the candidates of a withheld fact, the uncertainty, the gaps, the
family's coverage, the snapshot id and the reader scope. Every fact passes the runtime-contracts constructor checks; a
resolution those checks refuse is withheld as `unresolved` and counted in `context.DIAGNOSTICS`, never weakened.

Every statement of a slot (base clause, definition, restatement) is evidence of that slot's fact, so every quoted line that
states it carries the slot's status for it, wherever it is written. Line annotations are given for the passages passed in;
`ResolvedContext.withheld_lines()` lists the lines of `incomplete` slots, which a consumer must not show.

## Snapshot binding

A scope snapshot's id names the reader scope, the snapshot id of every member registration and the resolver version. Every
decision's inputs name the linker and resolver versions (`LINKER_VERSION+RESOLVER_VERSION`): `RESOLVER_VERSION` is pinned to a
hash of the resolver's own modules and the runtime-contracts rules it builds facts with
(`tests/test_contracts_versions.py`), so a resolution made under other rules never matches.
`ReaderScopeResolver.context` resolves on the current snapshot and checks the members did not move; if one did, it resolves
once more on the new snapshot, and a second move raises `SnapshotChanged`. An answer never mixes snapshots.

Given the reader scope as a callable, `ReaderScopeResolver` reads it again for every answer (decision S5): a registration the
reader lost access to is dropped from the next answer, and only registrations inside the current reader scope are linked.

## Cost

Question-time work is a lookup in the scope's label index (the question's words) and span index (the passages), then one
resolution per touched slot over that slot's events only. Measured on synthetic families (six slots, one 2,000-character
passage): median 0.83 ms and 95th percentile 1.1 ms at 2,207 units, and the same at 60,121 units. Linking a 60,121-unit
reader scope takes about 10 s and happens only when the scope changes.

## Testing

* `tests/test_contracts_resolver_invariants.py`: invariants I1-I18, one named test each, over seeded synthetic families
  (`tests/contracts_families.py`).
* I6 is a differential test against `tests/er01_reference_solver.py`, a test-only port of the ER-01 reference solver (a
  backward scan; the resolver folds forward). It runs on structured families and end to end from rendered documents,
  `CONTRACT_RESOLVER_FAMILIES` families each (default 2,000; 20,000 in the nightly run). Agreement is exact except four
  documented cases, each counted and bounded by the test:

  | case | resolver | reference solver |
  |---|---|---|
  | a change whose condition is unknown and could already apply | `conditional` | places it at its earliest date, so a later change wins |
  | a relative change between a change and its later patch | `unresolved` | replaces the patched value retroactively under the relative |
  | a patch that takes effect on or before what it changes | `unresolved` | applies it |
  | a relative change and another change signed in one order and effective in the other | `unresolved` | applies them in signing order |
  | a same-day conflict that a later patch voids or makes equal | answers | keeps its static conflict flag |
  | (text only) a renumbering, or a restatement value no rule reads | `incomplete` | answers |

  Over 20,000 structured families (600,498 queries) the resolver agrees on 98.68%, withholds by design on 1.32%, answers by
  design on 0.003%, and never gives a value the solver does not.

  The port is extended for the owner decisions and shapes ER-01 does not generate: later-signed wins across days, revocation
  chains, and restatements that end what they do not state again. The generator adds revocation chains, renumberings, unread
  restatement values, restatements that omit a term, and retroactive changes.
* `eval/contract_extraction_eval.py --resolver` answers the ER-01 development queries through `resolve_context` and scores
  them against the workload's own answers; `--oracle gold.py` runs the workload's forward simulation over the verified items.

## Known limits

**Differently worded amendments (owner decision 2026-12-06, "disclose now, P5 must close").** Without model-assisted reading, an
amending document that states a new value for a term in other words and without change wording ("The recurring monthly charge is
USD 15,000.", "Customer shall pay Supplier USD 15,000 each month.") is not recognised as changing that term, so the earlier value
can be shown in force. A value sentence whose subject names a slot of the family, also in the plural ("The Monthly Fees are …"),
makes the family `incomplete`. Every `in_force` or `deleted` fact of a family with an instrument besides its base that was not
read with model assistance therefore carries the disclosed limit, in its `gaps` and in the detail of its first basis:
"disclosed limit: an amending document of this contract that words this term differently (a synonym or paraphrase, with no
change wording) may not be recognised" (`context.UNRECOGNISED_WORDING`). A consumer must show it with the value.

With model-assisted reading every such sentence is offered to the local model, and the family's facts no longer carry the limit:
a paraphrased change makes its slot `unresolved` with the new value as a candidate, and every other sentence that could change a
slot keeps it `incomplete` until a person confirms the model's reading. The old value is never shown in force, whatever the model
answers; the cost is withheld answers, measured as the abstention rate and the human-confirmation burden. When the model is
unavailable for a document, that document is read by the rules only and the facts carry the limit and
`context.PROPOSALS_UNAVAILABLE`.

The resolver can only resolve what the extractor verified. Changes the extractor does not read stay invisible unless their
sentence has change wording (then the instrument is partial and its family `incomplete`); see the extractor's known limits.
Notices and precedence letters that name the base without its date do not join the family under the default link policy, so a
condition they satisfy stays `conditional` and a same-day conflict they would order stays `conflicted`.
