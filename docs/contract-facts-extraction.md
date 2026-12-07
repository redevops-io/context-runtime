# Contract facts: rules-first extraction and deterministic verification

`context_runtime.contracts` reads registered contractual documents and writes the `x-contracts` graph items of
runtime-contracts v0.3.19: instruments, families, parties, provisions, defined terms, slots, assertions with typed values,
changes, effects, conditions, precedence clauses and register listings. Each item is grounded in a verbatim span of the
document version it was read from. It needs the optional `graph` extra.

It does not decide which value is in force: the resolver does, from these items
([contract-resolution.md](contract-resolution.md)). The rules call no model. Model-assisted reading (phase P5, below) is
optional: a local model proposes what the sentences no rule reads do, and only the deterministic verifier decides what a
proposal may affect.

## Pipeline

| step | module | what it does |
|---|---|---|
| extract | `extract.py` | One document in, its facts out. The extraction is pure, so a cache keyed by content digest serves unchanged documents |
| link | `link.py` | Inside one document set, establishes families and resolves every change to exactly one target, or leaves it unresolved |
| verify | `verify.py` | Re-grounds every span, re-parses every value with the strict `TypedValue` parsers, and re-checks membership and target uniqueness |
| proposals | `proposals.py` | Model-proposed relations: the sentences offered to a model, the deterministic verification of each proposal, and what each sentence then does to its family |
| relations | `relations.py` | The P5 proposer: a local model, schema-constrained, cached by content hash, model id and prompt version |
| graph | `graph.py` | Builds the nodes, edges and coverage records. Each one passes `x_contracts.check_node` / `check_edge` |
| index | `index.py` | Writes one registration's scope in one transaction and re-reads changed documents only |

## What is read deterministically

* **Instrument identity**: the title from the heading (otherwise the file name), the signing date, the parties, any contract
  identifier, and whether the instrument was executed. Forms, drafts and unsigned proposals are never executed.
* **Family membership**, only on the instrument's own words: the title **and** date of an instrument of the set, or the
  base's contract identifier. Stated parties must agree with the family's parties, and they tell two same-titled, same-dated
  instruments apart. A register listing corroborates membership and never establishes it (D-A10). Nothing relates documents by
  folder, by shared words or by shared values.

  `LinkPolicy` has three further rules, all **off by default and unsafe for default use**; they exist for measurement:

  | flag | rule | counterexample |
  |---|---|---|
  | `parties` | title with all of the instrument's parties, no date | an amendment of an unregistered 2025 renewal between the same parties under the same title joins the registered 2022 agreement, and its change becomes a change of the wrong contract |
  | `mutual` | title only, and a family member names that title | the base says "set out in the Pricing Schedule"; a "Pricing Schedule" issued under another agreement of the same title joins, and its figures become the family's |
  | `title_only` | title alone | registers and statements of work join (membership precision 0.67 on the ER-01 DEV set) |
* **Provisions, captions and defined terms** come from clause numbering and the caption forms (`3.1 MONTHLY FEE:`,
  `Section 3.2 (Payment Period).`, `"Cure Period" means ...`, `- Seats: ...`).
* **Assertions** come only from the base and from an instrument that says it restates it. A provision states a slot's value
  when it has exactly one typed value and the slot is named by its caption, its defined term or, in the base, the subject of
  its sentence; a restatement may state an existing slot, never create one. A sentence that is history ("previously", "prior
  to", "historic", "initial" or "original" when not part of the slot's own name), a quotation, a remark about another
  contract ("under the Cedar Corp agreement"), a reference or an example states nothing. In an amending instrument (amendment,
  side letter, notice) a plain statement of a family slot's value ("The Monthly Fee is USD 15,000.", "... shall be ...") is
  never read as a change: its provision may be a recital, an example or about another contract. It is kept as an unread
  statement and makes the instrument's coverage `partial`. Only explicit change wording makes a change.
* **Changes**: the forms in `extract.CHANGE_FORMS`. They cover:
  * set by name, by clause number or by defined term;
  * replace an old figure with a new one;
  * relative adjustments;
  * deletion and reinstatement;
  * set by reference (`the same as the Cure Period`);
  * a change of a change (a patch of another instrument's paragraph, by title or by signing date);
  * revocation of an instrument;
  * restatement of an instrument.

  A change that waits for something ("subject to", "if", "unless", "upon", "provided that", "until", "when") is read with its
  condition recorded verbatim (a `x-contracts.condition` node, `core.condition_of` the change), so it can never be read as
  unconditional. A change limited to part of what it changes ("in respect of", "for the period of", "except", "no longer
  applies to/at <a subset>", "excluding", "apart from", "as regards", "with the exception of", "for orders placed by ...") is
  `partial_scope` and unresolved. Deletions get the same anchored tail: after "is deleted", "is removed" or "no longer
  applies" only "in its entirety", a "[Reserved]" marker, "from the Agreement" or an effective date may follow. "Increased by
  5% to USD 14,280" is a set of the stated figure, kept only when the percentage applied to the value in force immediately
  before it (the latest earlier change of the slot, or the value every base and restatement statement agrees on) gives it
  exactly; otherwise, or when no single prior value is established, it is unresolved (`inconsistent_figures`). Effective
  dates are not used for this check; the resolver orders the chain. A value may only be followed by
  nothing, "in the Agreement" or "in the <title>" of the instrument the amender itself names, "respectively", an effective date
  or a condition; any other text after it ("in the Cedar Supply Agreement", "for Site B") leaves the change unread. Two
  provisions of one instrument that give one slot different values are both unresolved (`ambiguous`). Every sentence with change wording that yields no change is kept (`unparsed`, `partial_scope`, ...) and makes
  its document's coverage `partial`.
* **Clause numbers** resolve in the instrument the amender's own words name (its title and date): "Clause 3.1" in an
  amendment of the Amended and Restated Agreement is that agreement's clause 3.1. A clause reference that names an instrument
  ("of the Master Services Agreement", "of the Agreement", "§ 3.1 of ...") resolves in that instrument when it is registered
  and in the family, else it is unresolved, never moved to another instrument. Whichever form names it, an instrument
  restated before the amender was signed makes the number ambiguous. An amender signed before the instrument it names, or before the family's base, changes nothing, whatever form
  names its target.
* **Effects**: on signature, on a date, a number of days after signature or after a named notice, the later of several, until
  a date, and retroactive. **Conditions** are the notices an effect waits for. A notice that is in the family and names the
  instrument satisfies its condition on the date it states.
* **Precedence**: "the later/earlier-signed instrument prevails", and "in the event of conflict between this instrument and X,
  X controls". A clause that says no instrument prevails is not read as precedence.

A target resolves only to exactly one item of the amender's own family. Two clauses of one instrument that share a caption
make a by-name reference ambiguous. A reference by clause number reaches that clause's own slot (`<key> §<clause>`). A
stated old value must equal a value the target states, and an amender signed before its target is refused. Every unresolved
change keeps its reason and its candidates. The candidates are written as `core.unknown` edges.

## Graph states

| state | on the graph |
|---|---|
| `verified_rule` | active, `rule` extractor |
| `verified_model` (a model proposal that passed every check, its target named by the sentence's own words) | disabled, `model` extractor; active only after a named person accepted it under its current binding |
| `proposed` (a model proposal that passed every check, its target named only by the model) | disabled, `model` extractor |
| `refuted` | not written; reported with its reasons |

Coverage is recorded per document version and relation type. It is `partial` when a document was not read in full
(length bounds), or when an instrument other than the base has a sentence that states a typed value or uses structural wording
(inserted, renumbered, moved, superseded, ceases to apply) that no rule reads; a value sentence whose subject can be named is
kept as a statement instead, and the linker counts it only when the subject names a slot of the family.

## Updates, deletions, revocation

The registration's scope content is replaced as a whole on every index run. A changed document is a new instrument version
with new refs, so its old items disappear. A deleted document's items, relations and coverage disappear. Revocation drops the
scope. Each of these changes the scope's `snapshot_id`; an index run over unchanged documents keeps it. Links across
registrations belong to the reader-scope linker ([contract-resolution.md](contract-resolution.md)).

Reading is bounded deterministically: a work budget (rule attempts per document) marks coverage `partial` when exceeded, so
the same text always gives the same facts. A wall-clock watchdog only guards against a stall; when it fires the coverage is
`partial` and the result is never cached.

The replacement is atomic on the Context Runtime DuckDB provider (`replace_scope`: one transaction; deletion tombstones are
kept). On the plain port (the
runtime-contracts SQLite and in-memory providers) the new content is first committed to a staging scope, which catches every
validation and storage failure before the live scope is touched; a later failure writes the previous content back. A process
killed between that drop and that commit leaves the scope empty: incomplete, never stale. A port-level replace would close
that window and needs a runtime-contracts release. The staging scope uses a reserved registration-id suffix that the indexer
refuses for real registrations.

## Known limits

* **Document length.** A document is read up to 400,000 characters (`text.MAX_DOCUMENT_CHARS`); beyond that its coverage is
  always `partial`, so no slot it states is ever complete. That is roughly a base agreement of 130-150 pages.

The rules leave these unread; model-assisted reading (below) reads them when it is enabled:

* changes named by a synonym ("the recurring service charge" for the Monthly Fee);
* changes with no change wording ("Customer shall pay Supplier USD 15,000 each month.");
* figures in tables without a currency;
* informal references with no title and date ("the agreement signed on 9 March");
* multipliers ("6 times the Monthly Fee");
* replacement of an exhibit by a newly attached one;
* other languages.

## Model-assisted reading (P5)

The proposer calls only the approved local endpoint (an `HttpTransport` over an `ApprovedEndpoint`) or replays recorded answers (`offline_transport`); any other transport makes it unavailable. Tests pass `test_transport=True` for scripted transports.

`relations.LocalModelProposer` reads, at index time, the value sentences no rule read: a sentence of an established member
other than the base that states a typed value without change wording, or whose subject cannot be told. Each document's
sentences go to the model in one request together with the family's slots (an opaque id, the label, and the sentence that
states each slot). The model answers, per sentence, the slot it sets (or `none`), the operation (`set`, `relative`, `delete`),
the value and any effective date as written, and its confidence. A document with more than
`proposals.MAX_CANDIDATES_PER_DOCUMENT` such sentences offers none of them, and its family stays incomplete (`truncated`).

* **One approved endpoint.** The proposer calls only an `ApprovedEndpoint` from the deployment's approved-endpoint file: the
  exact base URL, the addresses its host must resolve to (pinned, all loopback, private or link-local), the served model name,
  the model identity `/models` must report, and the deployed artifact's digest. Every connection resolves the host again and
  connects only to a pinned address; proxies are never used (`ProxyHandler({})`) and redirects are refused. Alternative
  numeric host forms (`134744072`, `0x08080808`, `010.0.0.1`, `10.1`) are refused, and so are the shared gateway's
  cloud-fallback ports (8010, 8011). There is no fallback to any other model.
* **Identity.** At start the proposer confirms the model root with `/models` and reads the served revision (the server's
  `system_fingerprint`); an answer from another revision is refused. With no artifact digest it gives no answers.
* **Document text is data.** Sentences travel as JSON strings inside a data block (markup characters escaped). The answer is
  constrained by a JSON schema whose sentence and slot ids are enums of the offered ids, and is parsed strictly.
* **Deterministic.** Temperature 0, a fixed seed and no thinking. Answers are cached by the document's content hash, the model
  root, artifact digest and revision, the inference configuration, the prompt version, the verifier version and the exact
  request. A failed call is never cached.

Every proposal is rebuilt from the text and verified (`proposals.admit`): the span is exactly the offered sentence; the value
the model copied occurs in it and is exactly one whole value of the sentence, read again by the strict parsers; the document is
an executed, established member of the family and not its base, signed neither before the base nor before the instrument it
names; the slot exists, is not ambiguous, and states values of the proposed value's kind; the sentence states its own current
value (no history, quotation, reference, example or draft marker); a relative change has its direction and a deletion its words
of ending in the sentence; an effective date is exactly a whole date of the sentence and not before the base; and no two
proposals for one sentence disagree, whatever their state.

**Target identity.** The model's word alone never establishes which slot a sentence means. A proposal that passes is
`verified_model` only when the sentence's own words name the slot: the whole label or defined term of exactly one slot (singular
or plural; the longest label wins over a label it contains), with no words limiting its scope, or a reference to the one base
clause that states it. Otherwise it stays `proposed`. The only figure of a sentence, or a slot that shares a word with it, is no
evidence.

**A model's answer never clears a slot by itself** (`proposals.classify`; the resolver applies it per slot). "Could change"
means the slot the sentence's subject names, and every slot whose stated values share a value kind with the sentence; a
percentage with words of direction could change any slot.

| answer | effect |
|---|---|
| `verified_model` proposal | its slot is `unresolved`, with the proposed value as a labelled candidate, until a person accepts it ([contract-resolution.md](contract-resolution.md)); other slots are unaffected |
| `proposed` proposal (the model's word alone names the slot) | its slot is `unresolved` with the candidate; every other slot the sentence could change is `incomplete` |
| `none` | every slot the sentence could change is `incomplete` (`model_negative`), until a person confirms that the sentence changes none of the terms |
| a refuted proposal, an answer outside the schema, a value not written in the sentence, a low-confidence answer, conflicting proposals, a document that addresses a reader or a model | every slot the sentence could change is `incomplete` |
| a sentence naming several slots by their labels | the named slots that were not proposed are `incomplete` |
| a sentence whose value kinds no slot states | nothing, deterministically |
| unavailable (no answer, a timeout, another model or revision) | the rules' reading stands for that document; its facts' analysis says `model_unavailable` and their gaps carry the disclosed limit |

**Network egress.** The client refuses every destination but the approved endpoint's pinned addresses; that is enforced in the
process. Where the deployment can enforce more, it should: on Kubernetes, a NetworkPolicy that lets the process holding the
documents reach only the inference service's port and DNS (applied by the deployment's own manifests). A desktop install cannot
restrict its own egress at the network level; there the in-process pinning, the refusal of proxies and redirects, and the
approved-endpoint file are the controls, and an operating-system firewall rule is the user's to add.

No model item is active by itself (`context_runtime.activation`): on the graph it is written DISABLED, and only a named person's
acceptance under the item's current binding activates it. Sentence outcomes are cached by the content hashes of the family's
documents, the reading (with the model id, revision and prompt version) and the verifier, extractor and linker versions: a
changed document or a changed version verifies again.

## Measuring

`eval/contract_extraction_eval.py` scores verified links against labelled development sets given on the command line. It can
also answer a workload's queries through that workload's own forward simulation, using only verified items. Every input must
lie under a development root given with `--allow-root`, and every case and document is resolved (links followed) and checked
again. A root may not be the filesystem root, the home directory, or a directory holding a blind, held-out, sealed or reserved
set; a path naming such a set is refused. Every ER-01 family and every case `truth.json` must carry `split: dev`.

`eval/contract_relations_eval.py` measures model-assisted reading: the R2-B1 review cases (a paraphrased Monthly Fee change
must give the new value through a verified change or a withheld status, never the old value in force) and generated families
whose amendment sets are reworded without change wording and carry decoy sentences, compared with the reference solver.
`eval/contract_extraction_eval.py --resolver` takes the same options. Both run in four modes (`--p5`, see `eval/contract_p5.py`):
`off` (rules only), `model` (the live local model through an approved endpoint: the separate live qualification gate),
`recorded` (sanitised recorded answers, no model call: `tests/fixtures/contract_relations_recorded.json.gz` for the generated
families and the R2-B1 cases, `eval/recorded/p5_er01_dev.json.gz` for the ER-01 development files) and `unavailable`. They
report correctness, coverage (complete analyses), abstention, the human-confirmation burden and indexing performance
separately.
