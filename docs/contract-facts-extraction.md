# Contract facts: rules-first extraction and deterministic verification

`context_runtime.contracts` reads registered contractual documents and writes the `x-contracts` graph items of
runtime-contracts v0.3.19: instruments, families, parties, provisions, defined terms, slots, assertions with typed values,
changes, effects, conditions, precedence clauses and register listings. Each item is grounded in a verbatim span of the
document version it was read from. It needs the optional `graph` extra.

It does not decide which value is in force: the resolver does, from these items
([contract-resolution.md](contract-resolution.md)). It calls no model.

## Pipeline

| step | module | what it does |
|---|---|---|
| extract | `extract.py` | One document in, its facts out. The extraction is pure, so a cache keyed by content digest serves unchanged documents |
| link | `link.py` | Inside one document set, establishes families and resolves every change to exactly one target, or leaves it unresolved |
| verify | `verify.py` | Re-grounds every span, re-parses every value with the strict `TypedValue` parsers, and re-checks membership and target uniqueness |
| proposals | `proposals.py` | The seam for model-proposed relations: a proposal passes the same verifier and is written disabled |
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
| `proposed` (a model proposal that passed the verifier) | disabled, `model` extractor. It never sets a value in force (decision D-A7 decides whether it ever may) |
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

The following stay unresolved for model-assisted extraction (P5), with deterministic verification of what a model proposes:

* changes named by a synonym ("the recurring service charge" for the Monthly Fee);
* figures in tables without a currency;
* informal references with no title and date ("the agreement signed on 9 March");
* changes with no change wording;
* multipliers ("6 times the Monthly Fee");
* replacement of an exhibit by a newly attached one;
* other languages.

## Measuring

`eval/contract_extraction_eval.py` scores verified links against labelled development sets given on the command line. It can
also answer a workload's queries through that workload's own forward simulation, using only verified items. Every input must
lie under a development root given with `--allow-root`, and every case and document is resolved (links followed) and checked
again. A root may not be the filesystem root, the home directory, or a directory holding a blind, held-out, sealed or reserved
set; a path naming such a set is refused. Every ER-01 family and every case `truth.json` must carry `split: dev`.
