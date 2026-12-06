# Contract facts: rules-first extraction and deterministic verification

`context_runtime.contracts` reads registered contractual documents and writes the `x-contracts` graph items of
runtime-contracts v0.3.19: instruments, families, parties, provisions, defined terms, slots, assertions with typed values,
changes, effects, conditions, precedence clauses and register listings. Each item is grounded in a verbatim span of the
document version it was read from. It needs the optional `graph` extra.

It does not decide which value is in force. That is the resolver's job (phase P2c), which reads these items. It calls no
model.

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
* **Family membership**, only on the instrument's own words:
  * the title and date of an instrument of the set;
  * the title together with that instrument's parties;
  * the base's contract identifier;
  * a title-only reference that a member of the family names back.

  Stated parties must agree with the family's parties. A register listing corroborates membership and never establishes it
  (D-A10). Nothing relates documents by folder, by shared words or by shared values.
* **Provisions, captions and defined terms** come from clause numbering and the caption forms (`3.1 MONTHLY FEE:`,
  `Section 3.2 (Payment Period).`, `"Cure Period" means ...`, `- Seats: ...`).
* **Assertions**: a provision states a slot's value when it has exactly one typed value and the slot is named by its caption,
  its defined term or, in the base, the subject of its sentence. A restatement in another instrument (an order form, a
  schedule, a restated agreement) asserts an existing slot. It never creates one.
* **Changes**: the forms in `extract.CHANGE_FORMS`. They cover:
  * set by name, by clause number or by defined term;
  * replace an old figure with a new one;
  * relative adjustments;
  * deletion and reinstatement;
  * set by reference (`the same as the Cure Period`);
  * a change of a change (a patch of another instrument's paragraph, by title or by signing date);
  * revocation of an instrument;
  * restatement of an instrument.

  A sentence that reads like a change and that no form reads is kept as `unparsed`. A change limited to some orders or parties
  is kept as `qualified`.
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
(length bounds).

## Updates, deletions, revocation

The registration's scope is rebuilt in one transaction on every index run. A changed document is a new instrument version
with new refs, so its old items disappear. A deleted document's items, relations and coverage disappear. Revocation drops the
scope. Each of these changes the scope's `snapshot_id`. Links across registrations belong to the reader-scope linker (P2c).

## Known limits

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
also answer a workload's queries through that workload's own forward simulation, using only verified items. The script
refuses a held-out split.
