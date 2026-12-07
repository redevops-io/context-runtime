# Contract facts: terms, subjects and the "cannot change slot X" predicate

`context_runtime.contracts.terms` reads, by fixed rules and without a model, the defined terms, clause headings and sentence
subjects of one agreement family. It uses them for one decision: whether an unread value sentence *cannot* change a given slot.
That decision is a second, independent signal next to a model's `none`. A sentence is cleared for slot X only when both hold.
A model's `none` on its own still clears nothing, as before ([contract-resolution.md](contract-resolution.md)).

## Extraction

Every result is a span of a stored document (`TermSpan`: the term as written, its offsets, and the offsets of the sentence or
unit that establishes it). A verifier holding the documents can derive every result again.

| kind | read from | example |
|---|---|---|
| `defined` | a quoted term a sentence defines (`means`, `shall mean`, `has the meaning`, `refers to`, `is defined as`), or an entry of a definitions section | `"Cure Period" means 30 days.` |
| `inline` | a parenthetical definition | `the hosting services (the "Hosting Services")` |
| `caption` | the caption or label of a numbered provision | `3.1 MONTHLY FEE: ...` |
| `heading` | a section heading on its own line | `3. Fees and Payment` |
| `capitalised` | a run of two or more capitalised words inside a sentence (the drafting convention for a defined term) | `The professional services Day Rate is ...` |
| `instrument` | any of the above whose words name an instrument (Agreement, Schedule, Statement of Work ...) | `Statement of Work` |
| `party` | a parenthetical definition in a document's opening unit, a role word (Customer, Supplier, Licensee ...), a party the instrument names, "party"/"parties" | `("Customer")` |

**Subjects.** A small parser reads the shapes contract sentences state a value in. It skips an optional clause number and an
optional `LABEL:` first.

* `copula`: `[the|a|an] [up to three lower-case words] TERM is|are|shall be|will be|remains|becomes [set|fixed|capped|increased ...
  at|to|by] VALUE ...`
* `of_value`: `[a|an|the] [lower-case words] TERM of VALUE applies|is payable|is charged|is due ...`
* `heading`: `The NOUN is ... VALUE`, where NOUN is the last word of the caption of the sentence's own provision. The subject is
  then that caption.

A sentence in any other shape has no subject and is never cleared. Quantifiers and anaphora in front of the term (each, all,
such, other, total, recurring, monthly ...) mean the sentence has no subject.

## The predicate

`cannot_change(family, X, sentence)` holds only when all of the following are true.

1. **The subject is an established term of its own.** The sentence's subject is a family term that is not a party or an
   instrument. The base agreement, or a restatement signed before the sentence's document, must establish it as a quantity of
   its own: a sentence there states exactly one value with the term as its parsed subject, or defines the term with a value.
   An amending instrument never establishes a term, because it could coin a new name for X ("the recurring monthly charge is
   hereafter called the Service Charge").
2. **The subject is different from X.** X's names are its slot key, the labels and captions of every sentence that states or
   changes it, and its defined term. The subject must not equal any of these names, contain one, or lie inside one. It must
   also not be *tied* to X. A term is tied when:
   * a sentence that states X writes it (X is set by reference to it: `The Monthly Fee is the Standard Rate`);
   * its definition writes a name of X or a tied term;
   * a tied term's definition writes it;
   * any sentence of the family writes it together with a name of X.

   The definitional rules repeat until nothing is added. Parties, instruments and headings never carry a tie further.
3. **The sentence does not point at X.** It writes no name of X and no term tied to X. It has no clause, section, schedule or
   `§` reference. Neither its provision's caption nor its section heading is X's.
4. **The sentence is not an excluded construction.** Any one of these keeps the sentence from being cleared:
   * a party, pronoun or quantifier as subject (`Customer shall pay Supplier USD 15,000 each month`);
   * a second clause (`;`, an `and` that is not followed by a verb of the same subject, `or`);
   * a relative or appositive clause (which, who, that, being, namely, i.e.);
   * a word of substitution or comparison (instead of, in lieu of, in place of, replaces, supersedes, equal to, same, plus,
     total, aggregate, other);
   * a condition or exception (unless, except, provided, subject to, if, where, but);
   * a word of history (previous, existing, current, prior);
   * a renaming (called, known as, renamed);
   * quotation marks, parentheses, or more than one value;
   * a capitalised word in the predicate that is not a term the base writes, or that is a party;
   * any letter outside basic Latin (a homoglyph could hide a name of X).

**The gate** (`apply_separations`). After `proposals.classify`, the graph builder and the reader-scope linker run the same
function. For a `model_negative` sentence whose model reading is `none` with **high** confidence, every slot for which the
predicate holds leaves `blocked`. The slot the rules tie the sentence to is never cleared. Neither is a sentence of a document
that addresses a reader or a model, or a sentence that defines a term. The predicate never touches a sentence the model
mapped, refused, read with low or medium confidence, or did not read. Each clearing is kept on the outcome as a `Separation`
record (`SeparatedOutcome.separations`). A sentence with nothing left blocked needs no person's confirmation card.

## Deterministic checking (not producer-trusted)

* **Context Runtime source verifier.** `source_verify.separation_problems(record, documents)` takes only the sentence
  (path and offsets) and the slot from the record. From the stored documents it rebuilds the extraction, the linking, the
  family's terms and the slot's names, and it runs the predicate again. It refuses the record if the predicate fails, or if
  any field differs: subject span, term, shape, establishing span, or version. A record checked against changed documents is
  refused too.
* **runtime-contracts (proposed, not in this change).** The resolution wire does not carry clearing records yet: a cleared
  sentence makes the slot's analysis complete, and the wire does not show why. The proposal is an `analysis.cleared[]` entry
  per document. It would hold `EvidenceText` for the sentence, the subject and the establishing span, plus the term version.
  The contract would then check the following without the documents:
  * the subject text is the stated term's words;
  * the establishing text contains the term;
  * the sentence text holds exactly one value and none of the fact's own label words, which the contract already holds from
    its controlling evidence;
  * the subject parser, moved into runtime-contracts so both sides run one implementation, gives the same subject.

  The source verifier above remains the check that the texts are really at those offsets.
* **Versioning.** The rules carry their own logic version, `TERM_EXTRACTOR_VERSION = "terms-qa"`, which
  `tests/test_contracts_versions.py` pins to the module's source hash. The gate runs after the verifier's classification. A
  change to these rules therefore does not alter `VERIFIER_VERSION`, which keys every recorded model answer, and the recorded
  answers stay replayable offline.

## What it recovers, and what it does not

The measurements replay recorded model answers offline. Correct and wrong are against the reference answers; withheld means
not answered.

| set | before: correct / wrong / withheld | after: correct / wrong / withheld | model-none pairs cleared | pending confirmations |
|---|---|---|---|---|
| ER-01 DEV (475 queries) | 36 / 0 / 433 | **76 / 0 / 393** | 661 of 3,104 (21.3%) | 9,841 → 7,555 |
| failed_s0_v2 (414) | 69 / 0 / 345 | **93 / 0 / 321** | 534 of 2,988 (17.9%) | 8,488 → 6,846 |
| generated, seeds 0–199 | 589 / 0 / 4,800 | 589 / 0 / 4,800 | 0 of 2,193 | 1,293 → 1,293 |
| generated, seeds 200–399 | 533 / 0 / 4,908 | 533 / 0 / 4,908 | 0 of 2,280 | 1,317 → 1,317 |

**Recovered.** These are money slots blocked only by sentences about another quantity the base agreement gives its own figure:
a Day Rate, or a one-off Onboarding Fee. The recovered slots are Liability Cap, Data Protection Liability Cap, Monthly Fee and
Standard Rate (DEV +40, failed_s0_v2 +24, nothing lost).

**Not recovered.** These stay withheld until a person confirms the model's reading:

* sentences whose subject is a party or a party's organ (`Supplier shall review ... within 5 business days`). The predicate
  excludes these by design. They are most of the duration and percentage blockers.
* sentences with no term as subject (`A rebate of 5% applies ...`, `Service credits ... never exceed 8% of it`);
* sentences with a relative clause or a condition (`Disputes ... are referred to the project leads, who meet within 21 business
  days`, `Interest on security deposits, if any, ...`);
* every decoy in the generated families. Their base agreement gives the Day Rate and the Onboarding Fee no figure, so those
  names are coined by amendments.

The ceiling with a person confirming every model `none` is about 147 (DEV) and 148 (failed_s0_v2).

## Residual: a paraphrased second name in the base

The tie rules see a link between a term and X only through X's own words: its key, labels, captions and defined term, plus the
terms those sentences write. Suppose the base agreement itself gives X a second name, and defines or uses that name only in a
paraphrase that never writes any of X's names. An example is a base with `MONTHLY FEE: ... a Monthly Fee of USD 13,600` that
also says `The Service Charge is USD 13,600 and is the recurring charge for the Services`. The predicate then treats the second
name as a different term. An amendment sentence `The Service Charge is USD 15,000`, read `none` by the model, would be cleared
for X, and X would keep its old figure.

Three things bound the residual:

* both signals are needed, so the model must also misread the sentence;
* the paraphrase must be in the base itself, because amendments never establish terms;
* the base's own sentence for the second name must have no excluded construction and must state exactly one value.

Nothing in the rules closes it. It is the predicate's one known way to keep an old value in force. Two follow-ups would narrow
it further:

* refuse a term whose base figure equals X's base figure in the same unit and kind;
* refuse a term whose base sentences write any of X's value words (the kind-specific nouns of X's caption: fee, charge, cap,
  period).
