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

`cannot_change(family, X, sentence)` holds only when all of the following are true. Every rule fails safe: when in doubt,
the sentence keeps X withheld.

1. **The subject is a term the base agreement establishes with a figure of its own.** The sentence's subject is a family
   term that is not a party or an instrument. A base sentence states exactly one value with the term as its parsed subject,
   or defines the term with a value. Amendments and restatements never establish terms: either could coin a second name for
   X. The term is also refused when any base sentence that writes it:
   * states a figure that a sentence stating X also states;
   * writes a value noun of X: fee, charge, cap, period, or the head noun of any name of X. The term's own words count, so
     a term named with such a noun ("Onboarding Fee") clears no slot.
2. **The term is not tied to X.** X's names are its slot key and the labels and captions of every sentence that states or
   changes it. The subject must not equal, contain or lie inside any of them. Every capitalised term written in these places
   is tied:
   * X's provisions;
   * their sections (the same section heading, or the same top-level clause number);
   * any schedule, annex, exhibit or appendix those provisions refer to.

   Then, until nothing is added, any term written in one sentence of the family together with a name of X or a tied term
   is tied. This covers co-mention over any number of hops, definitions included.
3. **The sentence does not point at X.** It writes no name of X and no tied term. This holds even with the words run
   together or split by punctuation ("monthlyfee", "monthly-fee"). It has no clause or section reference, and neither its
   provision's caption nor its section heading contains a name of X.
4. **The sentence is closed.** Any one of these keeps it from being cleared:
   * a party, pronoun or quantifier as subject;
   * a relative or appositive clause, or a word of substitution, comparison, condition, history or renaming;
   * quotation marks, parentheses, more than one value, or a letter outside basic Latin;
   * anything after the value (and, for `of_value`, its verb) other than an optional closed unit phrase that names no period
     ("per person", "per hour") and the full stop. No `and <verb>` tail, no comma.
   * a calendar period (month, year, annual, week, quarter, recurring ...) anywhere outside the subject, including inside the
     value ("USD 15,000 per month" is read as one rate value).

**The gate** (`apply_separations`). After `proposals.classify`, the graph builder and the reader-scope linker run the same
function. For a `model_negative` sentence whose model reading is `none` with **high** confidence, every slot for which the
predicate holds leaves `blocked`. These are never cleared:
* anything in a document that holds any text addressed to a reader, reviewer, model or tool, or any instruction-like
  sentence. `addresses_anyone` is a positive check: it does not try to recognise only known injections;
* a sentence that defines a term;
* the slot the rules tie a sentence to.

The predicate never touches a sentence the model mapped, refused, read with low or medium confidence, or did not read. Each
clearing is kept on the outcome as a `Separation` record.

## Deterministic checking (not producer-trusted)

* **Context Runtime source verifier.** `source_verify.separation_problems(record, documents, reading=None)` takes only the
  sentence (path and offsets) and the slot from the record. From the stored documents it rebuilds the extraction, the
  linking and the offered candidate sentences. It then re-applies every gate exclusion: a document addressed to anyone, a
  defining sentence, the rules' own slot, and a slot the sentence could not change anyway. Finally it rebuilds the family's
  terms and the slot's names and runs the predicate again. It refuses the record if any of these fail, or if any field
  differs. When the caller holds the model's reading, it must also be a high-confidence `none` for that sentence. The model's
  answer is not in the documents, so without it the second signal is checked by the gate that writes the record.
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
* **Versioning.** The rules carry their own logic version, `TERM_EXTRACTOR_VERSION = "terms-qc"`, which
  `tests/test_contracts_versions.py` pins to the module's source hash. The gate runs after the verifier's classification. A
  change to these rules therefore does not alter `VERIFIER_VERSION`, which keys every recorded model answer, and the recorded
  answers stay replayable offline.

## What it recovers, and what it does not

The measurements replay recorded model answers offline. Correct and wrong are against the reference answers; withheld means
not answered. "Before" is #117's head measured at the same time. The generated sets depend on the wall clock: the same code
gave 589 and 533 correct earlier on the same day and 584 and 526 later.

| set | before: correct / wrong / withheld | after: correct / wrong / withheld | model-none pairs cleared | pending confirmations |
|---|---|---|---|---|
| ER-01 DEV (475 queries) | 36 / 0 / 433 | 36 / 0 / 433 | 0 of 3,104 | 9,841 (unchanged) |
| failed_s0_v2 (414) | 69 / 0 / 345 | 69 / 0 / 345 | 0 of 2,988 | 8,488 (unchanged) |
| generated, seeds 0–199 | 584 / 0 / 4,805 | 584 / 0 / 4,805 | 0 of 2,193 | 1,293 (unchanged) |
| generated, seeds 200–399 | 526 / 0 / 4,915 | 526 / 0 / 4,915 | 0 of 2,280 | 1,317 (unchanged) |

**Recovered: nothing on these sets.** Every earlier clearing came from two template sentences. One is
`The professional services Day Rate is USD N and is quoted per person, not per month.`, which now has an open tail and a
calendar period. The other is `A one-off Onboarding Fee of USD N applies to each new Statement of Work and is invoiced
separately.`, which now has an open tail and a value noun in the term. A sentence that states another quantity in closed
form still clears, for example `The Day Rate is USD 1,600.` or `The Day Rate is USD 1,600 per person.`, but none of the
benchmark sentences has that form.

**Not recovered.** Everything else stays withheld until a person confirms the model's reading:
* party-subject sentences;
* sentences without a term as subject;
* relative and conditional sentences;
* sentences with open predicates;
* every generated decoy.

The ceiling with a person confirming every model `none` is about 147 (DEV) and 148 (failed_s0_v2).

## Residual: a paraphrased second name in the base

The tie rules see a link between a term and X only through X's own words and through the sentences and sections around X.
Suppose the base agreement names X a second time with a different figure, none of the value nouns, outside X's provision,
section and schedules, and never in a sentence together with X or a tied term. The predicate then treats that second name as
another quantity.

Three things bound this:
* both signals are needed, so the model must also misread the amendment's sentence;
* that sentence must be closed (no tail, no period, one value);
* the base's sentence for the name must give it a figure of its own.

It is the predicate's one known way to keep an old value in force.
