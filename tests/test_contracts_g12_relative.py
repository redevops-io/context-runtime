"""A periodic money term's rate (coordinator decision 2026-12-07, G12) and a relative change whose sign follows the figure
("A 50% adjustment (decreased) applies to the Monthly Fee then payable")."""
from __future__ import annotations

import pytest
from graph_require import require

require("runtime_contracts.graph.resolved")

from contracts_resolver_util import family_key, link  # noqa: E402
from runtime_contracts.graph import x_contracts as X  # noqa: E402
from runtime_contracts.graph.resolved import raw_states_value  # noqa: E402
from runtime_contracts.graph.typed_value import TypedValue, ValueKind  # noqa: E402

from context_runtime.contracts.context import DIAGNOSTICS, resolve_context  # noqa: E402
from context_runtime.contracts.scope import periodic_amount  # noqa: E402
from context_runtime.contracts.wire import wire_value  # noqa: E402

PA, PB = "Alder Systems Ltd", "Brook Logistics Inc"
RECITAL = "WHEREAS the parties are bound by the Master Services Agreement made on 2022-01-10 and now agree as follows."


def msa(fee_line):
    return (f"MASTER SERVICES AGREEMENT between {PA} (\"Supplier\") and {PB} (\"Customer\"), made on 2022-01-10.\n\n"
            f"{fee_line}\n\n"
            "5.1 WARRANTY PERIOD: Supplier warrants the Services for 24 months after delivery.\n")


def am(n, dated, *body):
    paras = [f"AMENDMENT NO. {n} between {PA} and {PB}, dated {dated}; the changes below apply from the date of signature.",
             RECITAL]
    paras += [f"{k}. {s}" for k, s in enumerate(body, 1)]
    return "\n\n".join(paras)


def get(docs, key, as_of):
    reader, snap = link({"reg-1": docs})
    fam = family_key(snap, "msa.txt")
    sd = snap.slots[(fam, key)]
    f = resolve_context([X.slot_ref(sd.family_ref, sd.key)], reader, as_of, snap).facts[0]
    return f.status.value, (f.value.raw if f.value is not None else None)


@pytest.fixture(autouse=True)
def _own_diagnostics():
    """A refused kind change (the Standard Rate case) is counted in DIAGNOSTICS; other modules assert it stays empty."""
    before = DIAGNOSTICS.copy()
    yield
    DIAGNOSTICS.clear()
    DIAGNOSTICS.update(before)


def rate(amount, per, raw):
    return TypedValue.rate(TypedValue.money(amount, "USD", raw=f"USD {amount}"), per, raw=raw)


# ------------------------------------------------------------------------------------------------ G12: the term carries the period
@pytest.mark.parametrize("term,per,raw,want", [
    ("Monthly Fee", "month", "USD 20000 per month", "USD 20000"),
    ("monthly fee", "month", "USD 20000 monthly", "USD 20000"),
    ("Annual Fee", "year", "USD 20000 per year", "USD 20000"),
    ("Weekly Charge", "week", "USD 500 per week", "USD 500"),
])
def test_a_rate_per_exactly_the_period_the_term_carries_is_its_amount(term, per, raw, want):
    got = periodic_amount(term, rate("20000" if "20000" in raw else "500", per, raw))
    assert got.kind is ValueKind.MONEY and got.raw == want and raw_states_value(got)


@pytest.mark.parametrize("term,per,raw", [
    ("Standard Rate", "month", "USD 20000 per month"),        # the term carries no period
    ("Monthly Fee", "year", "USD 20000 per year"),             # another period
    ("Annual Fee", "month", "USD 20000 per month"),
    ("Monthly Annual Fee", "month", "USD 20000 per month"),    # two period words: nothing decides
    ("Monthly Fee", "day", "USD 20000 per day"),
])
def test_every_other_pairing_keeps_the_rate(term, per, raw):
    v = rate("20000", per, raw)
    assert periodic_amount(term, v) is v


def test_a_percent_rate_is_never_folded():
    v = TypedValue.rate(TypedValue.percent("1.5", raw="1.5%"), "month", raw="1.5% per month")
    assert periodic_amount("Monthly Interest", v) is v


def test_a_monthly_fee_stated_per_month_and_changed_to_a_plain_amount_is_in_force():
    docs = {"msa.txt": msa("3.1 MONTHLY FEE: The Monthly Fee is USD 20000 per month."),
            "a1.txt": am(1, "2022-05-01", "The Monthly Fee is amended to USD 15000.")}
    assert get(docs, "monthly fee", "2022-06-01") == ("in_force", "USD 15000")
    assert get(docs, "monthly fee", "2022-03-01") == ("in_force", "USD 20000")


def test_a_term_without_its_period_stated_per_month_and_changed_to_a_plain_amount_is_withheld():
    docs = {"msa.txt": msa('1.2 STANDARD RATE: "Standard Rate" means USD 20000 per month.'),
            "a1.txt": am(1, "2022-05-01", '"Standard Rate" is redefined as USD 15000 for all purposes of the Agreement.')}
    status, value = get(docs, "standard rate", "2022-06-01")
    assert value is None, status


# ------------------------------------------------------------------------------------------------ sign after the figure
def test_the_wire_form_of_a_decrease_whose_sign_follows_the_figure_states_the_sign():
    text = "A 50% adjustment (decreased) applies to the Monthly Fee then payable."
    v = wire_value(TypedValue.percent("-50", raw="50%"), text)
    assert v.raw == "50% adjustment (decreased)" and raw_states_value(v)
    up = wire_value(TypedValue.percent("50", raw="50%"), text.replace("decreased", "increased"))
    assert raw_states_value(up)


def test_a_relative_decrease_whose_sign_follows_the_figure_is_computed():
    docs = {"msa.txt": msa("3.1 MONTHLY FEE: Customer shall pay Supplier a Monthly Fee of USD 5600 each month."),
            "a1.txt": am(1, "2022-05-24", "The figure that read USD 5600 in Section 3.1 now reads USD 20000."),
            "a2.txt": am(2, "2022-08-31", "A 50% adjustment (decreased) applies to the Monthly Fee then payable.")}
    assert get(docs, "monthly fee", "2022-09-30") == ("in_force", "USD 10000")
