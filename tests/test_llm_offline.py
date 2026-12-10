"""Offline tests for llm_layer.py. No API key or credit needed:
the LLM call (_call) is replaced with a fake."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import llm_layer as L

DOC = "SALARY SLIP\nEmployee: A. Kumar\nMonthly salary: Rs. 41,000\nYears of service: 3\n"


def fake_factory(a_facts, b_facts):
    def fake(model, system, user, max_tokens=1000):
        facts = b_facts if system == L._SYSTEM_B else a_facts
        return json.dumps({"facts": facts})
    return fake


GOOD = [
    {"field": "monthly_income", "value": 41000, "quote": "Monthly salary: Rs. 41,000"},
    {"field": "employment_years", "value": 3, "quote": "Years of service: 3"},
]


def test_both_runs_agree():
    L._call = fake_factory(GOOD, GOOD)
    out = L.extract_evidence(DOC)
    fields = {e["field"]: e["value"] for e in out["evidence"]}
    assert fields == {"monthly_income": 41000, "employment_years": 3}
    assert all(e["source_id"] == "llm_extractor" for e in out["evidence"])
    print("PASS both runs agree -> facts accepted")


def test_hallucinated_quote_dropped():
    bad = GOOD + [{"field": "credit_score", "value": 750, "quote": "Credit score: 750"}]
    L._call = fake_factory(bad, bad)
    out = L.extract_evidence(DOC)
    assert "credit_score" not in {e["field"] for e in out["evidence"]}
    assert any("quote not found" in d["reason"] for d in out["dropped"])
    print("PASS invented fact dropped")


def test_out_of_range_dropped():
    bad = [{"field": "monthly_income", "value": 41000000000,
            "quote": "Monthly salary: Rs. 41,000"}]
    L._call = fake_factory(bad, bad)
    out = L.extract_evidence(DOC)
    assert out["evidence"] == []
    print("PASS out-of-range value dropped")


def test_runs_disagree_means_missing():
    b = [{"field": "monthly_income", "value": 14000, "quote": "Monthly salary: Rs. 41,000"}]
    L._call = fake_factory(GOOD, b)
    out = L.extract_evidence(DOC)
    assert "monthly_income" not in {e["field"] for e in out["evidence"]}
    assert any(d["field"] == "monthly_income" for d in out["disagreements"])
    print("PASS disagreement -> treated as missing")


def test_unknown_field_and_bad_json():
    weird = [{"field": "favourite_colour", "value": 5, "quote": "Years of service: 3"}]
    L._call = fake_factory(weird, weird)
    assert L.extract_evidence(DOC)["evidence"] == []
    L._call = lambda *a, **k: "not json at all"
    out = L.extract_evidence(DOC)
    assert out["evidence"] == []
    print("PASS unknown field and invalid JSON rejected")


TRACE = {
    "case_id": "c-1", "decision": "ESCALATE", "confidence": 0.341,
    "policy_constraints": [{"rule": "R1", "passed": True}],
    "conflicting_evidence": [{"field": "credit_score", "values": {"e1": 712, "e2": 540}}],
}


def test_explanation_checker():
    ok = "The case was escalated with confidence 0.341 because credit score values 712 and 540 conflict on R1."
    assert L.check_explanation(ok, TRACE)["faithful"]
    bad = "Escalated with confidence 0.9 because of rule R7 and a score of 655."
    r = L.check_explanation(bad, TRACE)
    assert not r["faithful"] and "R7" in r["unknown_rules"]
    assert "655" in r["unknown_numbers"] and "0.9" in r["unknown_numbers"]
    print("PASS explanation checker catches invented numbers and rules")


def test_explain_trace_rejects_bad():
    L._call = lambda *a, **k: "Confidence was 0.9 due to R7."
    out = L.explain_trace(TRACE)
    assert out["explanation"] is None and out["trace"] == TRACE
    print("PASS bad explanation rejected, raw trace returned")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("\nALL OFFLINE LLM TESTS PASSED")
