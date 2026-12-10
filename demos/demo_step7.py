"""Demo 7: LLM extraction + explanation. Needs a funded ANTHROPIC_API_KEY.
The document says credit score 540 but the bureau says 712 -> conflict -> ESCALATE."""
import json, os, sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import llm_layer as L
from api import base_engine
from trustchain import Evidence

DOC = """LOAN APPLICATION SUMMARY
Applicant: A. Kumar
Credit score: 540
Years of service: 3
Account no: 4471920385
"""

def main():
    print("== 1. Extract evidence from the document ==")
    try:
        out = L.extract_evidence(DOC)
    except L.LLMUnavailable as e:
        sys.exit(f"LLM unavailable: {e}\nTip: python eval_llm.py --mock runs offline.")
    except Exception as e:
        sys.exit(f"LLM call failed: {type(e).__name__}: {e}")
    print(json.dumps(out, indent=2))

    print("\n== 2. Decide, with structured sources plus the extracted facts ==")
    now = datetime.now(timezone.utc).isoformat()
    rows = [("credit_score", 712, "bureau"), ("dti", 0.31, "bank"),
            ("employment_years", 3, "self"), ("income_to_emi", 5.2, "bank")]
    rows += [(e["field"], e["value"], "llm_extractor") for e in out["evidence"]
             if e["field"] == "credit_score"]
    evidence = [Evidence(f"e{i}", f, v, s, now) for i, (f, v, s) in enumerate(rows, 1)]
    trace = base_engine().decide("demo7-1", evidence)
    print("decision:", trace["decision"], "| confidence:", trace.get("confidence"))
    print("reason:", trace.get("reason"))

    print("\n== 3. Grounded explanation ==")
    try:
        r = L.explain_trace(trace)
    except Exception as e:
        sys.exit(f"explain failed: {type(e).__name__}: {e}")
    print(r["explanation"] or ("REJECTED by checker: " + json.dumps(r["check"])))

if __name__ == "__main__":
    main()
