"""Evaluate the LLM extractor on noisy synthetic documents with known true values.

  python eval_llm.py --mock --n 200     offline smoke test (fake LLM, NOT real results)
  python eval_llm.py --n 100 --explain 10   real run (needs a funded API key)
"""
import argparse, json, random, statistics, sys, time
from collections import Counter
from datetime import datetime, timezone

import llm_layer as L
from api import base_engine
from trustchain import Evidence

FIELDS = ["credit_score", "dti", "employment_years", "income_to_emi"]
SRC = {"credit_score": "bureau", "dti": "bank", "employment_years": "self", "income_to_emi": "bank"}
LABELS = {
    "credit_score": ["Credit score", "CIBIL score", "Bureau score", "Credit scroe"],
    "dti": ["Debt-to-income ratio", "DTI", "Debt to income", "Debt-to-incme ratio"],
    "employment_years": ["Years of service", "Employment years", "Years employed", "Yeras of service"],
    "income_to_emi": ["Income to EMI ratio", "Income/EMI", "Income to EMI"],
}
DISTRACT = {
    "credit_score": "Previous credit score (2022): {v}",
    "dti": "Target DTI for new loans: {v}",
    "employment_years": "Years at previous employer: {v}",
    "income_to_emi": "Income to EMI ratio 2021: {v}",
}
P_DISTRACT, P_HALLUC = 0.04, 0.03     # mock-only error rates
MOCK = {}


def fmt(f, v, rng):
    if f == "credit_score":
        return rng.choice([f"{v}", f"{v}/900"])
    if f == "employment_years":
        return rng.choice([f"{v}", f"{v} years"])
    if f == "income_to_emi":
        return rng.choice([f"{v}", f"{v}x"])
    return f"{v}"


def make_case(rng):
    truth = {"credit_score": rng.randint(450, 850), "dti": round(rng.uniform(0.1, 0.7), 2),
             "employment_years": rng.randint(0, 20), "income_to_emi": round(rng.uniform(1, 9), 1)}
    lines, true_line, distract = [], {}, {}
    for f, v in truth.items():
        line = f"{rng.choice(LABELS[f])}: {fmt(f, v, rng)}"
        lines.append(line); true_line[f] = (line, v)
        if rng.random() < 0.5:                                   # distractor number
            dv = v + 1 if f in ("credit_score", "employment_years") else round(v + 0.5, 2)
            dl = DISTRACT[f].format(v=dv)
            lines.append(dl); distract[f] = (dl, dv)
    lines += [f"Account no: {rng.randint(10**9, 10**10 - 1)}",
              f"Date: {rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/2025"]
    rng.shuffle(lines)
    return truth, "LOAN APPLICATION SUMMARY\n" + "\n".join(lines) + "\n", true_line, distract


def mock_call(model, system, user, max_tokens=1000):
    rng, facts = MOCK["rng"], []
    for f in FIELDS:
        line, val = MOCK["true_line"][f]
        if f in MOCK["distract"] and rng.random() < P_DISTRACT:
            line, val = MOCK["distract"][f]
        facts.append({"field": f, "value": val, "quote": line})
    if rng.random() < P_HALLUC:
        facts.append({"field": "credit_score", "value": rng.randint(300, 900),
                      "quote": "Credit score: confirmed"})
    return json.dumps({"facts": facts})


def decide(engine, case_id, rows):
    now = datetime.now(timezone.utc).isoformat()
    ev = [Evidence(f"e{i}", f, v, s, now) for i, (f, v, s) in enumerate(rows, 1)]
    return engine.decide(case_id, ev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mock", action="store_true", help="fake LLM; for testing only")
    ap.add_argument("--explain", type=int, default=0, help="also test N explanations (real mode)")
    a = ap.parse_args()

    rng = random.Random(a.seed)
    if a.mock:
        L._call = mock_call
        MOCK["rng"] = random.Random(a.seed + 1)
    engine = base_engine()
    total = extracted = correct = wrong_passed = 0
    dec_match = errors = 0
    reasons, lat = Counter(), []
    expl_ok = expl_n = 0

    for i in range(a.n):
        truth, text, tl, dis = make_case(rng)
        MOCK.update(true_line=tl, distract=dis)
        t0 = time.perf_counter()
        try:
            out = L.extract_evidence(text)
        except L.LLMUnavailable as e:
            sys.exit(f"LLM unavailable: {e}  (use --mock to test offline)")
        except Exception as e:
            errors += 1
            if errors == 1:
                print(f"call failed: {type(e).__name__}: {e}")
            if errors >= 3 and i < 3:
                sys.exit("stopping: first calls are failing (check key/credit)")
            continue
        lat.append(time.perf_counter() - t0)
        got = {e["field"]: e["value"] for e in out["evidence"]}
        for f in FIELDS:
            total += 1
            if f in got:
                extracted += 1
                if abs(got[f] - truth[f]) < 1e-9:
                    correct += 1
                else:
                    wrong_passed += 1
        for d in out["dropped"]:
            reasons[d["reason"].split(":")[0]] += 1

        true_trace = decide(engine, f"t{i}", [(f, truth[f], SRC[f]) for f in FIELDS])
        ext_trace = decide(engine, f"x{i}", [(f, v, L.SOURCE_ID) for f, v in got.items()])
        dec_match += true_trace["decision"] == ext_trace["decision"]

        if not a.mock and expl_n < a.explain:
            expl_n += 1
            try:
                expl_ok += L.explain_trace(ext_trace)["explanation"] is not None
            except Exception:
                pass

    done = a.n - errors
    if done == 0:
        sys.exit("no documents processed")
    res = {
        "mode": "MOCK (not real results)" if a.mock else "real",
        "documents": done,
        "exact_match_per_field_pct": round(100 * correct / total, 1),
        "fields_extracted_pct": round(100 * extracted / total, 1),
        "wrong_facts_passed_validation_pct_of_extracted": round(100 * wrong_passed / max(extracted, 1), 1),
        "dropped_by_validation": dict(reasons),
        "decision_matches_true_evidence_pct": round(100 * dec_match / done, 1),
        "explanation_faithful_pct": round(100 * expl_ok / expl_n, 1) if expl_n else None,
        "median_latency_s": round(statistics.median(lat), 2) if lat else None,
    }
    print(json.dumps(res, indent=2))
    json.dump(res, open("eval_results.json", "w"), indent=2)
    print("\nsaved eval_results.json")
    if a.mock:
        print("MOCK MODE: these numbers only prove the pipeline runs. Do NOT put them in the README.")


if __name__ == "__main__":
    main()
