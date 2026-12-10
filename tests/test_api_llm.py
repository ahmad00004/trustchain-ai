import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fastapi.testclient import TestClient
import api, llm_layer

def make_client():
    d = tempfile.mkdtemp()
    return TestClient(api.create_app(os.path.join(d, "t"), os.path.join(d, "s.json")))

def test_health_lists_llm_source():
    c = make_client()
    assert "llm_extractor" in c.get("/health").json()["sources"]

def test_extract_with_fake_llm():
    c = make_client()
    api.extract_evidence = lambda text: {
        "evidence": [{"field": "monthly_income", "value": 41000,
                      "source_id": "llm_extractor", "quote": "Monthly salary: Rs. 41,000", "page": 1}],
        "disagreements": [], "dropped": []}
    r = c.post("/extract", json={"text": "Monthly salary: Rs. 41,000"})
    assert r.status_code == 200 and r.json()["evidence"][0]["source_id"] == "llm_extractor"

def test_llm_evidence_accepted_by_decide():
    c = make_client()
    ev = [{"field": "credit_score", "value": 712, "source_id": "bureau"},
          {"field": "dti", "value": 0.31, "source_id": "bank"},
          {"field": "employment_years", "value": 3, "source_id": "self"},
          {"field": "income_to_emi", "value": 5.2, "source_id": "bank"},
          {"field": "monthly_income", "value": 41000, "source_id": "llm_extractor"}]
    r = c.post("/decide", json={"case_id": "t-1", "evidence": ev})
    assert r.status_code == 200, r.text

def test_unknown_case_404():
    c = make_client()
    assert c.get("/explain/nope").status_code == 404
    assert c.post("/review/nope").status_code == 404

def test_no_key_gives_503():
    c = make_client()
    api.extract_evidence = llm_layer.extract_evidence      # real function
    os.environ.pop("ANTHROPIC_API_KEY", None)
    llm_layer._client_cache = None
    assert c.post("/extract", json={"text": "hello"}).status_code == 503

if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("PASS", n)
    print("\nALL API LLM TESTS PASSED")
