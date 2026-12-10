#!/usr/bin/env python3
"""TrustChain AI - full health check.   Run:  python check_all.py

Checks files, syntax, all tests, every demo's expected output, the live API (own port,
temp data) and the dashboard (headless, temp folder). Exit code 1 if anything fails.
"""
import json
import os
import py_compile
import random
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
sys.path.insert(0, str(ROOT))
results = []


def run(cmd, cwd=ROOT, env=None, timeout=300):
    return subprocess.run(cmd, cwd=cwd, env={**os.environ, **(env or {})},
                          capture_output=True, text=True, timeout=timeout)


def check(name, fn):
    t = time.time()
    try:
        detail = fn() or ""
        results.append((name, True))
        print(f"PASS  {name:<34} ({time.time() - t:4.1f}s) {detail}")
    except Exception as exc:
        results.append((name, False))
        print(f"FAIL  {name:<34} ({time.time() - t:4.1f}s)\n        {str(exc)[:700]}")


def demo(script, *patterns):
    out = run([PY, "-m", script[:-3].replace("/", ".")])
    assert out.returncode == 0, f"{script} crashed:\n{out.stderr[-500:]}"
    for p in patterns:
        assert re.search(p, out.stdout), f"{script}: expected output not found: {p!r}"
    return out.stdout


# ---------------------------------------------------------------- checks
EXPECTED_FILES = {
    "trustchain.py": 150, "conflicts.py": 80, "confidence.py": 60, "feedback.py": 100, "simulate.py": 30,
    "attribution.py": 120, "learning.py": 120, "api.py": 150, "dashboard.py": 200,
    "tests/test_trustchain.py": 80, "tests/test_feedback.py": 30, "tests/test_attribution.py": 40, "tests/test_learning.py": 50,
    "tests/test_api.py": 90, "demos/demo_step2.py": 15, "demos/demo_step3.py": 15, "demos/demo_step4.py": 10, "demos/demo_step5.py": 15,
    "demos/demo_step6.py": 30, "demos/demo_api.py": 30,
    "llm_layer.py": 200, "eval_llm.py": 80, "demos/demo_step7.py": 30,
    "tests/test_llm_offline.py": 50, "tests/test_api_llm.py": 30,
}


def files():
    bad = []
    for f, min_lines in EXPECTED_FILES.items():
        p = ROOT / f
        if not p.exists():
            bad.append(f"{f}: MISSING")
        else:
            n = len(p.read_text().splitlines())
            if n < min_lines:
                bad.append(f"{f}: only {n} lines (expected about {min_lines}+), is it empty or the wrong code?")
    assert not bad, "\n        ".join(bad)
    return f"{len(EXPECTED_FILES)} files"


def syntax():
    for f in EXPECTED_FILES:
        py_compile.compile(str(ROOT / f), doraise=True)


def pytest_all():
    out = run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider"] + sorted(f for f in EXPECTED_FILES if f.startswith("tests/test_")))
    m = re.search(r"(\d+) passed", out.stdout)
    assert out.returncode == 0 and m, out.stdout[-900:]
    assert int(m.group(1)) >= 59, f"only {m.group(1)} tests passed (expected 59)"
    return f"{m.group(1)} passed"


def demo2():
    demo("demos/demo_step2.py", r"A: clean case ===\ndecision: APPROVE",
         r"B: hard-rule conflict ===\ndecision: ESCALATE", r"STALE_EVIDENCE")


def demo3():
    demo("demos/demo_step3.py", r"A: strong, clean ===\nAPPROVE \| confidence 0\.8",
         r"C: soft conflict ===\nESCALATE", r"E: hard conflict ===\nESCALATE")


def demo4():
    demo("demos/demo_step4.py", r"Decisions: \{'REJECT': 117, 'APPROVE': 154, 'ESCALATE': 29\}", r"FALSE_REJECT': 95")


def demo5():
    demo("demos/demo_step5.py", r"Attributed 99 wrong decisions", r"RULE_TOO_STRICT:R2")


def demo6():
    out = demo("demos/demo_step6.py", r"autonomous coverage", r"ECE \(lower=better\)")
    b, a = map(float, re.search(r"ECE \(lower=better\)\s+([\d.]+)\s+([\d.]+)", out).groups())
    assert a < b, f"learning did not improve calibration (ECE {b} -> {a})"
    return f"ECE {b} -> {a}"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def api_live():
    from simulate import make_applicant, observe, sample_outcome
    port, tmp = free_port(), tempfile.mkdtemp()
    base = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen([PY, "-m", "uvicorn", "api:app", "--port", str(port)], cwd=ROOT,
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                            env={**os.environ, "TRUSTCHAIN_TRACES": f"{tmp}/traces", "TRUSTCHAIN_STATE": f"{tmp}/state.json"})

    def call(method, path, body=None):
        req = urllib.request.Request(base + path, method=method, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")

    try:
        for _ in range(60):
            try:
                call("GET", "/health")
                break
            except Exception:
                time.sleep(0.5)
        else:
            raise AssertionError("server did not start:\n" + proc.stderr.read().decode()[-500:])

        good = [{"field": "credit_score", "value": 780, "source_id": "bureau"}, {"field": "dti", "value": 0.2, "source_id": "bank"},
                {"field": "employment_years", "value": 8, "source_id": "self"}, {"field": "income_to_emi", "value": 9, "source_id": "bank"}]
        code, t = call("POST", "/decide", {"case_id": "k1", "evidence": good})
        assert code == 200 and t["decision"] == "APPROVE", (code, t)
        assert call("POST", "/decide", {"case_id": "k1", "evidence": good})[0] == 409, "duplicate case_id was not rejected"
        conflict = good[:1] + [{"field": "credit_score", "value": 540, "source_id": "self"}] + good[1:]
        assert call("POST", "/decide", {"case_id": "k2", "evidence": conflict})[1]["decision"] == "ESCALATE", "conflict not escalated"
        assert call("POST", "/decide", {"evidence": [{"field": "dti", "value": 0.3, "source_id": "nope"}]})[0] == 422
        assert call("POST", "/outcome", {"case_id": "k1", "actual": "REPAID"})[1]["outcome"]["correct"] is True
        wrong = [dict(good[0], value=595)] + good[1:]
        call("POST", "/decide", {"case_id": "k3", "evidence": wrong})
        r = call("POST", "/outcome", {"case_id": "k3", "actual": "REPAID"})[1]
        assert r["error_attribution"]["primary_cause"].endswith(":R1"), r
        assert call("GET", "/trace/k3?include_graph=false")[1]["error_attribution"], "trace missing attribution"
        assert call("GET", "/trace/none")[0] == 404

        rng = random.Random(5)                               # feed outcomes, then learn
        for i in range(160):
            a = make_applicant(rng)
            body = [{"field": e.field, "value": e.value, "source_id": e.source_id, "observed_at": e.observed_at} for e in observe(rng, a)]
            call("POST", "/decide", {"case_id": f"s{i}", "evidence": body})
            call("POST", "/outcome", {"case_id": f"s{i}", "actual": sample_outcome(rng, a)})
        code, learned = call("POST", "/learn")
        assert code == 200 and learned["calibrator_fitted"] and learned["engine_version"] == 2, (code, learned)
        assert call("GET", "/health")[1]["calibrated"] is True
        assert "raw_score" in call("POST", "/decide", {"case_id": "k4", "evidence": good})[1]["uncertainty"]
        return f"port {port}, learned v{learned['engine_version']}"
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def dashboard():
    code = f'''
from streamlit.testing.v1 import AppTest
at = AppTest.from_file(r"{ROOT / 'dashboard.py'}", default_timeout=240).run()
assert not at.exception, [e.value for e in at.exception]
assert at.info, "expected the empty-state message"
at.sidebar.button[0].click().run()
assert not at.exception, [e.value for e in at.exception]
assert [t.label for t in at.tabs] == ["Overview", "Trace viewer", "Learning & calibration", "Error attribution"]
for flt in ("Wrong decisions", "Escalated", "Has conflicts", "All"):
    at.radio[0].set_value(flt).run()
    assert not at.exception, (flt, [e.value for e in at.exception])
print("ok", dict((m.label, m.value) for m in at.metric)["Decisions"])
'''
    with tempfile.TemporaryDirectory() as tmp:               # isolated: never touches your traces/ folder
        out = run([PY, "-c", code], cwd=tmp, env={"PYTHONPATH": str(ROOT)}, timeout=400)
    assert out.returncode == 0 and "ok" in out.stdout, (out.stdout + out.stderr)[-700:]
    return out.stdout.strip()


if __name__ == "__main__":
    print(f"TrustChain AI health check  ({ROOT})\n")
    check("files present and non-empty", files)
    check("python syntax", syntax)
    check("unit + API tests", pytest_all)
    check("demo step 2 (conflicts)", demo2)
    check("demo step 3 (confidence)", demo3)
    check("demo step 4 (outcome feedback)", demo4)
    check("demo step 5 (error attribution)", demo5)
    check("demo step 6 (learning)", demo6)
    check("live API (all endpoints)", api_live)
    check("dashboard (headless)", dashboard)

    failed = [n for n, ok in results if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
    print("ALL GOOD" if not failed else "NEEDS ATTENTION: " + ", ".join(failed))
    sys.exit(1 if failed else 0)
