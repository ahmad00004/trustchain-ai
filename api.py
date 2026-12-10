"""TrustChain AI - FastAPI service.   Run:  uvicorn api:app --reload   (docs at /docs)

POST /decide          evidence in -> decision + full audit trace out
POST /outcome         what actually happened -> prediction scored, errors attributed
GET  /trace/{id}      fetch any stored audit trace
POST /learn           retrain weights, source reliability and confidence from recorded outcomes
GET  /report          calibration report over all traces
GET  /health
"""
from __future__ import annotations
import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional, Union

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from trustchain import Evidence, build_demo_engine
from feedback import TraceStore, record_outcome, calibration_report
from attribution import attribute_trace
from learning import Calibrator, train, evaluate_engine
import copy
from llm_layer import (LLMUnavailable, extract_evidence, explain_trace,
                       review_case, SOURCE_ID as LLM_SOURCE_ID)

Scalar = Union[int, float, str, bool]


# ---------------------------------------------------------------- schemas
class EvidenceIn(BaseModel):
    field: str = Field(examples=["credit_score"])
    value: Scalar = Field(examples=[712])
    source_id: str = Field(examples=["bureau"])
    observed_at: Optional[str] = Field(None, description="ISO timestamp; defaults to now (UTC)")


class DecideRequest(BaseModel):
    case_id: Optional[str] = Field(None, description="optional; generated if omitted")
    evidence: list[EvidenceIn] = Field(min_length=1)


class OutcomeRequest(BaseModel):
    case_id: str
    actual: Literal["REPAID", "DEFAULTED"]


class ExtractRequest(BaseModel):
    text: str = Field(min_length=1, max_length=50000, description="document text (salary slip, statement)")


class LearnRequest(BaseModel):
    min_cases: int = Field(100, ge=20, description="minimum outcome-labelled traces required")


# ---------------------------------------------------------------- engine helpers
def base_engine():
    e = build_demo_engine()
    e.max_age_days = {"credit_score": 90, "dti": 90}
    if LLM_SOURCE_ID not in e.sources and e.sources:
        llm = copy.copy(next(iter(e.sources.values())))
        for attr in ("id", "source_id", "name"):
            if hasattr(llm, attr):
                setattr(llm, attr, LLM_SOURCE_ID)
        llm.reliability = 0.70            # hand-picked starting value; /learn updates it
        e.sources[LLM_SOURCE_ID] = llm
    return e


def apply_state(engine, state: dict):
    for r in engine.rules:
        r.weight = state["rule_weights"].get(r.id, r.weight)
    for sid, rel in state["source_reliability"].items():
        if sid in engine.sources:
            engine.sources[sid].reliability = rel
    cal = state.get("calibrator")
    if cal:
        engine.calibrator = Calibrator(cal["xs"], cal["ys"])
        engine.gate_rejects = True


def _iso(ts: Optional[str]) -> str:
    if ts is None:
        return datetime.now(timezone.utc).isoformat()
    try:
        d = datetime.fromisoformat(ts)
    except ValueError:
        raise HTTPException(422, f"observed_at is not a valid ISO timestamp: {ts!r}")
    return (d if d.tzinfo else d.replace(tzinfo=timezone.utc)).isoformat()


def _public(trace: dict, include_graph: bool) -> dict:
    return trace if include_graph else {k: v for k, v in trace.items() if k != "graph"}


# ---------------------------------------------------------------- app factory
def create_app(trace_dir: Optional[str] = None, state_path: Optional[str] = None) -> FastAPI:
    trace_dir = trace_dir or os.environ.get("TRUSTCHAIN_TRACES", "api_traces")
    state_path = Path(state_path or os.environ.get("TRUSTCHAIN_STATE", "api_state.json"))
    store, lock = TraceStore(trace_dir), threading.Lock()

    ctx = {"engine": base_engine(), "version": 1}
    if state_path.exists():                                   # survive restarts
        saved = json.loads(state_path.read_text())
        apply_state(ctx["engine"], saved)
        ctx["version"] = saved.get("version", 1)

    app = FastAPI(title="TrustChain AI", version="1.0",
                  description="Self-auditing decision engine: every decision ships with its evidence, "
                              "provenance, conflicts, confidence and an outcome-driven learning loop.")

    @app.get("/health")
    def health():
        e = ctx["engine"]
        return {"status": "ok", "engine_version": ctx["version"], "traces": len(store.all()),
                "calibrated": e.calibrator is not None, "sources": list(e.sources)}

    @app.post("/decide")
    def decide(req: DecideRequest, include_graph: bool = Query(False, description="include the evidence graph")):
        with lock:
            engine = ctx["engine"]
            case_id = req.case_id or f"case-{uuid.uuid4().hex[:12]}"
            if store._path(case_id).exists():
                raise HTTPException(409, f"case_id {case_id!r} already exists; audit traces are never overwritten")
            evidence = []
            for i, e in enumerate(req.evidence, 1):
                if e.source_id not in engine.sources:
                    raise HTTPException(422, f"unknown source_id {e.source_id!r}; valid: {list(engine.sources)}")
                evidence.append(Evidence(f"e{i}", e.field, e.value, e.source_id, _iso(e.observed_at)))
            try:
                trace = engine.decide(case_id, evidence)
            except TypeError as exc:
                raise HTTPException(422, f"evidence could not be evaluated (wrong value type?): {exc}")
            trace["engine_version"] = ctx["version"]
            store.save(trace)
        return _public(trace, include_graph)

    @app.post("/outcome")
    def outcome(req: OutcomeRequest):
        with lock:
            if not store._path(req.case_id).exists():
                raise HTTPException(404, f"no trace for case_id {req.case_id!r}")
            if store.load(req.case_id).get("outcome"):
                raise HTTPException(409, "an outcome is already recorded for this case")
            out = record_outcome(store, req.case_id, req.actual)
            trace = store.load(req.case_id)
            attribution, note = None, None
            if out["scored"] and not out["correct"]:
                if trace.get("engine_version") == ctx["version"]:
                    attribution = attribute_trace(trace, ctx["engine"])
                    if attribution:
                        trace["error_attribution"] = attribution
                        store.save(trace)
                else:
                    note = "attribution skipped: the engine was retrained after this decision was made"
        return {"case_id": req.case_id, "outcome": out, "error_attribution": attribution, "note": note}

    @app.get("/trace/{case_id}")
    def get_trace(case_id: str, include_graph: bool = Query(True)):
        if not store._path(case_id).exists():
            raise HTTPException(404, f"no trace for case_id {case_id!r}")
        return _public(store.load(case_id), include_graph)

    @app.get("/report")
    def report():
        return {"engine_version": ctx["version"], **calibration_report(store.all())}

    @app.post("/learn")
    def learn(req: LearnRequest = LearnRequest()):
        with lock:
            labelled = sorted((t for t in store.all() if t.get("outcome") and "inputs" in t),
                              key=lambda t: t["timestamp"])
            if len(labelled) < req.min_cases:
                raise HTTPException(409, f"need at least {req.min_cases} outcome-labelled traces, have {len(labelled)}")
            cases = [{"case_id": t["case_id"], "evidence": [Evidence(**d) for d in t["inputs"]],
                      "actual": t["outcome"]["actual"]} for t in labelled]

            holdout = None
            if len(cases) >= 200:                      # honest check: train on the older 80%, test on the newest 20%
                cut = int(len(cases) * 0.8)
                trial = base_engine()
                train(trial, cases[:cut])
                b, a = evaluate_engine(base_engine(), cases[cut:]), evaluate_engine(trial, cases[cut:])
                pick = lambda r: {k: r.get(k) for k in ("coverage", "accuracy", "brier", "ece")}
                holdout = {"n": len(cases) - cut, "before": pick(b), "after": pick(a)}

            fresh = base_engine()                      # always retrain from defaults so updates never compound
            state = train(fresh, cases)
            ctx["engine"], ctx["version"] = fresh, ctx["version"] + 1
            state_path.write_text(json.dumps({**state, "version": ctx["version"]}, indent=2))
        return {"engine_version": ctx["version"], "trained_on": state["trained_on"],
                "rule_weights": state["rule_weights"], "source_reliability": state["source_reliability"],
                "calibrator_fitted": state["calibrator"] is not None, "holdout": holdout,
                "policy_review": state["policy_review"],
                "note": "hard policy rules are never changed automatically; policy_review is a report for humans"}

    # ------------------------------------------------------------ LLM layer
    # The LLM never decides. These endpoints only read, explain and suggest.
    def _llm(fn):
        try:
            return fn()
        except HTTPException:
            raise
        except LLMUnavailable as exc:
            raise HTTPException(503, f"LLM unavailable: {exc}")
        except Exception as exc:
            raise HTTPException(502, f"LLM call failed: {type(exc).__name__}: {exc}")

    @app.post("/extract")
    def extract(req: ExtractRequest):
        result = _llm(lambda: extract_evidence(req.text))
        # 'evidence' can be passed straight to POST /decide
        return {"evidence": result["evidence"], "disagreements": result["disagreements"],
                "dropped": result["dropped"],
                "note": "facts are validated (schema, range, verbatim quote) and need two agreeing runs"}

    @app.get("/explain/{case_id}")
    def explain(case_id: str):
        if not store._path(case_id).exists():
            raise HTTPException(404, f"no trace for case_id {case_id!r}")
        return _llm(lambda: explain_trace(store.load(case_id)))

    @app.post("/review/{case_id}")
    def review(case_id: str):
        if not store._path(case_id).exists():
            raise HTTPException(404, f"no trace for case_id {case_id!r}")
        result = _llm(lambda: review_case(
            case_id,
            get_trace=lambda cid: store.load(cid) if store._path(cid).exists() else None,
            list_traces=store.all))
        if "error" in result:
            raise HTTPException(409, result["error"])
        return result

    return app


app = create_app()
