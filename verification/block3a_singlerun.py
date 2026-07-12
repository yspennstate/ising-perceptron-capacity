"""Single clean-run Block3a certificate.

With the fixed dsfun the negative-lambda branch-point stall is gone, so Block3a runs to
completion in one pass and the interrupt/cutover recovery model is unnecessary.  This module
produces a source-bound certificate over that single run.  It REUSES block3a_assemble's
verified rigor primitives so the trust basis is unchanged: proof-source hash binding
(_validate_trust_environment), the canonical 247-cell schedule (canonical_schedule), the
fail-closed log parser that requires every cell PASS (parse_log), and the analytic boundary
pins tying the grid to the lambda intervals (compute_boundary_pins).  Fail-closed throughout.
"""

from __future__ import annotations

import pathlib

import block3a_assemble as A

SCHEMA_VERSION = 1
EVIDENCE_MODEL = "single-run-source-bound"


def _evaluate(root, log_relative):
    A._validate_trust_environment()            # proof sources == EXPECTED (fixed dsfun) + runtime
    schedule = A.canonical_schedule()          # 247 cells, pinned schedule hash
    log_path = A._resolve_artifact(root, log_relative)
    if not log_path.is_file():
        raise ValueError("single-run block3a log is missing")
    records = A.parse_log(log_path, schedule, "single-run")   # every line PASS, valid, unique, in schedule
    if set(records) != set(range(A.SCHEDULE_COUNT)):
        raise ValueError("single-run log is not exactly schedule indices 0..246")
    boundary_pins = A.compute_boundary_pins()                 # lam(0.24)<0.2, lam(0.99)>0.98, lam(-0.18)>-0.125
    raw = log_path.read_bytes()
    payload = {
        "schema_version": SCHEMA_VERSION,
        "kind": "block3a_certificate",
        "verdict": "ALL PASS",
        "evidence_model": EVIDENCE_MODEL,
        "policy": {
            "precision_bits": A.PROOF_PRECISION_BITS,
            "max_depth": A.MAX_DEPTH,
            "boundary_precision_bits": A.BOUNDARY_PRECISION_BITS,
        },
        "source_sha256": A.current_source_hashes(include_assembler=True),
        "runtime": A._runtime_record(),
        "schedule": {
            "cells": A.SCHEDULE_COUNT,
            "pg_cells": A.PG_COUNT,
            "qg_cells": A.QG_COUNT,
            "schedule_sha256": A.EXPECTED_SCHEDULE_SHA256,
        },
        "log": {
            "file": pathlib.PurePosixPath(log_relative).as_posix(),
            "file_sha256": A._sha_bytes(raw),
            "bytes": len(raw),
            "line_count": A.SCHEDULE_COUNT,
        },
        "coverage": {
            "cells": A.SCHEDULE_COUNT,
            "failures": 0,
            "duplicates": 0,
            "indices_sha256": A.payload_sha256(list(range(A.SCHEDULE_COUNT)), omit=()),
        },
        "boundary_pins": boundary_pins,
    }
    return payload, log_path


def assemble(*, log, certificate):
    certificate = pathlib.Path(certificate).resolve()
    root = certificate.parent
    log_path = pathlib.Path(log).resolve()
    try:
        log_relative = log_path.relative_to(root).as_posix()
    except ValueError as exc:
        raise ValueError("single-run log must live inside the certificate directory") from exc
    if certificate.exists():
        raise FileExistsError("certificate destination already exists")
    payload, _ = _evaluate(root, log_relative)
    payload["certificate_sha256"] = A.payload_sha256(payload)
    A._write_bytes_no_clobber(certificate, A.canonical_json_bytes(payload) + b"\n")
    verify_certificate(certificate)
    return payload


def verify_certificate(path):
    path = pathlib.Path(path).resolve()
    data = A.load_certificate(path)
    if (data.get("schema_version") != SCHEMA_VERSION
            or data.get("kind") != "block3a_certificate"
            or data.get("verdict") != "ALL PASS"
            or data.get("evidence_model") != EVIDENCE_MODEL):
        raise ValueError("invalid single-run block3a certificate schema/verdict")
    if data.get("certificate_sha256") != A.payload_sha256(data):
        raise ValueError("single-run certificate payload hash mismatch")
    expected, _ = _evaluate(path.parent, data.get("log", {}).get("file"))
    without_hash = {k: v for k, v in data.items() if k != "certificate_sha256"}
    if without_hash != expected:
        raise ValueError("single-run certificate/evidence mismatch")
    return data
