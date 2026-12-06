"""Deny-only aggregate admission audit; never loads weights or trains.

Public output contains only metadata. Optional private review verification
runs locally, with an externally supplied policy pin and trusted date.
"""
import argparse
from io import BytesIO
import json
from pathlib import Path
import zipfile

from sagallm import java_curriculum_rights as rights
from sagallm import java_curriculum_review_signatures as signatures
from sagallm.curriculum_runtime import contract_digest
from sagallm.curriculum_update_trace import plan_pin
from scripts import audit_curriculum_execution_contract as f1
from scripts import audit_curriculum_runtime as f2
from scripts import audit_curriculum_pilot_design as pilot
from scripts import audit_curriculum_training_readiness as readiness
from scripts import audit_v018_training as historical

require = rights.require
F2 = (15976465163, 47622228157, 1726,
      "4675272bdaf96d46d56c1ebdd4d156b4944324cc90e9a88913d4eb3969e4b3f4",
      "curriculum-runtime-audit.json",
      "827f561bb08aa9bf466a3a22722d79b7d7e4e2b0a1afbcbc2a7a83be5c97569e")
READINESS = (pilot.ARTIFACT, pilot.RUN, pilot.ZIP_SIZE, pilot.ZIP_SHA,
             pilot.MEMBER, pilot.REPORT_SHA)
DENIAL = "Curriculum admission BLOCKED: training not authorized"


def pinned_report(path, pin):
    aid, run, size, archive_sha, member, member_sha = pin
    p = Path(path)
    require(p.is_file() and not p.is_symlink() and p.stat().st_size == size,
            "Admission archive size/path drift: " + str(aid))
    with p.open("rb") as handle:
        raw = handle.read(size+1)
    require(len(raw) == size and rights.sha(raw) == archive_sha,
            "Admission archive digest drift: " + str(aid))
    with zipfile.ZipFile(BytesIO(raw)) as z:
        require(z.namelist() == [member], "Admission member set drift")
        info = z.getinfo(member)
        require(not info.is_dir() and not info.flag_bits & 1 and
                0 < info.file_size <= 2*1024*1024, "Admission member bounds drift")
        data = z.read(info)
    require(rights.sha(data) == member_sha, "Admission report digest drift")
    obj = json.loads(data, object_pairs_hook=signatures.unique_object)
    require(data == pilot.serialized(obj), "Admission report serialization drift")
    return obj


def verify_technical(contract, runtime, ready, inv):
    require(ready["schema"] == "sagallm-curriculum-pretraining-readiness-v1"
            and ready["status"] == "BLOCKED_REVIEW_AND_AUTHORIZATION_REQUIRED"
            and ready["membership_sha256"] == inv["membership_sha256"] == rights.MEMBERSHIP
            and ready["candidate_rows"] == len(inv["rows"]) == 16
            and len(inv["components"]) == ready["pending_rights"] == 24
            and ready["pending_semantic"] == 16
            and ready["technical_fit"] == "PASS_PINNED_METADATA"
            and ready["rights_review"] == ready["semantic_review"] == "REVIEW_REQUIRED"
            and ready["reviewer_authority"] == "NOT_ESTABLISHED",
            "Readiness or inventory scope drift")
    require(contract["schema"] == "sagallm-curriculum-execution-contract-v1"
            and contract["status"] == "PROSPECTIVE_CONTRACTS_BLOCKED"
            and contract["membership_sha256"] == rights.MEMBERSHIP
            and contract["environment_lock"] == "NOT_ESTABLISHED"
            and contract["validation_protocol"] == contract["test_protocol"] == "NOT_FROZEN"
            and contract["trusted_review_authorization"] == "NOT_ESTABLISHED"
            and contract["compute_matched"] == "NOT_ESTABLISHED",
            "Execution contract scope drift")
    require(runtime["schema"] == "sagallm-curriculum-runtime-audit-v1"
            and runtime["status"] == "PINNED_CONTRACTS_VERIFIED_RUNTIME_ADMISSION_BLOCKED"
            and runtime["source"] == {"run_id": f2.RUN, "artifact_id": f2.ARTIFACT,
                "zip_sha256": f2.ZIP_SHA, "report_sha256": f2.REPORT_SHA}
            and runtime["environment_lock"] == "NOT_ESTABLISHED"
            and runtime["historical_checkpoint_loaded"] is False,
            "Runtime report scope drift")
    for report in (ready, contract, runtime):
        require(report["training_admission"] == "NOT_AUTHORIZED"
                and report["training_performed"] is False
                and report["independent_evaluation"] == "NOT_RUN"
                and report["issue_22"] == "OPEN_NOT_RESOLVED",
                "Historical scope escalation")
    require(ready["weights_loaded"] is False and contract["weights_loaded"] is False
            and contract["test_tokenization_or_scoring"] is False
            and contract["model_selection_permitted"] is False,
            "Unexpected historical model/evaluation claim")
    items = contract["contracts"]
    expected_ids = [(seed, arm) for seed in pilot.SEEDS for arm in f1.ARMS]
    require([(c["seed"], c["arm"]) for c in items] == expected_ids
            and len({c["contract_sha256"] for c in items}) == 9,
            "Contract identity coverage drift")
    expected = []
    for c in items:
        require(c["contract_sha256"] == contract_digest(c)
                and c["trace_plan_sha256"] == plan_pin(c["trace_plan"])
                and len(c["trace_plan"]) == len(c["per_update_lr"]) == 64
                and c["per_update_lr"] == [0.00004]*64
                and c["parent_checkpoint_sha256"] == historical.BEST
                and c["tokenizer_sha256"] == historical.TOKENIZER
                and c["data_manifest_sha256"] == historical.DATA
                and c["optimizer"] == f1.OPTIMIZER and c["lr_schedule"] == f1.LR
                and c["optimizer_spec_status"] == "PROPOSED_NOT_APPROVED"
                and c["tokenizer_runtime_version"] == runtime["observed_environment"]["tokenizers"]
                and c["training_admission"] == "NOT_AUTHORIZED",
                "Contract settings drift")
        expected.append({"seed": c["seed"], "arm": c["arm"],
            "contract_sha256": c["contract_sha256"],
            "trace_plan_sha256": c["trace_plan_sha256"], "planned_updates": 64,
            "historical_initial_tensor_digest": "NOT_ESTABLISHED",
            "actual_runtime_binding": "NOT_RUN"})
    require(runtime["contracts"] == expected, "Runtime/contract cross-binding drift")
    return {"contract_count": len(expected), "planned_updates": 64*len(expected),
            "contract_digests": [c["contract_sha256"] for c in expected],
            "historical_weights_loaded": False, "actual_optimizer_exposure": "NOT_RUN"}


def private_review(inv, *, packet, evidence_dir, policy, expected_policy_sha256,
                   envelope, as_of):
    # The external trust source and clock cannot be verified by this script.
    verified = signatures.verify_packet(inv, signatures.read_json(packet), evidence_dir,
        signatures.read_json(policy), expected_policy_sha256,
        signatures.read_json(envelope), as_of)
    require(verified["status"] == "SIGNATURES_VALID_UNDER_SUPPLIED_PINNED_POLICY"
            and verified["membership_sha256"] == rights.MEMBERSHIP
            and verified["rights_decisions"] == 24 and verified["semantic_decisions"] == 16
            and verified["training_admission"] == "NOT_AUTHORIZED",
            "Private review scope drift")
    # Do not expose reviewer identifiers, evidence filenames, keys or contents.
    return {"status": verified["status"], "policy_sha256": verified["policy_sha256"],
            "packet_sha256": verified["packet_sha256"],
            "verified_signatures": verified["verified_signatures"],
            "rights_decisions": 24, "semantic_decisions": 16,
            "human_identity_and_legal_authority": "NOT_ESTABLISHED",
            "trusted_pin_origin_and_date": "REQUIRES_EXTERNAL_VERIFICATION"}


def gate_rows(review):
    signed = review is not None
    # This stage has no trusted enrollment or allow path. Even a valid
    # signature packet cannot establish legal authority or pilot approval.
    return [
        {"id":"technical_contracts","status":"PASS_PINNED_METADATA","blocking":False,
         "required":"Preserve exact nine contracts and runtime report pins"},
        {"id":"rights_24","status":"SIGNED_DECISIONS_UNTRUSTED" if signed else "REVIEW_REQUIRED",
         "blocking":True,"required":"24 genuine component rights decisions with training permission and evidence"},
        {"id":"semantics_16","status":"SIGNED_DECISIONS_UNTRUSTED" if signed else "REVIEW_REQUIRED",
         "blocking":True,"required":"16 genuine exact-row semantic decisions including mixed-language Floyd readability"},
        {"id":"reviewer_trust","status":"NOT_ESTABLISHED","blocking":True,
         "required":"Maintainer enrolls verified human role keys; independent trust pin, UTC date and revocation procedure"},
        {"id":"canonical_and_parent_rights","status":"NOT_ESTABLISHED","blocking":True,
         "required":"Review canonical training corpus and historical parent lineage/rights separately"},
        {"id":"experiment_approval","status":"NOT_ESTABLISHED","blocking":True,
         "required":"Approve exact arm/seed contracts and AdamW/LR proposal, compute mismatch and stop rules"},
        {"id":"environment_lock","status":"NOT_ESTABLISHED","blocking":True,
         "required":"Approve reproducible runtime, wheel and image digests"},
        {"id":"parent_initial_state","status":"NOT_ESTABLISHED","blocking":True,
         "required":"Establish approved parent config and initial tensor evidence without substituting weights"},
        {"id":"production_adapter","status":"NOT_ESTABLISHED","blocking":True,
         "required":"Review actual seed/model/optimizer/trace binding and fail-closed production entry point"},
        {"id":"validation_protocol","status":"NOT_FROZEN","blocking":True,
         "required":"Freeze identical validation rows, selection rules and metrics before training"},
        {"id":"test_protocol","status":"NOT_FROZEN","blocking":True,
         "required":"Freeze final test rows/protocol; forbid selection on TEST"},
        {"id":"independent_benchmark","status":"NOT_ESTABLISHED","blocking":True,
         "required":"Issue #36: 5-12 genuinely independent licensed tasks, two real reviewers, exact frozen suite"},
        {"id":"explicit_training_grant","status":"NOT_AUTHORIZED","blocking":True,
         "required":"Separate reviewed admission mechanism and explicit scoped grant; no allow path in f3"},
    ]


def build(args):
    inv = rights.inventory(rights.read_report(args.refinement))
    provenance = readiness.read_archive(args.provenance, readiness.PROVENANCE)
    summary = readiness.verify_provenance(provenance, inv)
    ready = pinned_report(args.readiness, READINESS)
    contract = f2.read_f1(args.contract)
    runtime = pinned_report(args.runtime, F2)
    tech = verify_technical(contract, runtime, ready, inv)
    values = [getattr(args,k,None) for k in ("packet","evidence_dir","policy",
                            "expected_policy_sha256","envelope","as_of")]
    require(all(v is None for v in values) or all(v is not None for v in values),
            "Incomplete private review inputs")
    review = private_review(inv, **dict(zip(("packet","evidence_dir","policy",
                           "expected_policy_sha256","envelope","as_of"),values))) if values[0] is not None else None
    gates = gate_rows(review)
    return {"schema":"sagallm-curriculum-admission-audit-v1",
        "status":"AUDIT_COMPLETE_TRAINING_BLOCKED",
        "membership_sha256":rights.MEMBERSHIP,
        "evidence":{"f1":{"artifact_id":f2.ARTIFACT,"run_id":f2.RUN,"zip_sha256":f2.ZIP_SHA,
                         "report_sha256":f2.REPORT_SHA},
                    "f2":{"artifact_id":F2[0],"run_id":F2[1],"zip_sha256":F2[3],"report_sha256":F2[5]},
                    "readiness":{"artifact_id":READINESS[0],"run_id":READINESS[1],
                                 "zip_sha256":READINESS[3],"report_sha256":READINESS[5]},
                    "refinement":{"artifact_id":rights.ARTIFACT,"run_id":rights.RUN,
                                  "zip_sha256":rights.ZIP_SHA,"report_sha256":rights.JSON_SHA},
                    "provenance":{"artifact_id":readiness.PROVENANCE[0],
                                  "zip_sha256":readiness.PROVENANCE[2]}},
        "technical":tech,"archived_review_counts":summary["counts"],
        "private_review":review if review is not None else {"status":"NOT_SUBMITTED_TO_AUDIT"},
        "gates":gates,"blocking_count":sum(g["blocking"] for g in gates),
        "training_admission":"NOT_AUTHORIZED","training_performed":False,
        "weights_loaded":False,"test_scoring":False,"java_executed":False,
        "independent_evaluation":"NOT_RUN","model_selection_permitted":False,
        "dataset_published":False,"issue_22":"OPEN_NOT_RESOLVED"}


def require_training_admission():
    raise ValueError(DENIAL)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("refinement","provenance","readiness","contract","runtime","output"):
        p.add_argument("--"+name,type=Path,required=True)
    for name in ("packet","evidence-dir","policy","envelope"):
        p.add_argument("--"+name,type=Path)
    p.add_argument("--expected-policy-sha256")
    p.add_argument("--as-of")
    p.add_argument("--require-executable",action="store_true")
    a=p.parse_args()
    if a.require_executable:
        raise SystemExit(DENIAL)
    result=build(a)
    with a.output.open("xb") as f:
        f.write(pilot.serialized(result))
    print("Admission audit BLOCKED:",result["blocking_count"],"blocking gates")


if __name__=="__main__":
    main()
