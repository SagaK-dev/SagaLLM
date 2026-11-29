"""M2.7-a: reconcile historical reference, technical and rights evidence.

A successful audit may still produce a blocked decision. It does not run
Java, load model weights, publish training data or authorize training.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import zipfile

from sagallm import java_curriculum_rights as rights
from sagallm import java_algorithm_curriculum as original
from sagallm.java_algorithm_compact_tasks import COMPACT_TASKS

# Exact metadata artifacts: archive ID, byte count, SHA-256, member pins.
REFERENCE = (15257146273, 6349,
    "32c05a5bebd649bd4043274c6fb3dafda0b5fd336879fe563d2d0998c6a907fd",
    {"algorithm-curriculum-report.json": (41960,
     "2622545876aec9d04e962521179de05a9656fc407d06e9d8b07cb41b21cd253d")})
BOUNDARY = (15258415001, 7015,
    "c51ac98265fb8a75f26b1d9e7ab7be54812be2d2cb82ca33ae8c4c1e2b06ea40",
    {"compact-contract-boundaries.json": (41917,
     "2a1a420092e3523e40ab06bfd3ff43a7013e24d5bcbd09e5bfc174c18ae33c8d")})
PROVENANCE = (15290548579, 8364,
    "94523fbefc0e8e7c5fd84bf71de5b8e3af3ecff6092aad00d0c86bca724466d8",
    {"curriculum-provenance.json": (60162,
     "024ce360c5cca14f615778cf4583ebffd76dacaa3f29284413c05a8bf32d6d1e"),
     "review-submission-template.json": (14148,
     "f5d633d6d57e58b8bde6748868a6f861fb1d94b5bdc81b797583a48aa11ea517"),
     "training-readiness.json": (319,
     "f8ce0b2d542e0d61aec06b885c9855f042bb3cabafe7e11426bb6be91a764a9b")})
# PR base/head snapshots, not authorship or first-creation attestations.
HISTORY = (
    (107, "java_algorithm_curriculum.py",
     "ffe4b1830c95c81c65022b3020ca4d0b56348725", None,
     "1810251f030099b5f68b937a9cb7cd811d5240e7", "1f50a65e65e18e69e566058b3f35f021564f6a0e"),
    (112, "java_algorithm_compact_tasks.py",
     "12c78986737f0787475e08dbeeb6fc0c43bbe38b", None,
     "8e29356d441e6c2d42214bae70f15e493c496746", "5e9d6e099b01f38b51b538daf21f71d4a3218142"),
    (114, "java_algorithm_clarified_tasks.py",
     "d4fa647b87598ac02344c9950658ed37928a57bd", None,
     "e2b830316baad835689644e3dbc0d96f02b3611c", "a32f68d25e37d3e929d2585a3c68500f0491f4a3"),
    (115, "java_algorithm_clarified_tasks.py",
     "e2b830316baad835689644e3dbc0d96f02b3611c", "a32f68d25e37d3e929d2585a3c68500f0491f4a3",
     "16f66a4c23da549ccb03c399f9d886c13ed50bbe", "831c37a483c7b32fdfd1838394e5d81420d0ab72"),
    (117, "java_algorithm_refined_tasks.py",
     "9ea69eae51b747f3042103992c7379c4767c9a14", None,
     rights.SNAPSHOT, "9c126ba4cf69d5f901bd4307f713a1b9000a8405"),
)

require = rights.require


def read_archive(path, pin):
    aid, size, digest, members = pin
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and path.stat().st_size == size
            and rights.sha(path.read_bytes()) == digest, "Archive pin mismatch: " + str(aid))
    result = {}
    with zipfile.ZipFile(path) as z:
        require(len(z.namelist()) == len(members) and set(z.namelist()) == set(members),
                "Member set drift")
        for name, (length, expected) in members.items():
            info = z.getinfo(name)
            require(not info.is_dir() and not info.flag_bits & 1 and info.file_size == length,
                    "Member bounds drift")
            raw = z.read(info)
            require(rights.sha(raw) == expected, "Member hash drift")
            result[name] = json.loads(raw)
    return result


def verify_provenance(bundle, inv):
    require(bundle["curriculum-provenance.json"] == inv, "Provenance regeneration drift")
    packet = rights.review_template(inv)
    require(bundle["review-submission-template.json"] == packet, "Pending review template drift")
    summary = rights.validate_submission(inv, packet, ".")
    require(bundle["training-readiness.json"] == summary
            and summary["counts"] == {"rights": {"PENDING":24}, "semantics":{"PENDING":16}}
            and summary["training_admission"] == "NOT_AUTHORIZED", "Rights readiness drift")
    return summary


def verify_references(ref, boundary, inv):
    require(ref["status"] == "FIXED_REFERENCE_CURRICULUM_VERIFIED"
            and ref["reference_compiles"] == 8 and ref["oracle_comparisons"] == 96
            and ref["heldout_role_assigned"] is False
            and boundary["status"] == "FIXED_REFERENCE_BOUNDARY_CHECKS_COMPLETE"
            and boundary["reference_compiles"] == 8 and boundary["boundary_comparisons"] == 80
            and boundary["distinct_boundary_inputs"] == 40 and boundary["heldout_scoring"] is False,
            "Reference report scope drift")
    for report in (ref, boundary):
        require(report["training_performed"] is False and report["model_generated_code_executed"] is False
                and report["independent_evaluation"] == "NOT_RUN"
                and report["rights_review"] == "REVIEW_REQUIRED"
                and report["model_selection_permitted"] is False, "Historical scope escalation")
    rows = list(original.rows())
    expected = [{"id":r["id"],"family":r["family"],"variant":r["variant"],"language":r["language"],
        "task_sha256":rights.sha(r["task"].encode()),"source_sha256":rights.sha(r["source"].encode()),
        "row_sha256":rights.sha(original.canonical(r))} for r in rows]
    require(ref["record_index"] == expected, "Original reference rows drift")
    current = {r["id"]:r for r in inv["rows"]}
    sources = {}
    compact_rows = {r["id"]:r for r in boundary["records"]}
    require(len(compact_rows) == len(boundary["records"]) == 16, "Compact binding coverage")
    for r, entry in zip(rows, expected):
        require(current[r["id"]]["original_task_sha256"] == entry["task_sha256"]
                and current[r["id"]]["source_sha256"] == entry["source_sha256"], "Current source lineage drift")
        key = (r["family"],r["variant"])
        require(key not in sources or sources[key] == entry["source_sha256"], "Bilingual reference drift")
        sources[key] = entry["source_sha256"]
        c = compact_rows.pop("algorithm-compact-v1-"+r["id"])
        task = COMPACT_TASKS.get(r["id"],r["task"])
        candidate = rights.candidate(r,task)
        candidate["id"] = c["id"]
        require(c["task_sha256"] == rights.sha(task.encode()) and c["source_sha256"] == sources[key]
                and c["candidate_row_sha256"] == rights.sha(original.canonical(candidate))
                and all(c[k] == r[k] for k in ("family","variant","language")), "Boundary row lineage drift")
    require(not compact_rows and len(sources)==8, "Reference coverage drift")
    original_inputs = {}
    seen = set()
    for r in ref["reference_results"]:
        key = (r["family"],r["variant"])
        require(key in sources and key not in seen and r["source_sha256"]==sources[key]
                and r["compile"]=="PASS", "Reference implementation drift")
        seen.add(key)
        cases = list(original.cases(key[0]))
        checks = []
        for i, stdin in enumerate(cases):
            out = rights.sha(original.oracle(key[0],stdin).encode())
            checks.append({"case":i,"stdin_sha256":rights.sha(stdin.encode()),
                           "expected_stdout_sha256":out,"actual_stdout_sha256":out})
        require(len(checks)==12 and r["checks"]==checks, "Historical oracle mismatch")
        original_inputs[key[0]] = {c["stdin_sha256"] for c in checks}
    require(seen==set(sources), "Reference missing implementation")
    seen = set()
    family_checks = {}
    for r in boundary["results"]:
        key=(r["family"],r["variant"])
        require(key in sources and key not in seen and r["source_sha256"]==sources[key]
                and r["compile"]=="PASS", "Boundary implementation drift")
        seen.add(key)
        checks = r["checks"]
        require(len(checks)==len({c["case"] for c in checks})==len({c["stdin_sha256"] for c in checks})==10,
                "Boundary case count drift")
        for c in checks:
            require(c["actual_stdout_sha256"]==c["expected_stdout_sha256"]
                    and all(rights.SHA.fullmatch(c[k]) for k in ("stdin_sha256","expected_stdout_sha256","actual_stdout_sha256"))
                    and c["stdin_sha256"] not in original_inputs[key[0]], "Boundary evidence drift")
        require(key[0] not in family_checks or family_checks[key[0]]==checks, "Boundary variant disagreement")
        family_checks[key[0]]=checks
    require(seen==set(sources) and len(family_checks)==4, "Boundary coverage drift")
    return {"status":"HISTORICAL_FIXED_REFERENCE_EVIDENCE_BOUND",
            "unique_sources":8,"historical_development_comparisons":96,
            "historical_boundary_comparisons":80,"fresh_java_execution":False}


def git(repo, *args, check=True):
    return subprocess.run(["git","-C",str(repo),*args], check=check, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15)


def verify_history(repo):
    result=[]
    for pr, name, base, base_blob, head, head_blob in HISTORY:
        path="src/sagallm/"+name
        for rev in (base,head):
            require(git(repo,"cat-file","-t",rev).stdout.strip()=="commit","History commit missing")
        require(git(repo,"merge-base","--is-ancestor",base,head,check=False).returncode==0
                and git(repo,"merge-base","--is-ancestor",head,rights.SNAPSHOT,check=False).returncode==0,
                "History ancestry mismatch")
        prior=git(repo,"rev-parse","--verify",base+":"+path,check=False)
        if base_blob is None:
            require(prior.returncode!=0,"Unexpected path at PR base")
        else:
            require(prior.returncode==0 and prior.stdout.strip()==base_blob,"Base blob drift")
        require(git(repo,"rev-parse","--verify",head+":"+path).stdout.strip()==head_blob,
                "Head blob drift")
        result.append({"pr":pr,"path":path,"base_commit":base,"base_blob":base_blob,
                       "head_commit":head,"head_blob":head_blob,
                       "observation":"PATH_ADDED_IN_PR_RANGE" if base_blob is None else "PATH_CHANGED_IN_PR_RANGE"})
    return result


def build(refinement, provenance, reference, boundary, repo):
    inv=rights.inventory(rights.read_report(refinement))
    summary=verify_provenance(read_archive(provenance,PROVENANCE),inv)
    historical=verify_references(read_archive(reference,REFERENCE)["algorithm-curriculum-report.json"],
        read_archive(boundary,BOUNDARY)["compact-contract-boundaries.json"],inv)
    history=verify_history(repo)
    return {"schema":"sagallm-curriculum-pretraining-readiness-v1",
        "status":"BLOCKED_REVIEW_AND_AUTHORIZATION_REQUIRED",
        "membership_sha256":rights.MEMBERSHIP,"context":384,"candidate_rows":16,
        "evidence_artifact_ids":[REFERENCE[0],BOUNDARY[0],rights.ARTIFACT,PROVENANCE[0]],
        "technical_fit":"PASS_PINNED_METADATA","historical_references":historical,
        "history_observations":history,"actual_authorship":"NOT_ESTABLISHED",
        "rights_review":summary["rights_review"],"semantic_review":summary["semantic_review"],
        "reviewer_authority":summary["reviewer_authority"],
        "pending_rights":24,"pending_semantic":16,
        "blockers":["COMPONENT_RIGHTS_24_PENDING","HUMAN_SEMANTIC_16_PENDING",
            "TRUSTED_REVIEWER_AUTHORIZATION_NOT_ESTABLISHED",
            "MIXED_LANGUAGE_FLOYD_READABILITY_UNRESOLVED",
            "APPROVED_CURRICULUM_TRAINING_ADAPTER_NOT_IMPLEMENTED",
            "INDEPENDENT_EVALUATION_AND_SEMANTIC_ISOLATION_NOT_ESTABLISHED"],
        "static_overlap":"ZERO_RECORDED_MATCHES_NOT_SEMANTIC_PROOF",
        "training_admission":"NOT_AUTHORIZED","training_performed":False,
        "weights_loaded":False,"dataset_published":False,"heldout_scoring":False,
        "independent_evaluation":"NOT_RUN","model_selection_permitted":False,
        "issue_22":"OPEN_NOT_RESOLVED"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("refinement","provenance","reference","boundary","repo"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--output",type=Path)
    p.add_argument("--require-ready",action="store_true")
    a=p.parse_args()
    report=build(a.refinement,a.provenance,a.reference,a.boundary,a.repo)
    if a.output:
        with a.output.open("x",encoding="utf-8") as f:
            json.dump(report,f,sort_keys=True,indent=2)
            f.write("\n")
    print(json.dumps(report,sort_keys=True))
    if a.require_ready:
        raise SystemExit("Curriculum release BLOCKED: review and authorization required")


if __name__=="__main__":
    main()
