"""Blocked, metadata-only design for a matched-budget curriculum pilot."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from scripts import audit_curriculum_training_readiness as readiness
from sagallm import java_curriculum_rights as rights

RUN = 46214116857
ARTIFACT = 15291041683
ZIP_SIZE = 1589
ZIP_SHA = "b32a0a29af84bb6bc52c136505716a2fc512247caef216f8f06d02bb802ec6c5"
REPORT_SHA = "6689c8f776bdf6900a27707d5062ff6b2b9360b19b72b9f74171d2263d7f0401"
PARENT = "8d4c0b4aa460325cfe2286568a71e4524dfe1cbf"
MEMBER = "curriculum-pretraining-readiness.json"
SEEDS = (17, 29, 43)
STEPS = 64
BATCH = 4
SLOTS = STEPS * BATCH
require = rights.require


def serialized(obj):
    return (json.dumps(obj, sort_keys=True, indent=2) + "\n").encode("utf-8")


def digest(obj):
    return hashlib.sha256(serialized(obj)).hexdigest()


def verify_previous(path, replay):
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and
            path.stat().st_size == ZIP_SIZE, "Readiness archive size/path drift")
    raw = path.read_bytes()
    require(rights.sha(raw) == ZIP_SHA, "Readiness archive digest drift")
    with zipfile.ZipFile(path) as z:
        require(z.namelist() == [MEMBER], "Readiness member set drift")
        info = z.getinfo(MEMBER)
        require(not info.is_dir() and not info.flag_bits & 1 and
                0 < info.file_size <= 16384, "Readiness member bounds drift")
        raw = z.read(info)
    require(rights.sha(raw) == REPORT_SHA, "Readiness member digest drift")
    require(raw == serialized(replay), "Readiness replay differs")
    return json.loads(raw)


def slot_plan(row_digests, seed):
    """Abstract positions only; canonical slots are not actual dataset rows."""
    require(type(seed) is int and seed in SEEDS, "Unregistered seed")
    require(len(row_digests) == 16 and len(set(row_digests)) == 16 and
            all(isinstance(x, str) and rights.SHA.fullmatch(x) for x in row_digests),
            "Candidate membership shape")
    # Rank by a domain-separated hash; ordering is independent of input order.
    ordered = sorted(row_digests, key=lambda x: (
        rights.sha(("sagallm-pilot-v1:" + str(seed) + ":" + x).encode()), x))
    # One replacement per 16 slots; offset varies by seed and block.
    positions = [16*i + (seed + i*5) % 16 for i in range(16)]
    replacements = dict(zip(positions, ordered))
    control = [{"canonical_slot": i} for i in range(SLOTS)]
    treatment = [{"candidate_sha256": replacements[i]} if i in replacements
                 else {"canonical_slot": i} for i in range(SLOTS)]
    require(len(control) == len(treatment) == SLOTS and
            len({p//BATCH for p in positions}) == 16, "Schedule budget drift")
    return {"seed": seed, "planned_updates_per_arm": STEPS,
            "planned_slots_per_arm": SLOTS, "shared_canonical_slots": SLOTS-16,
            "control_only_canonical_slots": 16, "treatment_candidate_slots": 16,
            "candidate_repetitions": 1, "replacement_positions": positions,
            "control_abstract_schedule_sha256": digest(control),
            "treatment_abstract_schedule_sha256": digest(treatment),
            "candidate_order_sha256": digest(ordered),
            "schedule_scope": "ABSTRACT_SLOTS_NOT_ACTUAL_EXPOSURE"}


def build_plan(previous, inv):
    require(previous.get("status") == "BLOCKED_REVIEW_AND_AUTHORIZATION_REQUIRED"
            and previous.get("training_admission") == "NOT_AUTHORIZED"
            and previous.get("candidate_rows") == 16
            and previous.get("pending_rights") == 24
            and previous.get("pending_semantic") == 16
            and previous.get("membership_sha256") == rights.MEMBERSHIP
            and previous.get("context") == 384
            and all(previous.get(k) is False for k in
                    ("training_performed", "weights_loaded", "dataset_published",
                     "heldout_scoring", "model_selection_permitted")),
            "Blocked readiness scope drift")
    require(inv.get("membership_sha256") == rights.MEMBERSHIP and
            inv.get("training_admission") == "NOT_AUTHORIZED",
            "Inventory scope drift")
    rows = [row["candidate_row_sha256"] for row in inv["rows"]]
    require(len(rows) == 16 and rights.sha(
        rights.original.canonical(sorted(rows))) == rights.MEMBERSHIP,
        "Exact candidate membership drift")
    return {"schema": "sagallm-controlled-curriculum-pilot-design-v1",
            "status": "DRAFT_BLOCKED_NOT_EXECUTABLE",
            "readiness_evidence": {"run_id": RUN, "artifact_id": ARTIFACT,
                "commit_sha": PARENT, "zip_sha256": ZIP_SHA, "json_sha256": REPORT_SHA},
            "membership_sha256": rights.MEMBERSHIP,
            "design": {"context": 384, "batch_size": BATCH, "seeds": list(SEEDS),
                "arms": ["frozen_parent_baseline", "canonical_only_control",
                         "canonical_with_replacement_treatment"],
                "comparison": "MATCHED_UPDATE_AND_EXAMPLE_SLOT_BUDGET",
                "supervised_token_budget": "NOT_MATCHED_OR_MEASURED",
                "evaluation": "LOCK_IDENTICAL_ROWS_BEFORE_SCORING",
                "model_selection": "VALIDATION_ONLY_NO_TEST_SELECTION",
                "plans": [slot_plan(rows, seed) for seed in SEEDS]},
            "unfrozen_inputs": {"parent_checkpoint_sha256": None,
                "tokenizer_sha256": None, "canonical_manifest_sha256": None,
                "canonical_schedule_mapping_sha256": None,
                "optimizer_and_lr_schedule_sha256": None,
                "validation_membership_sha256": None,
                "test_membership_sha256": None, "environment_lock_sha256": None,
                "trusted_review_authorization_sha256": None},
            "inherited_blockers": previous["blockers"],
            "actual_exposure": "NOT_RUN", "training_admission": "NOT_AUTHORIZED",
            "training_performed": False, "weights_loaded": False,
            "dataset_published": False, "heldout_scoring": False,
            "java_executed": False, "model_selection_permitted": False,
            "independent_evaluation": "NOT_RUN", "issue_22": "OPEN_NOT_RESOLVED"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("refinement", "provenance", "reference", "boundary", "repo", "readiness"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--require-executable", action="store_true")
    a = p.parse_args()
    replay = readiness.build(a.refinement, a.provenance, a.reference, a.boundary, a.repo)
    previous = verify_previous(a.readiness, replay)
    inv = rights.inventory(rights.read_report(a.refinement))
    report = build_plan(previous, inv)
    if a.output:
        with a.output.open("xb") as f:
            f.write(serialized(report))
    print(json.dumps(report, sort_keys=True))
    if a.require_executable:
        raise SystemExit("Pilot BLOCKED: design is not training authorization")


if __name__ == "__main__":
    main()
