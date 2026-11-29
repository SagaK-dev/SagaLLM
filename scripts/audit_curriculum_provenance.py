"""Generate a pending review packet or validate privately supplied evidence.

Outputs metadata only. Do not upload completed human-review submissions or
permission documents to public CI artifacts.
"""
import argparse
import json
from pathlib import Path

from sagallm.java_curriculum_rights import (inventory, read_report, review_template,
    validate_submission, require_training_admission)


def write_json(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, sort_keys=True, indent=2, ensure_ascii=False)
        f.write("\n")


def read_submission(path):
    if not path.is_file() or path.is_symlink() or path.stat().st_size > 262144:
        raise ValueError("Missing or unsafe submission")
    def unique(pairs):
        result = {}
        for k, v in pairs:
            if k in result:
                raise ValueError("Duplicate JSON key")
            result[k] = v
        return result
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--refinement-zip", type=Path, required=True)
    p.add_argument("--floyd-proposal", action="store_true",
                   help="Use the unadopted Japanese wording measured in PR #121")
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--submission", type=Path)
    p.add_argument("--evidence-dir", type=Path)
    p.add_argument("--require-training-admission", action="store_true")
    a = p.parse_args()
    inv = inventory(read_report(a.refinement_zip))
    if a.floyd_proposal:
        from scripts.floyd_review_inventory import proposal_inventory
        inv = proposal_inventory(inv)
    if (a.submission is None) != (a.evidence_dir is None):
        p.error("Provide both submission and evidence-dir, or neither")
    packet = read_submission(a.submission) if a.submission else review_template(inv)
    assessment = validate_submission(inv, packet, a.evidence_dir or Path("."))
    if a.require_training_admission:
        require_training_admission(inv, packet, a.evidence_dir or Path("."))
    if a.output_dir:
        if a.submission:
            p.error("Private submission validation prints aggregate assessment only")
        a.output_dir.mkdir(parents=False, exist_ok=False)
        write_json(a.output_dir/"curriculum-provenance.json", inv)
        write_json(a.output_dir/"review-submission-template.json", packet)
        write_json(a.output_dir/"training-readiness.json", assessment)
    print(json.dumps(assessment, sort_keys=True))


if __name__ == "__main__":
    main()
