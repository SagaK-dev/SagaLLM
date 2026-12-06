"""Generate exact private review worksheets without loading any checkpoint."""
import argparse
import os
from pathlib import Path

from sagallm import java_curriculum_rights as rights
from scripts.audit_curriculum_final_preflight import review_materials
from scripts.audit_curriculum_pilot_design import serialized


def write_private(path, value):
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,"wb") as f:
        f.write(serialized(value))


def prepare(refinement, output):
    inv=rights.inventory(rights.read_report(refinement))
    materials=review_materials(inv)
    output=Path(output)
    output.mkdir(mode=0o700)
    write_private(output/"review-submission.json",materials["packet"])
    write_private(output/"semantic-worksheets.json",materials["semantic_worksheets"])
    write_private(output/"rights-components.json",materials["rights_components"])
    (output/"evidence").mkdir(mode=0o700)
    return {"rights_pending":len(materials["packet"]["rights"]),
            "semantics_pending":len(materials["packet"]["semantics"]),
            "training_admission":"NOT_AUTHORIZED"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--refinement",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    print(prepare(a.refinement,a.output))


if __name__=="__main__":
    main()
