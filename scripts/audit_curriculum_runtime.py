"""Read-only verification of the hosted f1 contract archive and runtime metadata."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import zipfile

from sagallm.curriculum_runtime import environment, contract_digest
from sagallm.curriculum_update_trace import plan_pin
from sagallm.exposure_trace import digest, require
from scripts import audit_curriculum_execution_contract as f1
from scripts import audit_curriculum_pilot_design as pilot
from scripts import audit_v018_training as historical
from sagallm import java_curriculum_rights as rights

RUN = 47608919682
ARTIFACT = 15970118410
ZIP_SIZE = 127242
ZIP_SHA = "31ef339fefbaf27e1fa6fb58967edc0b2f8b4e8cff507143d2c220dd6a4dbcbb"
REPORT_SHA = "9bec9359400e7dc2f2c6f42ce2092455f391112fbc22888057696ed584f7a220"
MEMBER = "curriculum-execution-contract.json"


def read_f1(path):
    p = Path(path)
    require(p.is_file() and not p.is_symlink() and p.stat().st_size == ZIP_SIZE,
            "f1 archive size/path drift")
    with p.open("rb") as f:
        raw = f.read(ZIP_SIZE+1)
    require(len(raw)==ZIP_SIZE and digest(raw)==ZIP_SHA, "f1 archive digest drift")
    with zipfile.ZipFile(BytesIO(raw)) as z:
        require(z.namelist()==[MEMBER], "f1 archive member drift")
        info=z.getinfo(MEMBER)
        require(not info.is_dir() and not info.flag_bits & 1
                and 0<info.file_size<=2*1024*1024, "f1 member bounds drift")
        data=z.read(info)
    require(digest(data)==REPORT_SHA, "f1 report digest drift")
    obj=json.loads(data)
    require(data==pilot.serialized(obj), "f1 report serialization drift")
    return obj


def build(path):
    report=read_f1(path)
    require(report["schema"]=="sagallm-curriculum-execution-contract-v1"
            and report["status"]=="PROSPECTIVE_CONTRACTS_BLOCKED"
            and report["membership_sha256"]==rights.MEMBERSHIP
            and report["training_admission"]=="NOT_AUTHORIZED"
            and report["weights_loaded"] is False and report["training_performed"] is False,
            "f1 report scope drift")
    env=environment()
    contracts=report["contracts"]
    require([(c["seed"],c["arm"]) for c in contracts]==
            [(seed,arm) for seed in pilot.SEEDS for arm in f1.ARMS], "f1 identity coverage drift")
    records=[]
    for c in contracts:
        require(c["contract_sha256"]==contract_digest(c)
                and c["trace_plan_sha256"]==plan_pin(c["trace_plan"])
                and len(c["trace_plan"])==64 and c["per_update_lr"]==[0.00004]*64
                and c["parent_checkpoint_sha256"]==historical.BEST
                and c["tokenizer_sha256"]==historical.TOKENIZER
                and c["data_manifest_sha256"]==historical.DATA
                and c["optimizer"]==f1.OPTIMIZER and c["lr_schedule"]==f1.LR
                and c["device"]=="cpu" and c["dtype"]=="float32" and c["context"]==384
                and c["training_admission"]=="NOT_AUTHORIZED",
                "f1 contract drift")
        require(c["tokenizer_runtime_version"]==env["tokenizers"], "Tokenizer runtime version drift")
        records.append({"seed":c["seed"],"arm":c["arm"],
                        "contract_sha256":c["contract_sha256"],
                        "trace_plan_sha256":c["trace_plan_sha256"],
                        "planned_updates":64,
                        "historical_initial_tensor_digest":"NOT_ESTABLISHED",
                        "actual_runtime_binding":"NOT_RUN"})
    return {"schema":"sagallm-curriculum-runtime-audit-v1",
            "status":"PINNED_CONTRACTS_VERIFIED_RUNTIME_ADMISSION_BLOCKED",
            "source":{"run_id":RUN,"artifact_id":ARTIFACT,"zip_sha256":ZIP_SHA,
                      "report_sha256":REPORT_SHA},
            "observed_environment":env,"contracts":records,
            "environment_lock":"NOT_ESTABLISHED",
            "historical_checkpoint_loaded":False,"training_performed":False,
            "training_admission":"NOT_AUTHORIZED","independent_evaluation":"NOT_RUN",
            "issue_22":"OPEN_NOT_RESOLVED"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--contract",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--require-executable",action="store_true")
    a=p.parse_args()
    if a.require_executable:
        raise SystemExit("Runtime audit BLOCKED: training not authorized")
    report=build(a.contract)
    with a.output.open("xb") as f:
        f.write(pilot.serialized(report))
    print("Verified blocked f1 contracts:",len(report["contracts"]))


if __name__=="__main__":
    main()
