"""Bind proposed pilot inputs and count prospective train-only token exposure.

No checkpoint deserialization, optimization, generated Java, or TEST encoding.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile
import zipfile

from sagallm import java_curriculum_rights as rights
from sagallm import java_diverse_corpus as corpus
from sagallm.java_instruction_sft import encode_row, interleaved_order
from sagallm.tokenization import load_tokenizer
from scripts import audit_curriculum_pilot_design as pilot
from scripts import audit_curriculum_training_readiness as readiness
from scripts import audit_v018_training as historical

require = rights.require
PILOT_ID = 15296432078
PILOT_RUN = 46227125064
PILOT_ZIP = "fa6526161cf110e16c92a7af0465df139219f63d28b1f683bcf0f259f8967601"
PILOT_JSON = "c4f2b294687c4bf3a22a3f386dbe02a2a4f67734f438fc9c9d62e4cf4ff74a9c"
PILOT_SIZE = 1912
PARENT_ID = 14743051466
PARENT_SIZE = 38142128
MEMBERS = {
    "java-context-model/java-sft-best.pt": historical.BEST,
    "java-context-model/java-sft-last.pt": historical.LAST,
    "java-context-model/tokenizer.json": historical.TOKENIZER,
    "java-context-model/train-report.json": historical.REPORT,
    "java-context-data/manifest.json": historical.DATA,
}


def verify_pilot(path, expected):
    bundle = readiness.read_archive(path, (PILOT_ID, PILOT_SIZE, PILOT_ZIP,
        {"curriculum-pilot-design.json": (len(pilot.serialized(expected)), PILOT_JSON)}))
    require(bundle["curriculum-pilot-design.json"] == expected,
            "Pilot replay mismatch")
    return expected


def parent_inputs(path, root):
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and path.stat().st_size == PARENT_SIZE,
            "Parent archive size/path drift")
    historical.audit_zip(path, historical.OUTPUT_ZIP, MEMBERS)
    with zipfile.ZipFile(path) as z:
        require(len(z.namelist()) == len(set(z.namelist())), "Duplicate parent member")
        def read(name, limit):
            m = z.getinfo(name)
            require(not m.flag_bits & 1 and 0 < m.file_size <= limit, "Unsafe member")
            raw = z.read(m)
            require(rights.sha(raw) == MEMBERS[name], "Member drift")
            return raw
        report = read("java-context-model/train-report.json", 1024*1024)
        historical.audit_report(report)
        tok = read("java-context-model/tokenizer.json", 8*1024*1024)
        manifest = read("java-context-data/manifest.json", 65536)
    tok_path = root/"tokenizer.json"
    with tok_path.open("xb") as f:
        f.write(tok)
    return tok_path, manifest


def row_hash(row):
    return rights.sha(rights.original.canonical(row))


def reconstruct_candidates(inv):
    index = {r["id"]:r for r in inv["rows"]}
    candidates = {}
    for record in rights.original.rows():
        rid = record["id"]
        entry = index.pop(rid)
        old = rights.clarified.PROPOSALS.get(rid, (
            rights.compact.COMPACT_TASKS.get(rid, record["task"]),))
        previous = rights.chosen(old, entry["previous_option"])
        options = rights.refined.REFINEMENTS.get(rid, (previous,))
        task = rights.chosen(options, entry["selected_option"])
        row = rights.candidate(record, task)
        h = row_hash(row)
        require(h == entry["candidate_row_sha256"] and h not in candidates,
                "Candidate reconstruction mismatch")
        candidates[h] = row
    require(not index and len(candidates)==16 and rights.sha(
        rights.original.canonical(sorted(candidates)))==rights.MEMBERSHIP,
        "Candidate membership drift")
    return candidates


def measure(row, tokenizer):
    enc = encode_row(row, tokenizer, 384)
    require(enc is not None, "Nonfitting train row")
    x, y = enc["x"], enc["y"]
    n = int((y != -100).sum().item())
    require(n == enc["response_tokens"] and 0 < n <= len(x) <= 384
            and len(x)==len(y) and int(y[-1])==tokenizer.SPECIAL["<eos>"]
            and bool((y[:-n] == -100).all().item())
            and bool((y[-n:] != -100).all().item()), "Response mask drift")
    return {"row_sha256":row_hash(row), "family":row["family"],
            "positions":len(x), "supervised":n}


def totals(items):
    require(len(items)==pilot.SLOTS, "Slot count mismatch")
    return {"slots":len(items), "supervised_tokens":sum(x["supervised"] for x in items),
            "sequence_positions":sum(x["positions"] for x in items),
            "padded_positions":sum(pilot.BATCH*max(x["positions"] for x in items[i:i+pilot.BATCH])
                                   for i in range(0,len(items),pilot.BATCH)),
            "family_count":len({x["family"] for x in items})}


def measured_schedule(rows, candidates, seed, abstract, tokenizer):
    order = interleaved_order(rows, seed)[:pilot.SLOTS]
    require(len(order)==len(set(order))==pilot.SLOTS, "Canonical sampling drift")
    control = [measure(rows[i],tokenizer) for i in order]
    require(len({x["row_sha256"] for x in control})==pilot.SLOTS, "Duplicate canonical row")
    ordered = sorted(candidates,key=lambda x:(
        rights.sha(("sagallm-pilot-v1:"+str(seed)+":"+x).encode()),x))
    require(pilot.digest(ordered)==abstract["candidate_order_sha256"],"Abstract order drift")
    positions = abstract["replacement_positions"]
    require(len(positions)==len(set(positions))==16 and
            all(type(p) is int and 0<=p<pilot.SLOTS for p in positions), "Replacement positions")
    slots = dict(zip(positions,ordered))
    abstract_treatment = [{"candidate_sha256":slots[i]} if i in slots else {"canonical_slot":i}
                          for i in range(pilot.SLOTS)]
    require(pilot.digest(abstract_treatment)==abstract["treatment_abstract_schedule_sha256"],
            "Abstract treatment drift")
    treatment = [measure(candidates[slots[i]],tokenizer) if i in slots else x
                 for i,x in enumerate(control)]
    require(not set(candidates)&{x["row_sha256"] for x in control} and
            len({x["row_sha256"] for x in treatment})==pilot.SLOTS,
            "Candidate collision or duplicate")
    ct,tt = totals(control),totals(treatment)
    return {"seed":seed,"control":ct,"treatment":tt,
            "delta_treatment_minus_control":{k:tt[k]-ct[k] for k in ct},
            "control_mapping_sha256":pilot.digest(control),
            "treatment_mapping_sha256":pilot.digest(treatment),
            "replacement_positions":positions,
            "shared_canonical_slots":sum(a==b for a,b in zip(control,treatment)),
            "actual_optimizer_exposure":"NOT_RUN"}


def build(args):
    replay = readiness.build(args.refinement,args.provenance,args.reference,args.boundary,args.repo)
    prior = pilot.verify_previous(args.readiness,replay)
    report = rights.read_report(args.refinement)
    inv = rights.inventory(report)
    design = verify_pilot(args.pilot,pilot.build_plan(prior,inv))
    candidates = reconstruct_candidates(inv)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        tok_path, historic_manifest = parent_inputs(args.parent,root)
        tokenizer=load_tokenizer(tok_path)
        data=root/"canonical"
        corpus.build_java_diverse_corpus(data)
        corpus.verify_java_diverse_corpus(data)
        require((data/"manifest.json").read_bytes()==historic_manifest,
                "Canonical manifest differs from historical bytes")
        rows = [json.loads(line) for line in (data/"train.jsonl").read_text(encoding="utf8").splitlines()]
        manifest=json.loads(historic_manifest)
        require(len(rows)==17080 and len({x["family"] for x in rows})==90,
                "Canonical TRAIN coverage drift")
        families={r["family"] for r in candidates.values()}
        require(not families & set().union(*(set(v["families"]) for v in manifest["files"].values())),
                "Exact family-name collision")
        recorded={r["selected"]["candidate_row_sha256"]:r["selected"] for r in report["rows"]}
        for h,row in candidates.items():
            m=measure(row,tokenizer)
            require(m["positions"]==recorded[h]["positions"] and
                    m["supervised"]==recorded[h]["supervised_tokens"],"Candidate token evidence drift")
        plans=[measured_schedule(rows,candidates,p["seed"],p,tokenizer)
               for p in design["design"]["plans"]]
        require(all(p["shared_canonical_slots"]==240 for p in plans),"Shared slot drift")
    return {"schema":"sagallm-curriculum-pilot-input-binding-v1",
            "status":"PINNED_INPUT_BYTES_AND_PROSPECTIVE_SCHEDULES_VERIFIED_BLOCKED",
            "membership_sha256":rights.MEMBERSHIP,
            "pilot":{"run_id":PILOT_RUN,"artifact_id":PILOT_ID,"zip_sha256":PILOT_ZIP,"json_sha256":PILOT_JSON},
            "proposed_parent":{"run_id":44994208434,"artifact_id":PARENT_ID,
                "run_commit":"c531d43d1d1d2e9da18a14045bfced3cfcaa2720",
                "zip_sha256":historical.OUTPUT_ZIP,"checkpoint_sha256":historical.BEST,
                "tokenizer_sha256":historical.TOKENIZER,"historical_manifest_sha256":historical.DATA,
                "verification":"OPAQUE_MEMBER_BYTES_ONLY"},
            "canonical_splits":{k:{"count":v["count"],"sha256":v["sha256"],
                "family_count":len(v["families"])} for k,v in manifest["files"].items()},
            "canonical_rights":"NOT_LEGALLY_REVIEWED","family_names_disjoint":True,
            "semantic_independence":"NOT_ESTABLISHED","candidate_selection":"PR120_MEMBERSHIP_PR121_NOT_ADOPTED",
            "prospective_schedules":plans,
            "canonical_schedule_mapping_sha256":pilot.digest(plans),
            "evaluation_scope":"STATIC_CANONICAL_SPLIT_IDENTITY_ONLY_NO_EVAL_ENCODING_OR_SCORING",
            "still_unfrozen":["optimizer_and_lr_schedule","validation_protocol_and_selection",
                "final_test_protocol_and_independence","environment_wheel_hash_lock","trusted_review_authorization"],
            "inherited_blockers":design["inherited_blockers"],
            "training_admission":"NOT_AUTHORIZED","weights_loaded":False,"training_performed":False,
            "dataset_published":False,"test_tokenization_or_scoring":False,"java_executed":False,
            "independent_evaluation":"NOT_RUN","model_selection_permitted":False,"issue_22":"OPEN_NOT_RESOLVED"}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("refinement","provenance","reference","boundary","repo","readiness","pilot","parent"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--require-executable",action="store_true")
    args=parser.parse_args()
    result=build(args)
    if args.output:
        with args.output.open("xb") as f:
            f.write(pilot.serialized(result))
    print(json.dumps(result,sort_keys=True))
    if args.require_executable:
        raise SystemExit("Input-bound pilot BLOCKED: training not authorized")


if __name__=="__main__":
    main()
