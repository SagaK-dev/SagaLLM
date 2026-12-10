"""Exercise the actual enrolled CLI/guard/engine with isolated synthetic fixtures.

Only test-local monkeypatches substitute historical identities, archive input
loaders and platform measurement. Never enroll a real release or use real rows.
No fixture keys, manifests, or output artifacts leave TemporaryDirectory.
"""
import base64
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import torch
from sagallm.model import SagaTransformer
from sagallm import curriculum_production_enrollment as e
from sagallm import curriculum_production_runtime as pr
from sagallm import curriculum_training_grant as g
from sagallm import curriculum_platform_lock as platform_lock
from sagallm import java_instruction_sft as sft
from sagallm.curriculum_runtime import (environment, seed_state, model_snapshot,
    profile_pin, contract_digest)
from sagallm.curriculum_pilot_engine import validation_pin
from sagallm.curriculum_update_trace import prepared_entry,plan_pin,verify_trace
from scripts import run_curriculum_production as entry
from scripts import audit_curriculum_integrated_rehearsal as fixture
from scripts import audit_curriculum_production_binding as binding
from scripts import audit_curriculum_f5_evidence as f4
from scripts import audit_curriculum_wheel_lock as wheels
from scripts import audit_curriculum_f6 as f6
from scripts.audit_curriculum_execution_contract import OPTIMIZER

NOW=1796889600  # 2026-12-10 08:00 UTC, fixed fixture clock


class EnrolledExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_interop_threads(1)
        torch.set_num_threads(1)
        torch.backends.mkldnn.enabled=False
        torch.set_default_dtype(torch.float32)
        torch.set_float32_matmul_precision("highest")
        torch.use_deterministic_algorithms(True)

    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.ledger=self.root/"ledger";self.ledger.mkdir(mode=0o700)
        self.output=self.root/"output";self.output.mkdir(mode=0o700)
        self.keys={}
        for role in (*g.ROLES,"revocation"):
            p=self.root/(role+".pem")
            subprocess.run(["openssl","genpkey","-algorithm","ED25519","-out",str(p)],
                           check=True,capture_output=True)
            der=subprocess.check_output(["openssl","pkey","-in",str(p),"-pubout","-outform","DER"])
            self.keys[role]=base64.b64encode(der).decode()
        torch.manual_seed(71)
        self.model=SagaTransformer(fixture.CFG)
        self.initial=model_snapshot(self.model)
        self.opt=torch.optim.AdamW(self.model.parameters(),lr=fixture.LR,betas=(0.9,0.999),
            eps=1e-8,weight_decay=0.01,amsgrad=False,maximize=False,foreach=False,
            fused=False,capturable=False,differentiable=False)
        self.groups,self.hashes=fixture.fixtures(17)
        self.val,self.val_ids=map(list,zip(*(fixture.fixture_row("enrolled-fixture-validation",0,j)
                                            for j in range(228))))
        plan=[prepared_entry(r,h,4)[0] for r,h in zip(self.groups,self.hashes)]
        self.c={"seed":17,"arm":pr.ARMS[1],"context":16,"device":"cpu","dtype":"float32",
                "tokenizer_vocab_size":32,"optimizer":deepcopy(OPTIMIZER),
                "per_update_lr":[fixture.LR]*64,"trace_plan":plan,"trace_plan_sha256":plan_pin(plan),
                "training_admission":"NOT_AUTHORIZED","parent_checkpoint_sha256":"a"*64,
                "tokenizer_sha256":"b"*64,"data_manifest_sha256":"c"*64}
        self.c["contract_sha256"]=contract_digest(self.c)
        self.profile={"schema":pr.SCHEMA,"scope":"PREPARATION_ONLY",
                "contract_sha256":self.c["contract_sha256"],"parent_checkpoint_sha256":"a"*64,
                "initial_model":self.initial,"rng":seed_state(17),"environment":environment(),
                "hardware_sha256":pr.hardware_pin(),"training_admission":"NOT_AUTHORIZED"}
        self.entries=[{"name":"fixture","version":"1","filename":"fixture-1-py3-none-any.whl",
                       "size":1,"sha256":"d"*64}]
        self.wheel_pins={"requirements.lock":wheels.lock_text(self.entries).encode(),
                        "wheels.json":f6.serialized({"schema":"sagallm-prospective-wheel-lock-v1",
                            "wheels":self.entries,"scope":"RESOLVED_PLATFORM_WHEELS_NOT_APPROVED_ENVIRONMENT"})}
        release=e.release_digest(Path(entry.__file__).resolve().parents[1])
        self.request={"schema":e.REQUEST_SCHEMA,"approval_request_sha256":"e"*64,
               "contract_sha256":self.c["contract_sha256"],"profile_sha256":profile_pin(self.profile),
               "validation_tensor_sha256":validation_pin(self.val,self.val_ids),
               "evaluation_proposal_sha256":"f"*64,"wheel_lock_sha256":e.digest(self.wheel_pins["requirements.lock"]),
               "release_sha256":release,"platform_measurement_sha256":"1"*64}
        self.policy={"schema":g.POLICY_SCHEMA,"valid_from":"2026-12-01","valid_until":"2026-12-31",
                     "keys":{r:self.keys[r] for r in g.ROLES}}
        self.manifest={"schema":e.SCHEMA,"scope":"PRODUCTION","request":self.request,
                      "policy":self.policy,"evidence":{k:e.digest(("fixture-"+k).encode()) for k in g.EVIDENCE},
                      "revocation_key_der_b64":self.keys["revocation"],
                      "revocation_path":str(self.root/"revocations.json"),"ledger_path":str(self.ledger),
                      "output_root":str(self.output),"release_sha256":release}
        policy_pin=e.digest(e.canonical(self.policy))
        self.grant={"schema":g.GRANT_SCHEMA,"request_sha256":e.digest(e.canonical(self.request)),
                    "contract_sha256":self.c["contract_sha256"],"evidence":self.manifest["evidence"],
                    "valid_from":"2026-12-10","valid_until":"2026-12-12",
                    "purpose":"ONE_PINNED_64_UPDATE_PILOT","decision":"APPROVE_EXACT_SCOPE"}
        self.envelope={"policy_sha256":policy_pin,"grant_sha256":e.digest(e.canonical(self.grant)),
                       "signatures":{r:self.sign(r,g.signing_message(self.grant,policy_pin,r)) for r in g.ROLES}}
        self.write("enrollment.json",self.manifest)
        self.write("grant.json",{"grant":self.grant,"envelope":self.envelope})
        self.write("profile.json",self.profile)
        self.revocation()
        self.args=SimpleNamespace(enrollment=self.root/"enrollment.json",grant=self.root/"grant.json",
                                  profile=self.root/"profile.json",f4=None,wheelhouse=None)

    def write(self,name,obj):
        (self.root/name).write_bytes(e.canonical(obj)+b"\n")

    def sign(self,role,message):
        p=self.root/"message.bin";p.write_bytes(message)
        return base64.b64encode(subprocess.check_output(["openssl","pkeyutl","-sign","-rawin",
                         "-inkey",str(self.root/(role+".pem")),"-in",str(p)])).decode()

    def revocation(self,revoked=False):
        body={"snapshot":{"schema":"sagallm-curriculum-revocations-v1","as_of":"2026-12-10",
                           "revoked_policies":[],"revoked_grants":[self.envelope["grant_sha256"]] if revoked else []},
              "issued_at":NOW-1,"expires_at":NOW+240,"sequence":2 if revoked else 1}
        self.write("revocations.json",{**body,"signature":self.sign("revocation",e.canonical(
            {"domain":e.REVOCATION_DOMAIN,"body":body}))})

    def load_fixture(self,args,*,selected_contract_sha256,capture):
        self.assertEqual(selected_contract_sha256,self.c["contract_sha256"])
        capture(self.model,self.opt,self.c,{},self.groups,self.hashes,self.val,self.val_ids,None,
                {"request_sha256":self.request["approval_request_sha256"]},
                {"proposal_sha256":self.request["evaluation_proposal_sha256"]})
        return {"prepared_groups":64,"production_optimizer_returns":0}

    def execute(self,*,revoke=False):
        original=e.DeploymentSession.check
        def check(session,stage,step):
            if revoke and stage=="before_optimizer" and step==0:
                self.revocation(True)
            return original(session,stage,step)
        with ExitStack() as stack:
            for module,attrs in (
                (e,{"ENROLLED_MANIFESTS":(e.digest(e.canonical(self.manifest)),)}),
                (pr,{"STATE":self.initial["state_sha256"],"TOPOLOGY":self.initial["topology_sha256"],
                     "PARAMETERS":self.initial["parameter_count"],"CONTEXT":16,"VOCABULARY":32,
                     "PARENT":"a"*64,"TOKENIZER":"b"*64,"MANIFEST":"c"*64})):
                stack.enter_context(patch.multiple(module,**attrs))
            stack.enter_context(patch.object(e.time,"time",return_value=NOW))
            stack.enter_context(patch.object(e.DeploymentSession,"check",check))
            stack.enter_context(patch.object(f4,"read_bundle",return_value=self.wheel_pins))
            stack.enter_context(patch.object(wheels,"inventory",return_value=self.entries))
            stack.enter_context(patch.object(wheels,"verify_installed"))
            stack.enter_context(patch.object(platform_lock,"verify_fresh",return_value={}))
            stack.enter_context(patch.object(binding,"build",side_effect=self.load_fixture))
            stack.enter_context(patch.object(sft,"encode_row",side_effect=lambda row,tok,ctx:row))
            stack.enter_context(patch.object(torch,"set_num_interop_threads",side_effect=lambda n:self.assertEqual(n,1)))
            return entry.run(self.args)

    def test_actual_enrolled_entry_completes_64_fixture_updates(self):
        result=self.execute()
        out=self.output/self.c["contract_sha256"]
        self.assertEqual(result["journal"]["optimizer_returns"],64)
        self.assertEqual(result["journal"]["rows"],320)
        self.assertEqual(result["journal"]["microbatches"],96)
        self.assertEqual(len(result["validation"]),5)
        self.assertEqual(result["lifecycle"]["checks"]["before_validation_batch"],285)
        self.assertEqual(result["lifecycle"]["checks"]["before_microbatch"],96)
        self.assertEqual(result["test_scoring"],"NOT_RUN")
        self.assertFalse(result["journal"]["authenticated_attestation"])
        self.assertEqual(len(list(out.glob("step-*.pt"))),5)
        self.assertEqual(len(list(self.ledger.iterdir())),1)
        self.assertEqual(json.loads((out/"complete.json").read_bytes()),result)
        self.assertEqual(verify_trace(out/"updates.jsonl",self.c["trace_plan"],
            contract_sha256=self.c["contract_sha256"],expected_lrs=self.c["per_update_lr"],
            runtime_sha256=self.request["profile_sha256"],
            reservation_sha256=result["lifecycle"]["reservation_sha256"])["optimizer_returns"],64)
        self.assertEqual(e.ENROLLED_MANIFESTS,())

    def test_actual_entry_revoked_before_optimizer(self):
        with patch.object(self.opt,"step",side_effect=AssertionError("optimizer forbidden")):
            with self.assertRaisesRegex(ValueError,"revoked"):
                self.execute(revoke=True)
        out=self.output/self.c["contract_sha256"]
        self.assertFalse((out/"complete.json").exists())
        self.assertTrue((out/"failed.json").exists())
        self.assertFalse(self.opt.state)
        self.assertEqual(len(list(self.ledger.iterdir())),1)
        self.assertEqual(e.ENROLLED_MANIFESTS,())


if __name__=="__main__":
    unittest.main()
