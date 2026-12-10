"""Ephemeral synthetic Ed25519 keys; no genuine grant or enrolled reviewers."""
import base64
from copy import deepcopy
from pathlib import Path
import subprocess
import tempfile
import unittest

from sagallm import curriculum_training_grant as g
from sagallm import curriculum_grant_reservation as reservation
from sagallm.curriculum_production_adapter import TrainingNotAuthorized


class GrantTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        keys={}
        for role in g.ROLES:
            key=self.root/(role+".pem")
            subprocess.run(["openssl","genpkey","-algorithm","ED25519","-out",str(key)],
                           check=True,capture_output=True)
            der=subprocess.check_output(["openssl","pkey","-in",str(key),"-pubout","-outform","DER"])
            keys[role]=base64.b64encode(der).decode("ascii")
        self.policy={"schema":g.POLICY_SCHEMA,"valid_from":"2026-12-01","valid_until":"2026-12-31","keys":keys}
        self.pin=g.digest(g.canonical(self.policy))
        self.evidence={k:g.digest(k.encode()) for k in g.EVIDENCE}
        self.grant={"schema":g.GRANT_SCHEMA,"request_sha256":"a"*64,"contract_sha256":"b"*64,
                    "evidence":self.evidence.copy(),"valid_from":"2026-12-10","valid_until":"2026-12-12",
                    "purpose":"ONE_PINNED_64_UPDATE_PILOT","decision":"APPROVE_EXACT_SCOPE"}
        sigs={}
        for role in g.ROLES:
            msg=self.root/(role+".msg")
            msg.write_bytes(g.signing_message(self.grant,self.pin,role))
            sig=subprocess.check_output(["openssl","pkeyutl","-sign","-rawin","-inkey",
                        str(self.root/(role+".pem")),"-in",str(msg)])
            sigs[role]=base64.b64encode(sig).decode("ascii")
        self.envelope={"policy_sha256":self.pin,"grant_sha256":g.digest(g.canonical(self.grant)),
                       "signatures":sigs}

    def verify(self,**kw):
        args={"trusted_policy_sha256":self.pin,"expected_request_sha256":"a"*64,
              "expected_contract_sha256":"b"*64,"expected_evidence":self.evidence,
              "trusted_as_of":"2026-12-10"}
        args.update(kw)
        return g.verify_grant(self.grant,self.envelope,self.policy,**args)

    def test_two_valid_synthetic_signatures_are_not_admission(self):
        result=self.verify()
        self.assertEqual(result["verified_roles"],list(g.ROLES))
        self.assertEqual(result["training_admission"],"NOT_AUTHORIZED")

    def test_wrong_scope_expired_or_untrusted_policy(self):
        for kw in ({"expected_contract_sha256":"c"*64},{"trusted_as_of":"2026-12-13"},
                   {"trusted_policy_sha256":"d"*64},{"expected_evidence":{}}):
            with self.assertRaises(ValueError):
                self.verify(**kw)

    def test_signature_tampering_rejected(self):
        self.envelope["signatures"]["maintainer"]=base64.b64encode(bytes(64)).decode()
        with self.assertRaises(ValueError):
            self.verify()

    def test_single_role_and_reused_key_rejected(self):
        del self.envelope["signatures"]["experiment_reviewer"]
        with self.assertRaises(ValueError):
            self.verify()
        self.policy["keys"]["experiment_reviewer"]=self.policy["keys"]["maintainer"]
        self.pin=g.digest(g.canonical(self.policy))
        with self.assertRaisesRegex(ValueError,"distinct"):
            self.verify()

    def reserve(self,revocations,ledger,**kwargs):
        args={"trusted_policy_sha256":self.pin,"expected_request_sha256":"a"*64,
              "expected_contract_sha256":"b"*64,"expected_evidence":self.evidence,
              "trusted_as_of":"2026-12-10",
              "expected_revocation_sha256":g.digest(g.canonical(revocations))}
        args.update(kwargs)
        return reservation.verify_and_reserve_local(self.grant,self.envelope,self.policy,
                                                    revocations,ledger,**args)

    def revocations(self):
        return {"schema":"sagallm-curriculum-revocations-v1","as_of":"2026-12-10",
                "revoked_policies":[],"revoked_grants":[]}

    def test_reservation_cannot_be_reused_or_authorize(self):
        ledger=self.root/"ledger"
        ledger.mkdir(mode=0o700)
        receipt=self.reserve(self.revocations(),ledger)
        self.assertEqual(receipt["training_admission"],"NOT_AUTHORIZED")
        self.assertEqual(len(list(ledger.iterdir())),1)
        with self.assertRaises(FileExistsError):
            self.reserve(self.revocations(),ledger)

    def test_revocation_pin_and_freshness_reject_before_writing(self):
        ledger=self.root/"ledger";ledger.mkdir(mode=0o700)
        rev=self.revocations()
        with self.assertRaisesRegex(ValueError,"Untrusted revocation"):
            self.reserve(rev,ledger,expected_revocation_sha256="0"*64)
        rev["as_of"]="2026-12-09"
        with self.assertRaisesRegex(ValueError,"Stale revocation"):
            self.reserve(rev,ledger)
        rev=self.revocations()
        rev["revoked_grants"]=[self.envelope["grant_sha256"]]
        with self.assertRaisesRegex(ValueError,"revoked"):
            self.reserve(rev,ledger)
        self.assertEqual(list(ledger.iterdir()),[])

    def test_public_reservation_denies_before_access(self):
        class Trap:
            def __fspath__(self):
                raise AssertionError("ledger touched")
        with self.assertRaises(TrainingNotAuthorized):
            reservation.reserve_production_grant(ledger=Trap())

    def test_existing_empty_marker_is_never_reclaimed(self):
        ledger=self.root/"ledger";ledger.mkdir(mode=0o700)
        key=g.digest(g.canonical({"request_sha256":"a"*64,"contract_sha256":"b"*64}))
        marker=ledger/(key+".json");marker.touch(mode=0o600)
        with self.assertRaises(FileExistsError):
            self.reserve(self.revocations(),ledger)
        self.assertEqual(marker.read_bytes(),b"")

if __name__=="__main__":
    unittest.main()
