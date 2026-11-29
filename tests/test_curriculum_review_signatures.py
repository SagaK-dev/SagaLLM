"""Synthetic keys and decisions only; never human or legal approval."""
import base64
from copy import deepcopy
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from sagallm import java_curriculum_rights as rights
from sagallm import java_curriculum_review_signatures as auth


def b64(raw):
    return base64.b64encode(raw).decode("ascii")


def fake_inventory():
    return {"membership_sha256":rights.MEMBERSHIP,
            "components":[{"id":"test-component-"+str(i)} for i in range(24)],
            "rows":[{"id":"test-row-"+str(i),"candidate_row_sha256":format(i,"064x")}
                    for i in range(16)]}


@unittest.skipUnless(shutil.which("openssl"),"OpenSSL required for signature tests")
class SignatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.root=Path(cls.tmp.name)
        cls.policy={"schema":auth.POLICY_SCHEMA,"membership_sha256":rights.MEMBERSHIP,
                    "valid_from":"2026-01-01","valid_until":"2026-12-31","reviewers":[]}
        for name,role in (("test-rights","rights"),("test-semantics","semantics")):
            key=cls.root/(name+".pem")
            subprocess.run(["openssl","genpkey","-algorithm","ED25519","-out",str(key)],
                           check=True,capture_output=True)
            pub=subprocess.check_output(["openssl","pkey","-in",str(key),"-pubout","-outform","DER"])
            cls.policy["reviewers"].append({"reviewer":name,"role":role,
                                           "public_key_der_b64":b64(pub)})
        cls.pin=rights.sha(auth.canonical(cls.policy))
        cls.evidence=b"SYNTHETIC TEST ONLY. NOT A REAL REVIEW."
        (cls.root/"fixture.txt").write_bytes(cls.evidence)
        archive=os.environ.get("SAGA_REVIEW_SIGNATURE_REFINEMENT")
        cls.inv=rights.inventory(rights.read_report(archive)) if archive else fake_inventory()
        cls.packet=rights.review_template(cls.inv)
        for role in auth.ROLES:
            for item in cls.packet[role]:
                item.update({"decision":"APPROVE","reviewer":"test-"+role,
                             "review_date":"2026-03-01",
                             "evidence":{"filename":"fixture.txt","sha256":rights.sha(cls.evidence)}})
                if role=="rights":
                    item.update({"creator":"synthetic fixture",
                                 "license_or_permission":"TEST ONLY",
                                 "scopes":{k:k=="training" for k in rights.SCOPES}})
                else:
                    item["rationale"]="Synthetic fixture; no human decision"
        cls.envelope=cls.sign(cls.packet,cls.pin)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def sign(cls,packet,pin):
        entries=[]
        for role in auth.ROLES:
            name="test-"+role
            msg=cls.root/"message.bin"
            msg.write_bytes(auth.signing_message(packet,pin,name,role))
            sig=subprocess.check_output(["openssl","pkeyutl","-sign","-rawin",
                "-inkey",str(cls.root/(name+".pem")),"-in",str(msg)])
            entries.append({"reviewer":name,"signature_b64":b64(sig)})
        return {"schema":auth.SIGNATURE_SCHEMA,"policy_sha256":pin,
                "packet_sha256":rights.sha(auth.canonical(packet)),"signatures":entries}

    def check(self,packet=None,policy=None,pin=None,envelope=None,as_of="2026-11-29"):
        return auth.verify_packet(self.inv,self.packet if packet is None else packet,self.root,
            self.policy if policy is None else policy,self.pin if pin is None else pin,
            self.envelope if envelope is None else envelope,as_of)

    def test_real_signatures_still_block_training(self):
        result=self.check()
        self.assertEqual(result["verified_signatures"],2)
        self.assertEqual(result["training_admission"],"NOT_AUTHORIZED")
        self.assertEqual(result["human_identity_and_legal_authority"],
                         "NOT_ESTABLISHED_BY_CRYPTOGRAPHY")
        with self.assertRaisesRegex(ValueError,"NOT_AUTHORIZED"):
            rights.require_training_admission(self.inv,self.packet,self.root)

    def test_wrong_pin(self):
        with self.assertRaisesRegex(ValueError,"Untrusted policy digest"):
            self.check(pin="0"*64)

    def test_swapped_signature(self):
        e=deepcopy(self.envelope)
        e["signatures"][0]["signature_b64"]=e["signatures"][1]["signature_b64"]
        with self.assertRaisesRegex(ValueError,"Invalid review signature"):
            self.check(envelope=e)

    def test_packet_mutation_with_forged_envelope_hash(self):
        p=deepcopy(self.packet)
        p["semantics"][0]["rationale"]="changed"
        e=deepcopy(self.envelope)
        e["packet_sha256"]=rights.sha(auth.canonical(p))
        with self.assertRaisesRegex(ValueError,"Invalid review signature"):
            self.check(packet=p,envelope=e)

    def test_missing_or_duplicate_signer(self):
        for entries in (self.envelope["signatures"][:1],
                        [self.envelope["signatures"][0]]*2):
            e=deepcopy(self.envelope)
            e["signatures"]=entries
            with self.assertRaises(ValueError):
                self.check(envelope=e)

    def test_rejected_or_pending_decision(self):
        for decision in ("REJECT","PENDING"):
            p=deepcopy(self.packet)
            if decision=="PENDING":
                p["rights"][0]=rights.review_template(self.inv)["rights"][0]
            else:
                p["rights"][0]["decision"]=decision
            with self.assertRaisesRegex(ValueError,"Incomplete or rejected"):
                self.check(packet=p,envelope=self.sign(p,self.pin))

    def test_role_separation(self):
        p=deepcopy(self.packet)
        p["semantics"][0]["reviewer"]="test-rights"
        with self.assertRaisesRegex(ValueError,"decision role"):
            self.check(packet=p,envelope=self.sign(p,self.pin))

    def test_reused_key_rejected_even_with_pinned_policy(self):
        p=deepcopy(self.policy)
        p["reviewers"][1]["public_key_der_b64"]=p["reviewers"][0]["public_key_der_b64"]
        with self.assertRaisesRegex(ValueError,"Key reused"):
            self.check(policy=p,pin=rights.sha(auth.canonical(p)))

    def test_expired_policy_and_future_review(self):
        with self.assertRaisesRegex(ValueError,"validity interval"):
            self.check(as_of="2027-01-01")
        with self.assertRaisesRegex(ValueError,"Review date outside"):
            self.check(as_of="2026-02-01")

    def test_evidence_tampering(self):
        path=self.root/"fixture.txt"
        try:
            path.write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError,"Evidence digest mismatch"):
                self.check()
        finally:
            path.write_bytes(self.evidence)

    def test_signature_base64_validation(self):
        e=deepcopy(self.envelope)
        e["signatures"][0]["signature_b64"]="!"*88
        with self.assertRaisesRegex(ValueError,"Invalid base64"):
            self.check(envelope=e)


class ParsingTests(unittest.TestCase):
    def test_duplicate_and_nonfinite_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"packet.json"
            for raw in ('{"a":1,"a":2}','{"a":NaN}'):
                p.write_text(raw)
                with self.assertRaises(ValueError):
                    auth.read_json(p)


if __name__=="__main__":
    unittest.main()
