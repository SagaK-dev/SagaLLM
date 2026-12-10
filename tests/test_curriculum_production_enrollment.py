"""Trust boundary tests with ephemeral keys, never actual production enrollment."""
import base64
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sagallm import curriculum_production_enrollment as e
from sagallm.curriculum_production_adapter import TrainingNotAuthorized
from scripts import run_curriculum_production as entry

NOW=int(datetime(2026,12,10,8,0,tzinfo=timezone.utc).timestamp())


class EnrollmentTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.key=self.root/"revocation.pem"
        subprocess.run(["openssl","genpkey","-algorithm","ED25519","-out",str(self.key)],
                       check=True,capture_output=True)
        der=subprocess.check_output(["openssl","pkey","-in",str(self.key),"-pubout","-outform","DER"])
        self.public=base64.b64encode(der).decode()

    def envelope(self,seq=1,issued=NOW-1,expires=NOW+120):
        body={"snapshot":{"schema":"sagallm-curriculum-revocations-v1","as_of":"2026-12-10",
                         "revoked_policies":[],"revoked_grants":[]},
              "issued_at":issued,"expires_at":expires,"sequence":seq}
        p=self.root/"message.bin"
        p.write_bytes(e.canonical({"domain":e.REVOCATION_DOMAIN,"body":body}))
        sig=subprocess.check_output(["openssl","pkeyutl","-sign","-rawin","-inkey",
                                     str(self.key),"-in",str(p)])
        return {**body,"signature":base64.b64encode(sig).decode()}

    def test_unenrolled_public_entry_denies_before_input_access(self):
        with patch.object(e,"ENROLLED_MANIFESTS",()),patch.object(entry,"load_enrollment",
                side_effect=AssertionError("path touched")):
            with self.assertRaises(TrainingNotAuthorized):
                entry.run(SimpleNamespace())
        with patch.object(e,"ENROLLED_MANIFESTS",()),patch.object(e,"read_json",
                side_effect=AssertionError("path touched")):
            with self.assertRaises(TrainingNotAuthorized):
                e.load_enrollment(None)

    def test_caller_manifest_cannot_self_enroll(self):
        fake={"schema":e.SCHEMA,"scope":"PRODUCTION"}
        with patch.object(e,"ENROLLED_MANIFESTS",("f"*64,)),patch.object(e,"read_json",return_value=fake):
            with self.assertRaisesRegex(ValueError,"Unenrolled"):
                e.load_enrollment("unused")

    def test_revocation_signature_valid_then_mutation_rejected(self):
        obj=self.envelope()
        today,snap,pin,seq,_=e.verify_signed_revocations(obj,self.public,now=NOW)
        self.assertEqual(today,"2026-12-10")
        self.assertEqual(seq,1)
        self.assertEqual(pin,e.digest(e.canonical(snap)))
        obj["snapshot"]["revoked_grants"]=["a"*64]
        with self.assertRaisesRegex(ValueError,"signature"):
            e.verify_signed_revocations(obj,self.public,now=NOW)

    def test_revocation_expiry_and_maximum_lifetime(self):
        for obj in (self.envelope(expires=NOW),self.envelope(expires=NOW+301),
                    self.envelope(issued=NOW+1)):
            with self.assertRaisesRegex(ValueError,"interval"):
                e.verify_signed_revocations(obj,self.public,now=NOW)

    def test_revocation_rollback_and_equivocation(self):
        first=self.envelope(seq=4)
        for second in (self.envelope(seq=3),self.envelope(seq=4,expires=NOW+130)):
            provider=e.DeploymentRevocations({"revocation_path":"unused","revocation_key_der_b64":self.public})
            with patch.object(e.time,"time",return_value=NOW),patch.object(e,"read_json",side_effect=[first,second]):
                provider()
                with self.assertRaisesRegex(ValueError,"rollback or equivocation"):
                    provider()

    def test_release_hash_detects_source_drift(self):
        p=self.root/"src/sagallm"
        p.mkdir(parents=True)
        source=p/"model.py";source.write_text("x=1\n")
        a=e.release_digest(self.root)
        source.write_text("x=2\n")
        self.assertNotEqual(a,e.release_digest(self.root))

if __name__=="__main__":
    unittest.main()
