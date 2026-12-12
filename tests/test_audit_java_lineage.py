import copy
import hashlib
from pathlib import Path
import tempfile
import zipfile
import unittest
from scripts import audit_java_lineage as a


class LineageTests(unittest.TestCase):
    def test_links_and_rejections(self):
        common = {"status": "TRAINED_CPU", "tokenizer_sha256": a.TOKENIZER}
        root = dict(common, training_task="JAVA_SOURCE_NEXT_TOKEN_ONLY",
                    best_checkpoint_sha256=a.ROOT, dataset_manifest_sha256="a"*64)
        mid = dict(common, checkpoint_sha256_base=a.ROOT,
                   best_checkpoint_sha256=a.BASE, data_manifest_sha256=a.DATA)
        end = dict(common, checkpoint_sha256_base=a.BASE,
                   best_checkpoint_sha256=a.BEST, data_manifest_sha256=a.DATA)
        public = {"sources": [{"name": k, "revision": v} for k,v in a.SOURCES.items()]}
        args = [root, mid, end, public, "a"*64, a.DATA]
        self.assertFalse(a.links(*args)["training_lineage_verified"])
        for index, key, value in [(0,"best_checkpoint_sha256",a.BASE),
                (1,"checkpoint_sha256_base",a.BEST), (2,"tokenizer_sha256","b"*64),
                (2,"data_manifest_sha256","b"*64), (3,"sources",[])]:
            changed = copy.deepcopy(args)
            changed[index][key] = value
            with self.assertRaises(ValueError):
                a.links(*changed)

    def test_json_and_weights_share_pinned_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "original.zip"
            with zipfile.ZipFile(path, "w") as z:
                z.writestr("report", b'{"step":1}')
                z.writestr("duplicate", b'{"step":1,"step":2}')
                z.writestr("huge", b" " * (1024 * 1024 + 1))
                z.writestr("weights", b"opaque")
            pin = hashlib.sha256(path.read_bytes()).hexdigest()
            with a.pinned_zip(path, pin) as z:
                self.assertEqual(a.read_json_member(z, "report")[0], {"step": 1})
                a.verify_members(z, {"weights": hashlib.sha256(b"opaque").hexdigest()})
                for member in ("duplicate", "huge", "missing"):
                    with self.subTest(member=member), self.assertRaises(ValueError):
                        a.read_json_member(z, member)
            with self.assertRaises(ValueError):
                a.read_json(path, "0" * 64, "report")
