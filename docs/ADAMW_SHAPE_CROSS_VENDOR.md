# Synthetic shape cross-vendor evidence gate

Follow-up to #152. The reference AMD artifact (run 51769612105, artifact
17841778175, head 143c0c00269deb81efd158c1375a1acd2f109f99) is pinned by size
and SHA-256. The archived dependency wheel lock from f4 (artifact 16259381542)
is independently read, hash-checked, and used for exact CPU wheel installation.

Standard Linux hosted runners specify x64 architecture, not an Intel guarantee
([GitHub runner reference](https://docs.github.com/en/actions/reference/runners/github-hosted-runners)).
The diagnostic makes one bounded allocation of two Ubuntu 24.04 jobs. Each
observes every exposed CPU and runs the experiment only on homogeneous Intel
AVX2. The other allocations record **NOT_RUN** and upload the observed identity;
a green skipped experiment does not mean cross-vendor parity. Do not rerun jobs
merely to hunt for a vendor. No paid or self-hosted runner is provisioned.

The comparison verifies exact member names, finite canonical trace records,
32 updates/three seeds/three profiles, fixed configuration and runtime,
checkpoint-restart receipts and row-bound model/moment hashes. Candidate
identity is tied to the report, and candidate wheel evidence records verified
wheel and installed distribution identities. Candidate files and receipt
hashes are returned. On the two widened profiles, every trace and restart
receipt must match the AMD artifact exactly; ordinary FP32 is a comparison
control, not a widened-profile acceptance gate. The comparator reports first
differences and exits nonzero on any wide discrepancy.

The workflow and GitHub artifact provenance must be reviewed independently.
A JSON receipt alone is *not* a hardware attestation. Even a
PASS_OBSERVED_PAIR means only exact agreement on the observed synthetic
AMD/Intel pair; fixed-host admission, arbitrary CPU/GPU parity, independent
benchmark, actual curriculum and historical f5/f6 reproducibility remain
unestablished. Existing production authorization remains NOT_AUTHORIZED.

Run local standard-library verification against the exact AMD artifact:

```sh
python -m unittest discover -s tests -p test_adamw_shape_cross_vendor.py
python -m scripts.audit_adamw_shape_cross_vendor baseline --archive amd.zip
python -m scripts.audit_adamw_shape_cross_vendor probe --output identity.json
```

For an eligible, approved host, use the new workflow's exact wheel
installation/capture and comparison commands; the synthetic experiment does
not accept external checkpoints or corpora.
