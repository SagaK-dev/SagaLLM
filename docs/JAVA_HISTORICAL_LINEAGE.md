# Historical Java checkpoint lineage

PR #63 audit and CPU CI succeeded (45603949755 / 45603947450); the artifact-byte step succeeded. This stacked follow-up checks v0.16 -> v0.17 -> v0.18 selected checkpoint links using exact historical ZIPs. Run 44981937649 (e60075a8baca2e1250b660c6acec11040733eec6), 44982940959 (5d1eb19596d631704d42585b029eb8fb70e697f7), 44994208434 (c531d43d1d1d2e9da18a14045bfced3cfcaa2720). The v0.16 workflow pins four public Java revisions; v0.17 and v0.18 declare the same synthetic manifest, not independent additional corpora.

The audit checks archive and member bytes without loading weights, compares report links and manifest pins, and emits only hashes and statuses. It does not establish actual optimizer exposure, full source inventory, license clearance, or independent evaluation. The public and synthetic JSONL contents were not included in these artifacts. Reconstruct and verify all split bytes at historical revisions, inventory development probes and obtain rights review before M2.4 completion. No promotion.

## Check retained archives offline

From the repository root, point `archives` at the private directory containing
the three original, unmodified ZIPs. The standard-library checks read the
pinned bytes without extracting model files or loading tensors.

```sh
archives=/private/path/to/archives
python -m scripts.audit_java_lineage "$archives/v016.zip" "$archives/v017.zip" "$archives/v018.zip"
python -m scripts.audit_v018_training --parent-zip "$archives/v017.zip" --output-zip "$archives/v018.zip"
```

Keep original ZIPs outside the checkout. A report-only recount yields
`NOT_CHECKED` for artifact bytes. Record offline checks separately from
hosted runs, which need access to the original Actions artifacts.
