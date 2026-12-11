# Consumer contract

Use a pinned Contract v2 catalog ZIP and verify its manifest and artifact hashes
before loading the embedded `data/catalog.json`. Paths are relative to the
bundle root. Each index entry identifies its schema and schema version. See
[the data contract](CONTRACT.md) for compatibility and integrity rules.

| Artifact ID | Use |
| --- | --- |
| `package_observations` | Exact package and artifact identities, source provenance, and availability |
| `package_snapshots:<source>` | Full observations collected for the source and platform |
| `collection_status:therock` | Source-run outcomes and snapshot bindings |
| `documentation`, `compatibility_matrix`, `version_history` | Documented evidence and derived views |
| `extension_catalog`, `extension_snapshots:<source>` | Upstream extension artifact identities |
| `source_manifest` | Response URLs, SHA-256, cache validator headers, and timestamps |

Use the recorded source, platform, and channel rather than inferring them from
version strings. `available` requires observation in a successful bound source
run. `unavailable` applies to an active artifact absent from its successful
full-source refresh. `unknown` covers historical records and sources without
a valid current observation. Keep the full Python, ABI, and platform tags and
preserve documented raw GPU identifiers and target kinds.

An observation describes an upstream artifact or statement. Resolver, runtime,
and physical GPU results are separate local evidence. Extension artifacts
carry package and wheel identity without an ABI or runtime compatibility
claim. The consumer supplies application policy and derives install candidates.
The Matrix archive tag `archive/v1-legacy-last` preserves the previous
generation of the catalog.

Generated Markdown is a presentation format. Use the JSON schemas for consumer
validation and follow [the schema versioning policy](schema-versioning.md).
