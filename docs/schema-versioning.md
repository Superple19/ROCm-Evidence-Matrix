# Schema versioning policy

Each machine-readable artifact has an integer `schema_version` governed by
its JSON schema. The bundle manifest's `contract_version` describes the
consumer boundary across all artifacts.

Optional additive fields may remain within the existing contract. A breaking
artifact change such as a removed required field, changed type, identity, or
meaning requires a new bundle contract and an updated minimum Manager
version. Preserve migration instructions and the previous artifact schema
when consumers need them. Platform evidence is represented in the
artifact's `platform_evidence` or `platforms` object.

Generated Markdown is presentation output. Read the JSON artifacts listed by
the bundle's catalog. See the [data contract](CONTRACT.md) for the release
format and compatibility rules.
