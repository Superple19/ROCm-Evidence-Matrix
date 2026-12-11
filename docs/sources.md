# Upstream sources

The active source registry is [`config/sources.json`](../config/sources.json).
Each configured source has a stable ID. Package indexes are observed
independently for the Windows and Linux snapshot projections.

| Package index | Source IDs | Retention |
| --- | --- | --- |
| [AMD TheRock Stable](https://stable.repo.amd.com/rocm/whl-next/) | `stable`, `stable-linux` | Append-only Stable history |
| [AMD TheRock Nightly](https://nightly.repo.amd.com/rocm/whl-next/) | `nightly`, `nightly-linux` | Full current run with rolling prior-run retention |

The collector discovers every package in each selected index. It records
wheel and sdist links, Python/ABI/platform tags, and metadata advertised by
the index. Historical staging and pre-`whl-next` configurations are disabled
in default collection. Legacy ROCm and HIP SDK evidence is preserved at
`archive/v1-legacy-last`.

## Documentation and release metadata

- [ROCm compatibility matrix](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html)
  for published release support.
- [AMD GPU specifications](https://raw.githubusercontent.com/ROCm/ROCm/develop/docs/reference/gpu-specs.rst)
  for model and GPU architecture mapping. The registry defines the HTML fallback.
- [TheRock supported GPUs](https://github.com/ROCm/TheRock/blob/main/SUPPORTED_GPUS.md)
  for upstream product and build status.
- [TheRock packaging notes](https://github.com/ROCm/TheRock/blob/main/RELEASES.md),
  [release metadata](https://api.github.com/repos/ROCm/TheRock/releases?per_page=100),
  and [current version metadata](https://raw.githubusercontent.com/ROCm/TheRock/main/version.json).
- [PyTorch version compatibility](https://github.com/pytorch/pytorch/wiki/PyTorch-Versions)
  for documented framework relationships.

## Extension observations

Enabled extension collectors read the PyPI JSON APIs for bitsandbytes,
Flash Attention, AITER, SageAttention, and Triton. The registry lists opt-in
GitHub release sources separately. These records describe observed artifacts.
Manager owns the application policy and interprets runtime and GPU evidence
locally.

Optional GitHub API authentication uses `GITHUB_TOKEN`. The extension
release adapters use configured pagination bounds and record incomplete
collections as failed. The source manifest records response metadata while
credentials stay in the process environment.

## GPU identifiers and evidence

Preserve the GPU product, architecture, hardware ISA (for example
`gfx1201`), and upstream build alias (for example `gfx120X-all`) separately
when those fields are available. Exact device support is evaluated by the
consumer using the package and target evidence.

Treat published support as `documented`, observed package artifacts as
`artifact_available`, and keep `resolver_verified`, `runtime_verified`, and
`hardware_verified` tied to their own local checks.

See the [data contract](CONTRACT.md) for response provenance, run bindings,
and availability rules.
