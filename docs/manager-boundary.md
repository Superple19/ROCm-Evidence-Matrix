# Matrix and Manager responsibility boundary

The Matrix publishes upstream package observations, source provenance, and
documentation in an immutable Contract v2 ZIP. Its
[consumer contract](consumer-contract.md) defines the fields applications
receive. Legacy ROCm and HIP SDK material remains at `archive/v1-legacy-last`.

[ROCm Stack Manager](https://github.com/Superple19/ROCm-Stack-Manager) consumes a
pinned bundle after verifying its manifest and SHA-256 values. Manager owns the
ComfyUI profiles under `src/rocm_stack_manager/data/profiles/comfyui/`, filters
observations for the selected target, builds candidate identities, and applies
the ComfyUI policy. The profile and candidate identity live on the Manager
side of the boundary.

Manager runs the target-bound resolver, stages exact artifacts, backs up the
current environment, and performs explicit install and restore operations.
Local requirements, package ownership, runtime and GPU test results, and user
paths stay in Manager's local state. An upstream artifact observation can
support a candidate, and each stronger claim requires its own evidence.
