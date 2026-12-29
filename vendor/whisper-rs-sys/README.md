# Local whisper-rs-sys patch

This directory is the `whisper-rs-sys` 0.15.0 crate source used by
`whisper-rs` 0.16.0, with one small native-build compatibility change.

The GGML Vulkan shader generator now checks the `glslc` exit code and retries
failed optimized shader compilation without `-O`. This keeps optimized SPIR-V
for SDKs that compile it successfully while allowing the Vulkan SDK 1.4.370.0
RTE16 optimizer failure to fall back to valid unoptimized SPIR-V.

The override can be removed when an upstream `whisper-rs-sys` release includes
equivalent retry behavior. The upstream crate and bundled whisper.cpp licenses
are preserved in this directory.
