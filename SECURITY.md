# Security Policy

## Supported Versions

| Version | Supported |
| ------- | --------- |
| `0.3.x` | Yes       |

## Reporting a Vulnerability

Please report security vulnerabilities privately via [GitHub Private Vulnerability Reporting](https://github.com/danalec/bpath-rs/security/advisories/new).

## Memory Safety & Validation Guarantees

- Both workspace crates (`bpath` and `bpath-simd`) compile as `#![no_std]` (`alloc`) and enforce `#![deny(unsafe_op_in_unsafe_fn)]`:
  - `bpath`: portable SWAR and optional 128-bit baseline SIMD (`SSE2` on `x86_64`, `NEON` on `aarch64`; zero `AVX2`/`AVX-512`).
  - `bpath-simd`: unifies all tiers (`AVX-512 (F+CD+DQ+VL) + BMI1/BMI2` -> `AVX2 + BMI1/BMI2` -> `SSE2`/`NEON` -> `SwarPipe`/`Swar`) via cached 1-cycle `AtomicU8` runtime auto-detection (`std` and `#![no_std]` `CPUID + XGETBV`).
- Graph construction validates all vertex indices and edge offsets, and cleanly rejects negative, `NaN`, or infinite edge weights with `BpathError`.
