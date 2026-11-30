# Security Policy

## Supported Versions

Security and integrity fixes apply to the latest commit on `main`.

## Reporting a Vulnerability or Integrity Bypass

Do **not** open a public issue for unpatched security, sandbox escape, or cryptographic receipt bypass vulnerabilities (including `lmhub/gym/` sandbox isolation, HMAC evidence signing, or audit checks).

Instead, please report confidentially via GitHub Security Advisories (<https://github.com/ZaychikLiu/lm-hub/security/advisories/new>). Include steps to reproduce cleanly on a fresh environment without leaking sensitive credentials or private cluster hostnames.

- Reports are acknowledged within **7 days**.
- Validated vulnerabilities receive coordinated remediation before public disclosure.
- Third-party dependency vulnerabilities (`torch`, `numpy`, Vite/React/Astro packages) follow upstream advisory coordination.
