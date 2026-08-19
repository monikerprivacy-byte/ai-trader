# Security Policy

## Reporting a Vulnerability

Report security issues privately to the repository owner (do not open a public
issue). Include affected files, a description, and a minimal reproduction.

## Secrets

- **Never commit secrets.** Broker credentials (Dhan/Zerodha) are supplied via
  environment variables and stored with credential-safe local helpers. `.env`
  is excluded from version control; only `.env.example` is tracked.
- If a secret was ever committed, treat it as compromised: rotate it, purge it
  from Git history, and force-push only after coordinating clones.

## Trading

This project is a research blueprint. Live trading must require explicit
configuration, an account allowlist, max-loss limits, idempotent order IDs and
a kill switch. Nothing in this repository enables live orders by default.