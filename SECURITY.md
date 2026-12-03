# Security Policy

## Secrets & Credentials Hygiene

- **Never commit** API keys, personal access tokens, passwords, `.env` files, private keys (`*.pem`, `*.key`), or Ansys license files (`*.lic`).
- GitHub authentication is managed via the OS keyring using `gh auth login` (never hardcoded in `.git/config` or source files).
- If you configure local solver/licensing environment variables, place them in a local `.env` file (which is gitignored) using `.env.example` as a template.

## Reporting a Vulnerability

If you discover a security issue or accidental credential exposure in this repository, please rotate the affected credential immediately and open a private issue or contact the repository maintainer (`dark69king`).
