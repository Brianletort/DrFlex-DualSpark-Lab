# Security

This is a public, review-only control plane. Never commit credentials, tokens,
private addresses or hostnames, usernames, infrastructure logs, raw model
outputs, model files, or internal paths. Use `.env.example` only as a shape
reference and keep real overrides outside version control.

Profile rendering is intentionally side-effect-free: it does not invoke SSH,
Docker, a model runtime, or a remote endpoint. Report suspected accidental
disclosures privately to the repository maintainers rather than opening a
public issue with sensitive evidence.
