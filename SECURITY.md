# Security policy

## Reporting a vulnerability

Please report security problems privately, not in a public issue.

Use GitHub's private reporting form: <https://github.com/Gitguy268/browser-guard/security/advisories/new>

Say what you found and how to reproduce it. You should get a reply within a week. Please give the fix time to ship before you publish details.

## Scope

The most useful reports are about:

- a prompt injection that `injection_guard` misses and that a local agent then follows;
- a way to hide an injection from `guard.ts` (splitting across windows, invisible characters, encodings);
- a URL where `url_cleaner` strips a parameter the page needs (sign-in, payment, file shares);
- the GitHub Actions workflow in this repository.

The injection guard is one layer, not a guarantee: an agent should still ask before it acts on anything it read on a web page.

## Supported versions

Only the latest version on the `main` branch and the newest models on Hugging Face are supported.
