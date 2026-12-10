# Security

## Reporting

Use GitHub's private vulnerability reporting feature if the hosted repository enables it. Otherwise, ask a maintainer for a private contact channel. Include the version, affected component, impact, and relevant defensive context. Keep credentials and unrelated private documents out of reports.

## Deployment assumptions

The playground runs in a trusted single-user workspace. It binds to loopback by default. A browser request header and trusted-host validation constrain cross-origin browser requests. They are not authentication. Operators must add identity-based access and isolate corpora before exposing the API to users with different privileges.

Uploads are parsed from bounded bytes, use plain filenames and have extracted text and corpus limits. A malicious file can still expend parser resources before an output limit triggers. Isolate parsing at the process or service boundary for untrusted deployments. URL ingestion is opt-in, requires public HTTPS, rejects redirects, checks DNS results and pins the connection to a vetted destination. Apply outbound network controls in addition to application checks.

Prompts treat document text as evidence data. The generator receives no tool interface. Citation label validation preserves provenance. Verify claim correctness separately. Hosted providers receive selected excerpts and questions, depending on configuration.
