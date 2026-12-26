# StegoShield account access

## Local setup

Run these commands from the repository root. Save the generated password when it appears.

```powershell
.\.venv\Scripts\python.exe -m tools.manage_access add analyst
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1 --no-proxy-headers
```

Open [the local dashboard](http://127.0.0.1:8000/). You can preview an image before signing in. Select **Sign in** and enter `analyst` and the generated password to scan or download reports. The dashboard keeps credentials in page memory until you sign out or reload. Use a private window on shared computers and close it when done.

Each account has its own uploads, reports and explanation images. Accounts have equal scan permissions. Local administrators manage credentials through the CLI. Reports expire in both modes. [PostgreSQL mode](background.md) preserves reports across API restarts. An evicted report also loses access to its heatmap.

## Keys and clients

Use `python -m tools.manage_access` with `list`, `add scanner`, `rotate analyst` or `remove analyst` in the project environment. Restart the service after changes. The tool generates a random 32-byte secret and stores only its SHA-256 digest in the ignored project file `.env.auth.json`. Restrict write access to that file to the server administrator. Run one management command at a time.

For an API request use HTTP Basic or send `Authorization: Bearer username:password`. Never include a credential in a URL. The following command prompts for the password.

```powershell
curl.exe -u analyst http://127.0.0.1:8000/auth/me
```

The scanner and evaluation tools read `STEGOSHIELD_API_TOKEN` in the format `username:password`. See [email configuration](email_automation.md). The server accepts a deployment-managed `STEGOSHIELD_KEY_HASHES` JSON object mapping names to lowercase digest strings. It overrides the file. Pass the registry through protected deployment configuration. Never put raw keys in the image or commit credentials.

## Protections and boundaries

- Browser requests for HTML at `/` can open the empty scanner page without credentials. Missing accounts lock sign-in, docs and data endpoints with HTTP 503. Missing or incorrect credentials on protected endpoints return 401. Another user's report or heatmap returns 404.
- Health, readiness, public static assets, manifest, service worker and CORS preflight remain accessible. Restrict diagnostic routes at the deployment boundary.
- The defaults allow 180 protected requests and 30 uploads per account over a rolling minute, plus 12 unsuccessful challenges per client address per minute. Throttling returns 429. Successful credentials remain usable when invalid attempts are throttled.
- The server admits two concurrent uploads per account and four in total. Per-account overload returns 429 and global saturation returns 503. Respect `Retry-After`. Upload slots cover parsing and processing. Model execution remains serialized.
- Browser submissions use same-origin checks. Explicitly configured CORS origins can submit bearer-authenticated requests. Keep CORS empty for the built-in dashboard.
- Use one API process in memory mode. Queued mode shares quotas via Redis and report ownership via PostgreSQL. The current backend accepts plain HTTP only from loopback. Keep the backend private. For remote access use HTTPS, trust forwarded headers only from your controlled proxy, and enforce edge timeouts and connection limits. Docker bridge clients may appear remote. No public TLS endpoint is provisioned here.

Use **Account** to sign out. Local mode keeps credentials in page memory. For verified email accounts and optional persistence see [Firebase setup](review.md).
