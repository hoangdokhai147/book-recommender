"""Hardening for the browser-facing side of the app.

Everything here exists because a browser, not a script, is on the other end:
response headers that constrain what a page may load, and a CSRF token for the
forms. The JSON API under /api is reached only by our own same-origin fetch and
leans on the session cookie's SameSite=Lax instead.
"""

import ipaddress
import secrets

from fastapi import HTTPException, Request, status

CSRF_SESSION_KEY = "csrf"
CSRF_FIELD = "csrf_token"
CSRF_HEADER = "X-CSRF-Token"

SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS", "TRACE"})

# Book covers come from Google Books; everything else is served from this
# origin. No 'unsafe-inline': the templates carry no inline script or style,
# and the one handler that was inline (the erase-history confirmation) moved
# into app.js so this policy could stay strict. Keeping it strict is the whole
# point -- a policy with 'unsafe-inline' stops the attack it exists to stop.
CONTENT_SECURITY_POLICY = "; ".join(
    (
        "default-src 'self'",
        "img-src 'self' https://books.google.com",
        "object-src 'none'",
        "base-uri 'self'",
        "form-action 'self'",
        "frame-ancestors 'none'",
    )
)

# Six months. Sent only over HTTPS: a browser ignores it on a plain connection,
# and promising it in dev would pin localhost to HTTPS in that browser.
STRICT_TRANSPORT_SECURITY = "max-age=15552000; includeSubDomains"


def security_headers(*, path: str, csp_exempt: frozenset[str], https: bool) -> dict:
    """The headers to add to one response.

    `csp_exempt` holds the API documentation paths. Swagger UI and ReDoc load
    their assets from a CDN and run inline scripts, so the policy above would
    leave them blank. They go without CSP rather than letting the CDN and
    'unsafe-inline' into the policy for every page: the docs are a developer
    tool, not a place a visitor's session is spent. Every other header,
    X-Frame-Options included, still applies to them -- which is why framing is
    denied by that header and not only by frame-ancestors.
    """
    headers = {
        "X-Content-Type-Options": "nosniff",
        "Referrer-Policy": "strict-origin-when-cross-origin",
        "X-Frame-Options": "DENY",
    }
    if path not in csp_exempt:
        headers["Content-Security-Policy"] = CONTENT_SECURITY_POLICY
    if https:
        headers["Strict-Transport-Security"] = STRICT_TRANSPORT_SECURITY
    return headers


def csrf_token(request: Request) -> str:
    """This session's CSRF token, minted on first use.

    Stored in the signed session cookie, so it needs no server-side state and
    cannot be read by another origin.
    """
    token = request.session.get(CSRF_SESSION_KEY)
    if not token:
        token = secrets.token_urlsafe(32)
        request.session[CSRF_SESSION_KEY] = token
    return token


async def verify_csrf(request: Request) -> None:
    """Refuse an unsafe page request that does not carry this session's token.

    Attached to the pages router as a whole, not to single routes, so a form
    added later is covered without anyone remembering to opt in.

    Two deliberate holes:

    * Safe methods pass. Nothing changes state behind a GET except the
      `searched` event the search page records, which a token cannot guard --
      a hidden field on a search form would be absurd. A cross-site link can
      therefore add one junk row to a signed-in visitor's own history, which is
      the accepted cost of recording searches at all.
    * A request carrying no session at all passes, and the route answers 401
      or redirects to sign-in. CSRF is the abuse of someone's authority; with
      no session there is no authority to abuse, and enforcing here would turn
      every anonymous write into a confusing 403.

      Note the test is "no session", not "no token in the session". Skipping
      when the token is merely absent would let a session that had never
      rendered a page -- and so never minted one -- post without proving
      anything, which is the exact request this exists to refuse.

    SameSite=Lax already withholds the cookie from a cross-site POST, so this
    is a second layer. It earns its place by not depending on a browser
    honouring one cookie attribute, and by failing closed for whatever form
    someone adds next.
    """
    if request.method in SAFE_METHODS:
        return

    if not request.session:
        return

    expected = request.session.get(CSRF_SESSION_KEY)
    sent = request.headers.get(CSRF_HEADER)
    if sent is None and request.headers.get("content-type", "").startswith(
        "application/x-www-form-urlencoded"
    ):
        # Safe to read here, unlike in middleware: a dependency shares the
        # route handler's Request, so the parsed body is not consumed from
        # under it.
        form = await request.form()
        field = form.get(CSRF_FIELD)
        sent = field if isinstance(field, str) else None

    if (
        not expected
        or not sent
        or not secrets.compare_digest(sent.encode(), expected.encode())
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="CSRF token missing or invalid",
        )


def forwarded_entries(request: Request) -> list[str]:
    """The X-Forwarded-For entries, in the order the header lists them.

    Shared by `client_ip` and the request log on purpose: a count in the log
    that was parsed differently from the value being counted would be worse
    than no count at all.
    """
    header = request.headers.get("x-forwarded-for", "")
    return [part.strip() for part in header.split(",") if part.strip()]


def client_addr_kind(request: Request) -> str:
    """Whether the socket address is a public or a private one.

    This is the measurement that decides how the caller should be identified at
    all. Uvicorn runs its own ProxyHeadersMiddleware, on by default, which
    rewrites the socket address from X-Forwarded-For when the peer is in
    `--forwarded-allow-ips` (default `127.0.0.1`). So:

    * "public" means uvicorn already resolved the caller and
      `request.client.host` is the address to use -- no header parsing needed,
      and none of the guesswork about hop counts.
    * "private" means it did not, and the socket address is an internal proxy
      shared by every visitor.

    An address, not a kind, is what would be personal data; this is one word.
    """
    host = request.client.host if request.client else None
    if not host:
        return "unknown"
    try:
        return "private" if ipaddress.ip_address(host).is_private else "public"
    except ValueError:
        return "unknown"


def client_ip(request: Request, *, trust_proxy: bool) -> str:
    """Who to count a request against.

    With `trust_proxy`, the *last* X-Forwarded-For entry is used: a proxy
    appends the address it received the request from, so that entry is the one
    thing in the header the caller could not choose. Everything to its left was
    sent by the caller and is worth nothing.

    This started out reading the first entry, which is what the header's own
    documentation describes -- and production proved it wrong within minutes:
    with the budget already spent, `curl -H 'X-Forwarded-For: 203.0.113.99'`
    was served again, because Render appends to the header rather than
    replacing it. Reading the first entry let anyone reset their own limit with
    one header.

    Assumes exactly one appending proxy, which is what a Render web service
    has. Without such a proxy, `trust_proxy` must stay off: then there is
    nothing in the header but what the caller wrote.
    """
    if trust_proxy:
        entries = forwarded_entries(request)
        if entries:
            return entries[-1]
    return request.client.host if request.client else "unknown"
