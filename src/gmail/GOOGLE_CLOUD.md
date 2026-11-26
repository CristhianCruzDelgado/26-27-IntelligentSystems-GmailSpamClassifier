# Google Cloud and the Gmail API

## What it is

**Google Cloud** is Google's platform for developers. Here we only use its web console
(<https://console.cloud.google.com/>) to register our program so that Google lets it talk to
Gmail. Nothing runs in the cloud and nothing costs money: the Gmail API is free within its quotas.

**The Gmail API** is the official way for a program to read and organize a mailbox over the
internet, without the user's password. Our code calls it through Google's Python library.

## How the pieces fit

| Piece | Where | What it is |
|---|---|---|
| Project | Cloud console | Container that holds the settings below. One for the whole app. |
| Gmail API (enabled) | Project → APIs & Services | Allows the project to call Gmail at all. |
| OAuth consent screen | Project | The "this app wants access to your Gmail" page users see. |
| Test users | Consent screen → Public | Only these accounts may sign in while the app is in Testing. |
| OAuth client | Project → Clients → `secrets/credentials.json` | Identifies **our program** (not a user). |
| Token | `secrets/token_<name>.json` | Proof that **one user** allowed our program; replaces the password. |
| Scope | `auth.py` | What the token allows: here `gmail.modify` (read and label, see README). |

## How access works (OAuth 2.0)

1. The script opens Google's sign-in page in the browser, identifying itself with `credentials.json`.
2. The user signs in **with Google** (the script never sees the password) and accepts the scope.
3. Google returns a token to the script, which stores it locally.
4. Every Gmail API call carries the token. When it expires the script refreshes it automatically.

Revoking access at <https://myaccount.google.com/connections> invalidates the token immediately.

## Limits to know

- **Testing mode**: at most 100 test users, a "Google hasn't verified this app" warning, and tokens
  that expire after 7 days. Publishing the app would remove this, but it requires Google's review
  and is not needed for this project.
- **Quotas**: each call costs units and there is a per-user per-minute limit. The client waits and
  retries automatically when it is reached.
- **Secrets**: `credentials.json` and the tokens give access to mailboxes. They stay in `secrets/`
  (git-ignored) and must never be shared.
