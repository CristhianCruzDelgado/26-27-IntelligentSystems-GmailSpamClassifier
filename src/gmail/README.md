# Gmail connector

Downloads the emails (unread, or all received) of one or more Gmail accounts to local files. Downloading
never changes the mailbox (nothing is marked as read, labelled, sent or deleted); the only change the
project makes is the optional *Mail sorter* label of `src.classification.apply`. New to Google Cloud? Read
[GOOGLE_CLOUD.md](GOOGLE_CLOUD.md) first.

## Google Cloud setup (once)

1. In the [Google Cloud console](https://console.cloud.google.com/), create a project.
2. *APIs & Services → Library*: enable the **Gmail API**.
3. *OAuth consent screen*.
   - The first time, click **Start** and fill in the wizard: any app name and your email as
     support email, **Public: External** ("Internal" only exists for Workspace organizations), your
     email as contact, accept the policy and click **Create**.
   - Open **Public** in the side menu. Leave the publishing status as **Testing** (do not publish
     the app). Under **Test users**, click **Add users**, enter every Gmail address you will read and
     save. An account that is not listed gets "Access blocked" when signing in.
   - In Testing mode the refresh token expires after 7 days; the script then asks for authorization
     again.
4. *OAuth client*: open **Clients** in the same side menu → **Create client** → application type
   **Desktop app** (not "Web application") → any name → **Create** → **Download JSON** (or later, the
   download icon in the client's row).
5. Move the downloaded file (`client_secret_<...>.json`) to `secrets/credentials.json`.

## Run

```bash
python -m src.gmail.fetch --account <name> [--all] [--limit N]
```

`<name>` is a local label you choose for the mailbox (letters, digits, `_` or `-`, e.g. `cristhian_alu`).
It selects the token `secrets/token_<name>.json` and the output `data/gmail/<name>.jsonl`, so accounts
never mix. Always use the same name for the same Gmail account.

The first run with a name opens the browser to sign in and grant access. Google warns that it
"hasn't verified this app": this is expected in Testing mode, so click **Continue**. The token is
stored with file mode 600 and refreshed automatically afterwards. Running the command again only
downloads emails that are not stored yet, so an interrupted run can simply be repeated (it may
pause up to a minute when the Gmail quota is reached).

- Without options it downloads every unread email.
- `--all` downloads every received email, read or unread (sent mail, drafts and chats are left out).
  Useful for retraining: the unread emails of a personal account are mostly promotional.
- `--limit N` downloads at most N new emails, chosen as a random sample of the listed ones (a fixed
  pseudo-random order, not the newest). Running it again adds the next N of the same sample, e.g.
  `--all --limit 2000` twice gives 4000 emails.

## Adding another person's account

They sit at this machine; their password is never shared.

1. *Owner*: explain what is downloaded (table below), where it is kept and for what, and get
   their consent.
2. *Owner*: add their Gmail address under *OAuth consent screen → Public → Test users*.
3. *Person*: in the machine's browser, sign out of other Google accounts or open a private window,
   so the right account is used.
4. *Owner*: run `python -m src.gmail.fetch --account <their-name>`.
5. *Person*: in the browser window that opens, sign in with **their** account, click **Continue** on
   the "unverified app" warning and **Allow**. When the browser says the flow is complete, return to
   the terminal; the download starts.
6. Later runs with the same `--account` need nobody at the machine until the token expires (7 days).
7. To withdraw: the person removes the app at <https://myaccount.google.com/connections>, and the
   owner runs `python -m src.classification.delete_account --account <their-name>`, which deletes
   every local file of the account.

## Stored data

`data/gmail/<name>.jsonl` (git-ignored), one JSON object per email, UTF-8:

| Field | Content |
|---|---|
| `id`, `thread_id` | Gmail message and thread ids |
| `date` | reception date, ISO 8601 UTC |
| `from`, `to`, `cc` | header values as sent (empty string if missing) |
| `subject` | subject |
| `labels` | Gmail label ids, e.g. `["UNREAD", "INBOX"]` |
| `body` | plain-text body: `text/plain` parts, or `text/html` converted to text; attachments ignored |

Only received emails outside Gmail's Spam and Trash folders are listed (the API default): unread
ones, or all of them with `--all`. Nothing
else from the email is kept, and email content is only exchanged with the Gmail API: everything
runs locally.

## Scope

Only `https://www.googleapis.com/auth/gmail.modify`. Per the Gmail API documentation it is the
narrowest scope accepted by `messages.modify`, which is needed to apply labels
(`gmail.readonly` cannot modify, and `gmail.labels` only manages labels, not messages). It does not
allow permanent deletion, but it would allow sending and trashing, so `client.py` is the only code
that calls the API and exposes just `messages.list`, `messages.get`, `messages.modify`, `labels.list`
and `labels.create`. Every call is retried with exponential backoff on HTTP 429, 5xx, quota errors
and network errors.

## Consent

Downloaded emails are personal data and stay out of the repository. Using someone else's mailbox
(including for the demonstration) requires its owner's explicit consent.
