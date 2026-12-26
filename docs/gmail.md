# Connect Gmail to StegoShield on Windows

Use a dedicated test account. Firebase sign-in alone never starts mailbox access. No app password is needed for this workflow. Keep the older IMAP watcher off for this test.

1. In the same Google Cloud project as Firebase, enable the [Gmail API](https://console.cloud.google.com/apis/library/gmail.googleapis.com).
2. In Google Auth Platform configure Branding and Audience. For external testing add the Gmail address to Test users. Under Data Access add https://www.googleapis.com/auth/gmail.readonly. This restricted scope permits reading the mailbox. Use an appropriate test inbox and review Google's verification requirements before public use.
3. Under Clients create a separate Web application OAuth client. Add http://localhost:8000 and http://127.0.0.1:8000 as authorized JavaScript origins. The popup flow uses the current origin. Download the client JSON after saving. Store it outside Git in a private directory. This file is distinct from the Firebase Admin JSON.
4. Stop the existing server with Ctrl+C. Double-click setup-gmail.bat and supply the full path to the OAuth client JSON. The launcher remembers the path in .env. Use firebase-review.bat on later starts. Use a single server worker.
5. Open http://localhost:8000/ in a regular browser, sign in using the same verified Gmail address and open Gmail. Select Connect Gmail, review permissions and approve. The browser sends a one-time code to the authenticated backend. The server checks the mailbox address and stores the refresh token encrypted on this computer.
6. Send a harmless PNG to the test inbox after connection. Allow a polling interval and Gmail indexing time. Choose Refresh. Confirm a single result appears under Gmail and History. A second refresh should not duplicate it. Verify pause and disconnect. Test reports by downloading a new scan after restarting the server.

## What runs

The worker checks every two minutes after completing its previous pass while the server is running. It reads new inbox messages matching has:attachment and processes up to ten named PNG, JPEG or BMP parts per message. Existing inbox contents before consent are excluded. Messages received while paused can be processed when resumed. Oversized or invalid attachments can be skipped. The application does not send messages, change read status or quarantine email. The Gmail badge counts flagged and uncertain results within recent saved history. It is not an unread counter.

Signing out leaves the explicitly authorized monitor running. Disconnect stops local monitoring and requests token revocation. If revocation fails, remove access in [Google Account connections](https://myaccount.google.com/connections). External testing grants can expire after seven days. If prompted, disconnect and reconnect. Check the consent screen, API enablement and redirect origin if authorization fails.

## Limits

This is a single-host integration. Protect the operating system account, its .stegoshield directory and both client credential files. No public deployment, Google verification, automated external notifications or real mailbox acceptance is implied. See [Google's code flow](https://developers.google.com/identity/oauth2/web/guides/use-code-model) and [Gmail scope requirements](https://developers.google.com/workspace/gmail/api/auth/scopes).
