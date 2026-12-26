# Firebase accounts for StegoShield

Use a dedicated development project. This setup uses Authentication and the default Firestore database. It does not require enabling Cloud Storage, Hosting, Analytics or Functions.

## One-time console setup

1. Open https://console.firebase.google.com/ and create a project. Register a Web app under Project settings > General > Your apps. Keep the apiKey value and project ID handy.
2. In Authentication > Sign-in method enable Email/Password. In Authentication > Settings > Authorized domains add localhost for this local test if absent. Use http://localhost:8000/ consistently.
3. In Firestore Database create the default database, Standard edition in production mode. Choose the appropriate location. For this dedicated project verify the Rules tab matches firestore.rules at the repository root. The browser uses authenticated API routes. Direct Firestore client access is denied. Do not replace rules on a shared database.
4. In Project settings > Service accounts > Firebase Admin SDK generate a new private key for development only if allowed. Keep the downloaded JSON in a private directory outside the repository. Never paste its contents in chat, script files or the browser. If keys are disabled by your organization, use an approved application default identity with the environment-based setup in review.md. Never disable an organization policy to generate a key.

## Start the Firebase dashboard

Stop the local review server with Ctrl+C. Double-click firebase-review.bat. The first run attempts to install the Firebase Python dependencies in the project virtual environment. At the first prompt supply only the full path to the downloaded JSON. At the second enter only the apiKey value from the same Web app. Confirm the printed project ID. The launcher checks a document read without writing test records. Open http://localhost:8000/ once startup completes. The Web SDK loads from www.gstatic.com and needs internet access.

The launcher reads the project ID, public Web key and service account file path from the ignored .env file. It imports older .env.firebase-local.json settings when no Firebase settings exist in .env. The private key stays in the separate protected file. Run `firebase-review.bat --setup` to replace the settings. The ordinary review.bat intentionally starts local mode.

Start the server once with firebase-review.bat or `.venv\Scripts\python.exe -m tools.firebase_review`. Keep the terminal open while using the app. No restart is needed for individual sign-ins.

## Google sign-in

In Authentication > Sign-in method add Google, enable it, choose a project support email and save. In Settings > Authorized domains add the local development host used by the browser. Use the same host on each visit. Open Sign in > Continue with Google. A verified Google account uses the same profile endpoint as a verified password account. No separate Google client secret belongs in this repository.

## Personalized dashboard

After a normal sign-in the Overview tab shows your profile, retained totals, seven days of activity and recent verdicts. The view summarizes the most recent 100 unexpired entries. A Google profile picture is optional. Email accounts use initials. A pending scan takes priority over opening Overview.

Firebase mode saves new reports for up to 30 days on the scanner computer in the user home directory under .stegoshield/<project-id>. Protect this directory. The SQLite database and its separate encryption key are both accessible to the operating system account. Losing the key prevents recovery. A different host cannot read saved reports without both files. Files already downloaded are independent. Older scans cannot be reconstructed from metadata alone. Forget in History deletes a report and its Firestore entry. Deleting an account requires a recent login and typed confirmation. It removes stored scans, the local grant and profile, then deletes the Firebase Auth account. Interrupted deletion can require retry. Temporary explanation files expire separately.

See [Gmail setup](gmail.md) for optional new-attachment scanning.

## Verify

1. Select Sign in, then Create account. Enter a name, email and matching passwords. Open the verification email, then sign in. An unverified sign-in requests another verification link.
2. Look in Authentication > Users for the account. On first verified dashboard login a document appears at scannerUsers/{owner}. The owner is derived from the project and verified UID. The document contains display_name, theme, created_at and updated_at. The verified email is read from Firebase Auth. Passwords never go into Firestore.
3. Open Account, edit the name and theme, then Save profile. Sign out, sign back in and confirm your changes. Firestore is authoritative for profile edits. The name in Firebase Auth is only the initial default.
4. Scan a test image. Check History and the scans subcollection. Sign out and register a second verified account. Its history must exclude the first user's scans. Use Forgot password to check reset delivery.
5. If the profile cannot load, check the default database and server IAM permissions, then retry in Account. If the Firebase launcher fails, check the console error, project pairing, network and whether port 8000 is already in use.

Never deploy the local service account file with the web app. Use a managed identity with only the necessary permissions for hosted deployments. Deleting a user directly in the Firebase console bypasses the application cleanup flow.

## Automated account isolation check

The `firebase-isolation` CI job uses two generated accounts, the Auth and Firestore emulators, and a temporary encrypted report store. It checks the deployed-code paths for private history, expiry and account deletion. It also checks that anonymous and authenticated clients cannot read or write Firestore directly under the repository's rules.

To repeat the test locally, use a clean shell without Google credentials, Python 3.13, Node 24 and Java 21. Run from the repository root in a disposable virtual environment.

```powershell
python -m pip install -c requirements-lock.txt -r requirements-firebase.txt httpx pydantic
$env:GCLOUD_PROJECT = "demo-stegoshield"
npx --yes firebase-tools@16.0.1 emulators:exec --only auth,firestore --project demo-stegoshield "python -m tools.check_firebase_isolation"
```

The check refuses a different project, non-loopback emulator addresses or a supplied service account. The production launcher still rejects emulator settings. A passing emulator run covers the local rules file. Confirm deployed rules, retention and account isolation separately in the authorized test project.
