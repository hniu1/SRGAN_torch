# Connect Antigravity in VS Code to an Organization's GCP Project

This tutorial configures the Google Antigravity extension in **VS Code connected to a remote Linux system, such as Lux, through Remote SSH**, using Google Cloud Application Default Credentials (ADC).

Run all terminal commands **on the remote system**, inside VS Code's integrated terminal. The browser used for Google sign-in can run on your local computer.

| Placeholder | Replace with |
|---|---|
| `YOUR_GOOGLE_ACCOUNT` | Your authorized organization email address |
| `YOUR_PROJECT_ID` | Your organization's Google Cloud project ID, not its display name |

No real account identifiers or project IDs are included in this tutorial.

## 1. Check prerequisites

You need VS Code with Remote SSH, Google Cloud CLI, Antigravity CLI, and access to your organization's GCP project.

If you followed the accompanying GCP authentication guide, restore the remote CLI paths:

```bash
export PATH="$HOME/.local/opt/gcp-access-linux/google-cloud-sdk/bin:$HOME/.local/bin:$PATH"
```

Use your actual SDK directory if installed elsewhere. Verify:

```bash
gcloud version
"$HOME/.local/bin/agy" --version
```

In VS Code's Extensions panel, install **Google Antigravity**, published by Google, into the **SSH: remote-host** environment.

## 2. Authenticate with your organization account

Skip this step if you already completed page 8 of the accompanying GCP authentication guide and have valid ADC credentials in `~/.config/gcloud-connectivity` for the intended account and project.

Otherwise, replace the placeholders and run:

```bash
export GCP_ACCOUNT="YOUR_GOOGLE_ACCOUNT"
export GCP_PROJECT="YOUR_PROJECT_ID"
export CLOUDSDK_CONFIG="$HOME/.config/gcloud-connectivity"

umask 077
mkdir -p "$CLOUDSDK_CONFIG"
chmod 700 "$CLOUDSDK_CONFIG"

gcloud auth application-default login "$GCP_ACCOUNT" \
  --project="$GCP_PROJECT" \
  --no-launch-browser
```

Open the printed URL in your local browser, sign in with your organization account, and paste the verification code into the waiting remote terminal. After successful sign-in, run:

```bash
gcloud auth application-default set-quota-project "$GCP_PROJECT"
```

Stop and resolve any command errors before continuing.

## 3. Prepare the extension's CLI backend

Google's extension deployment instructions require `agy` version **1.1.11 or later** for VS Code. Check the installed CLI and the extension's backend:

```bash
"$HOME/.local/bin/agy" --version
"$HOME/.gemini/bin/agy" --version
```

If the second binary is missing or outdated, copy a supported installed CLI:

```bash
mkdir -p "$HOME/.gemini/bin"
cp "$HOME/.local/bin/agy" "$HOME/.gemini/bin/agy"
```

Keep an existing newer backend. If the source CLI is older than the required version, update it through your organization's approved installation process first.

## 4. Provide ADC at the extension's default location

The accompanying guide stores ADC in a custom `gcloud-connectivity` directory. This extension setup uses the default `gcloud` directory.

```bash
mkdir -p "$HOME/.config/gcloud"

cp -i \
  "$HOME/.config/gcloud-connectivity/application_default_credentials.json" \
  "$HOME/.config/gcloud/application_default_credentials.json"

chmod 600 \
  "$HOME/.config/gcloud/application_default_credentials.json"
```

If prompted to overwrite, proceed only if you intend to replace the existing default ADC. If you decline, stop here and resolve which account's credentials the extension should use before continuing.

## 5. Configure the project, US location, and ADC authentication

Replace the placeholder, even if you skipped step 2:

```bash
export GCP_PROJECT="YOUR_PROJECT_ID"
```

Run this script on the remote system. It checks that the ADC quota project matches, backs up existing files, preserves other settings, and avoids printing credentials:

```bash
python3 - <<'PY'
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

home = Path.home()
project = os.environ["GCP_PROJECT"]
if not project or project == "YOUR_PROJECT_ID":
    raise SystemExit("Replace YOUR_PROJECT_ID before continuing.")

adc_path = home / ".config/gcloud/application_default_credentials.json"
config_path = home / ".gemini/config/config.json"
adc = json.loads(adc_path.read_text())
config = json.loads(config_path.read_text()) if config_path.exists() else {}

if adc.get("quota_project_id") != project:
    raise SystemExit(
        "ADC quota project does not match. Complete step 2 for the intended "
        "account and project, then refresh the copy in step 4."
    )
if not isinstance(config, dict):
    raise SystemExit("Existing Antigravity configuration must be a JSON object.")
user_settings = config.setdefault("userSettings", {})
if not isinstance(user_settings, dict):
    raise SystemExit("Existing userSettings must be a JSON object.")

adc["location"] = "us"
user_settings["enableAdc"] = True
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
os.umask(0o077)

for path, data in [(adc_path, adc), (config_path, config)]:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path.exists():
        backup = path.with_name(path.name + ".backup-" + stamp)
        shutil.copyfile(path, backup)
        backup.chmod(0o600)
    fd, temporary = tempfile.mkstemp(prefix="." + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(data, stream, indent=2)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)

print("US location and ADC authentication configured for the selected project.")
PY
```

The resulting configuration includes:

| File on remote system | Relevant settings |
|---|---|
| `~/.config/gcloud/application_default_credentials.json` | `quota_project_id` set to your project; `location` set to `us` |
| `~/.gemini/config/config.json` | `userSettings.enableAdc` set to `true` |

Your account identity comes from ADC sign-in. Do not add an email address or password to Antigravity's configuration file.

## 6. Reload VS Code and verify

In the VS Code window connected through Remote SSH:

1. Open the Command Palette.
2. Run **Developer: Reload Window**.
3. Open the Antigravity panel.
4. If a billing screen appears, select **Pay As You Go**, enter your organization's project ID, and select **United States**.
5. Under **Antigravity Settings → Account**, verify ADC authentication and the intended project.
6. Turn off telemetry as directed by Google's public-sector setup instructions.
7. Send a short message to confirm the connection.

Exports entered in an integrated terminal do not change the environment of an already-running extension. The saved ADC and configuration files above provide the extension's authentication settings.

## Reconnecting and refreshing credentials

These settings persist. Normally, reconnect through Remote SSH and open Antigravity without repeating the setup.

If credentials expire or authentication fails:

1. Repeat step 2 to authenticate again.
2. Refresh the copied credentials using step 4.
3. Repeat step 5 to restore the US location and confirm the project.
4. Reload VS Code and verify the account and project.

Regenerating ADC or setting its quota project can remove the `location` field. Reapply `"location": "us"` afterward.

Keep credential files and their backups private. Never commit them to a source repository or attach them to a support request.

## References and scope

- [Google: Deploy Antigravity for US public sector — IDE extensions](https://docs.cloud.google.com/docs/security/compliance/deploy-antigravity-us-public-sector#deploy_the_antigravity_ide_extensions)
- [Google: Antigravity for Visual Studio Code](https://antigravity.google/docs/ide/extensions/vscode/)

This document covers client authentication. Organization administrators manage project permissions, approved deployment settings, and network controls described in Google's deployment guide.

The ADC file placement, US location, and `enableAdc` configuration were verified in a working Remote SSH setup. Instructions prepared December 4, 2026; interface labels and version requirements may change.
