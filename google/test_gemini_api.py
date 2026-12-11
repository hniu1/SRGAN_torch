#!/usr/bin/env python3
"""Send a small Gemini REST request using existing user ADC and curl; no SDK needed.

Defaults to the configured ADC quota project and Google's US multi-region endpoint.
Uses IPv4 to avoid slow IPv6 connections on some remote login nodes.
Credentials travel through subprocess stdin, never through command arguments.
"""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from urllib.parse import urlencode


def post(url, body, headers):
    config = '\n'.join([
        'url = ' + json.dumps(url),
        *['header = ' + json.dumps(key + ': ' + value) for key, value in headers.items()],
        'data = ' + json.dumps(body),
    ])
    result = subprocess.run(
        ['curl', '-4', '--silent', '--show-error', '--connect-timeout', '10',
         '--max-time', '45', '--write-out', '\n%{http_code}', '--config', '-'],
        input=config, capture_output=True, text=True, timeout=50,
    )
    if result.returncode:
        raise RuntimeError(f'HTTPS request failed (curl exit {result.returncode}).')
    body, status = result.stdout.rsplit('\n', 1)
    return int(status), json.loads(body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='gemini-3.8-flash')
    parser.add_argument('--project', default=os.environ.get('GOOGLE_CLOUD_PROJECT'))
    parser.add_argument('--prompt', default='Reply with exactly: API connection successful.')
    args = parser.parse_args()
    adc_path = Path(os.environ.get(
        'GOOGLE_APPLICATION_CREDENTIALS',
        str(Path(os.environ.get('CLOUDSDK_CONFIG', str(Path.home() / '.config/gcloud')))
            / 'application_default_credentials.json'),
    ))
    try:
        adc = json.loads(adc_path.read_text())
    except (OSError, ValueError):
        parser.error('Cannot read ADC. Complete gcloud auth application-default login first.')
    project = args.project or adc.get('quota_project_id')
    if not project:
        parser.error('Set GOOGLE_CLOUD_PROJECT or supply --project YOUR_PROJECT_ID.')
    if not re.fullmatch(r'[a-zA-Z0-9._:-]+', project + args.model):
        parser.error('Invalid project or model identifier.')
    if not shutil.which('curl'):
        parser.error('curl is required.')
    if adc.get('type') != 'authorized_user':
        parser.error('This test supports user ADC from gcloud auth application-default login.')
    print('Refreshing ADC access token (credentials will not be printed)...', flush=True)
    try:
        token_status, token_result = post(
            'https://oauth2.googleapis.com/token',
            urlencode({
                'grant_type': 'refresh_token',
                **{key: adc[key] for key in ['client_id', 'client_secret', 'refresh_token']},
            }),
            {'Content-Type': 'application/x-www-form-urlencoded'},
        )
    except (subprocess.TimeoutExpired, RuntimeError, ValueError, KeyError):
        print('ADC refresh failed; check network access and credential file format.', file=sys.stderr)
        return 1
    if token_status != 200:
        print(f'ADC refresh rejected (HTTP {token_status}). Renew ADC login if necessary.',
              file=sys.stderr)
        return 1
    token = token_result.get('access_token')
    if not token:
        print('ADC refresh returned no token.', file=sys.stderr)
        return 1
    endpoint = 'https://aiplatform.us.rep.googleapis.com'
    url = (f'{endpoint}/v1/projects/{project}/locations/us/'
           f'publishers/google/models/{args.model}:generateContent')
    payload = {
        'contents': [{'role': 'user', 'parts': [{'text': args.prompt}]}],
        'generationConfig': {'maxOutputTokens': 128},
    }
    headers = {
        'Authorization': f'Bearer {token}',
        'Content-Type': 'application/json',
        'x-goog-user-project': project,
    }
    print(f'Calling {args.model} through the US endpoint...', flush=True)
    try:
        status, result = post(url, json.dumps(payload), headers)
    except (subprocess.TimeoutExpired, RuntimeError, ValueError) as exc:
        print(f'API request failed: {type(exc).__name__}. Check network access.', file=sys.stderr)
        return 1
    if status != 200:
        error = result.get('error', {})
        message = str(error.get('message', 'Request rejected.')).replace(project, 'YOUR_PROJECT_ID')
        print(f'HTTP {status}: {error.get("status", "API_ERROR")}: {message}', file=sys.stderr)
        return 1
    print(f'HTTP {status}')
    texts = [part['text']
             for candidate in result.get('candidates', [])
             for part in candidate.get('content', {}).get('parts', [])
             if part.get('text') and not part.get('thought')]
    if not texts:
        print('API returned no answer text; inspect model output limits or prompt feedback.',
              file=sys.stderr)
        return 1
    print('\n'.join(texts))
    usage = result.get('usageMetadata', {})
    print('Token usage:', json.dumps({key: usage[key] for key in
          ['promptTokenCount', 'candidatesTokenCount', 'thoughtsTokenCount', 'totalTokenCount']
          if key in usage}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
