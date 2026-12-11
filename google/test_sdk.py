"""Test the Google Gen AI SDK with existing user ADC and the US endpoint.

Run from the project root: python google/test_sdk.py
No API key or project identifier needs to be embedded in this file.
"""

import json
import os
from pathlib import Path
import socket

import google.auth
from google import genai
from google.genai.types import HttpOptions


def main():
    # IPv4 avoids the connection delays observed on the remote login node.
    # This affects only this Python process, not the environment or the system.
    original_getaddrinfo = socket.getaddrinfo

    def ipv4_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
        if family == socket.AF_UNSPEC:
            family = socket.AF_INET
        return original_getaddrinfo(host, port, family, type, proto, flags)

    socket.getaddrinfo = ipv4_getaddrinfo
    try:
        config_dir = Path(os.environ.get('CLOUDSDK_CONFIG', str(Path.home() / '.config/gcloud')))
        adc_path = Path(os.environ.get(
            'GOOGLE_APPLICATION_CREDENTIALS',
            str(config_dir / 'application_default_credentials.json'),
        ))
        adc = json.loads(adc_path.read_text())
        project = os.environ.get('GOOGLE_CLOUD_PROJECT') or adc.get('quota_project_id')
        if not project:
            raise SystemExit('Set GOOGLE_CLOUD_PROJECT to your organization project ID.')
        credentials, _ = google.auth.load_credentials_from_file(
            str(adc_path), scopes=['https://www.googleapis.com/auth/cloud-platform'],
            quota_project_id=project,
        )
        print('Calling Gemini through the US endpoint using ADC...', flush=True)
        with genai.Client(
            enterprise=True,
            project=project,
            location='us',
            credentials=credentials,
            http_options=HttpOptions(api_version='v1', timeout=30000),
        ) as client:
            response = client.models.generate_content(
                model='gemini-3.8-flash',
                contents='How does AI work? Answer in one short sentence.',
                config={'max_output_tokens': 256},
            )
            if not response.text:
                raise SystemExit('The API returned no answer text.')
            print(response.text)
    finally:
        socket.getaddrinfo = original_getaddrinfo


if __name__ == '__main__':
    main()
