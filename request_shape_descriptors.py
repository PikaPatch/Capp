#!/usr/bin/env python3
"""Request the cell shape descriptors, volume and surface area for a completed Capp job."""
import argparse
import json
import os
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import UUID


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job_id', type=UUID, help='Job UUID from Capp')
    parser.add_argument('--api', default='http://127.0.0.1:8011', help='Capp API base URL')
    parser.add_argument('--wait', action='store_true', help='Poll until the CSV is ready')
    args = parser.parse_args()
    token = os.environ.get('CAPP_JOB_TOKEN')
    if not token:
        parser.error('Set CAPP_JOB_TOKEN to the bearer token returned when the job was created.')
    url = f'{args.api.rstrip("/")}/jobs/{args.job_id}/shape-descriptors'
    method = 'POST'
    try:
        while True:
            request = Request(url, method=method, headers={'Authorization': f'Bearer {token}'})
            with urlopen(request, timeout=30) as response:
                state = json.load(response)
            if not args.wait or state['status'] not in ('queued', 'running'):
                print(json.dumps(state))
                return int(state['status'] == 'failed')
            time.sleep(1)
            method = 'GET'
    except HTTPError as exc:
        parser.exit(1, f'Capp returned HTTP {exc.code}: {exc.read().decode(errors="replace")}\n')
    except (URLError, TimeoutError) as exc:
        parser.exit(1, f'Could not reach Capp: {exc}\n')


if __name__ == '__main__':
    sys.exit(main())
