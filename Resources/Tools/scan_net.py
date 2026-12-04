#!/usr/bin/env python3
"""Fetching from Discogs: once per address, remembered, and retried when Discogs briefly refuses.

Facts:
- without an account Discogs allows about 25 requests per minute (answer 429 above that);
- every part of a release asks for the same data and photos.
So what was fetched comes from the cache (a folder with files, shared by all parts that run at the same time). A
429 or a fault at Discogs is no reason to fail a part: wait and try again.

The folder: SLEEVE_NET_CACHE (the bridge sets it to the job folder), otherwise a folder in the temporary folder."""
import hashlib, os, subprocess, tempfile, time, urllib.error, urllib.parse, urllib.request

UA = 'Sleeve/0.3.1'
TTL = 3600                       # how long (s) a fetched answer stays valid
WAITS = (2, 5, 12)               # waiting times (s) before a new attempt
NO_CONNECTION = ('No connection to Discogs. Check the internet connection and Sleeve’s network access; '
                 'you can also use your own reference photo.')


def cache_dir():
    d = os.environ.get('SLEEVE_NET_CACHE') or os.path.join(tempfile.gettempdir(), 'sleeve-net-cache')
    try:
        os.makedirs(d, exist_ok=True)
    except OSError:
        return None
    return d


def _cache_path(url):
    d = cache_dir()
    return os.path.join(d, hashlib.sha256(url.encode()).hexdigest()) if d else None


def _read_cache(url):
    p = _cache_path(url)
    try:
        if p and time.time() - os.path.getmtime(p) < TTL:
            with open(p, 'rb') as f:
                return f.read()
    except OSError:
        pass
    return None


def _write_cache(url, data):
    p = _cache_path(url)
    if not p or not data:
        return
    try:                                                   # write next to the target first, so another part never reads half a file
        tmp = f'{p}.{os.getpid()}.tmp'
        with open(tmp, 'wb') as f:
            f.write(data)
        os.replace(tmp, p)
    except OSError:
        pass


def _once(url):
    """One attempt. Returns (data, None), or (None, seconds to wait) for 'try again soon'; any other error is raised."""
    address = urllib.parse.urlsplit(url)
    token = os.environ.get('SLEEVE_DISCOGS_TOKEN', '').strip()
    authenticate = token and address.scheme == 'https' and address.netloc == 'api.discogs.com'
    request = urllib.request.Request(url, headers={'User-Agent': UA})
    if authenticate:
        request.add_unredirected_header('Authorization', f'Discogs token={token}')
    try:
        with urllib.request.urlopen(request, timeout=8) as r:
            return r.read(), None
    except urllib.error.HTTPError as error:
        if error.code == 429 or 500 <= error.code < 600:
            try:
                wait = float(error.headers.get('Retry-After') or 0)
            except (TypeError, ValueError):
                wait = 0
            return None, min(max(wait, 0), 30)
        if error.code == 401 and address.netloc == 'api.discogs.com':
            raise RuntimeError('Discogs requires a valid token. Check Sleeve Settings.') from error
        raise RuntimeError(f'fetch failed ({error.code}): {url}') from error
    except Exception as error:
        if getattr(getattr(error, 'reason', error), 'errno', None) in (13, 51, 64, 65):
            raise RuntimeError(NO_CONNECTION) from error
        if authenticate:
            raise RuntimeError(NO_CONNECTION) from error
        # if Python cannot do it (for example no certificates on this Mac), use curl
        r = subprocess.run(['curl', '-sSL', '-A', UA, '--connect-timeout', '8', '--max-time', '20',
                            '-w', '\n%{http_code}', url], capture_output=True)
        body, _, code = r.stdout.rpartition(b'\n')
        code = code.decode('ascii', 'ignore').strip()
        if r.returncode == 0 and code.startswith('2'):
            return body, None
        if code == '429' or code.startswith('5') or r.returncode in (28, 52, 56):   # too busy, a fault, or broken off half way
            return None, 0
        if r.returncode in (6, 7):                                                   # no name, no connection
            raise RuntimeError(NO_CONNECTION) from error
        raise RuntimeError(f'fetch failed ({code or r.returncode}): {url}') from error


def fetch(url, sleep=time.sleep):
    """The content of url (bytes): from the cache if present, otherwise fetched."""
    data = _read_cache(url)
    if data is not None:
        return data
    for attempt in range(len(WAITS) + 1):
        data, wait = _once(url)
        if data is not None:
            _write_cache(url, data)
            return data
        if attempt == len(WAITS):
            break
        sleep(max(wait or 0, WAITS[attempt]))
        data = _read_cache(url)                            # another part may have fetched it in the meantime
        if data is not None:
            return data
    raise RuntimeError('Discogs is not answering right now (too many requests or a fault on their side). Try again in a minute.')
