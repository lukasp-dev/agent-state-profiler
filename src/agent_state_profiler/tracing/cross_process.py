"""Link actions across processes: a server's actions name the client action that called them.

The agent runner calls the memory server and the env server over HTTP (MemoryArena's
`requests`-based clients); the env server calls the WebShop process the same way.

  client side  install_http_propagation(): every `requests` call made inside a traced
               action carries its id in the X-ASP-Action header (installed by
               trace.install_llm_observer, so in every traced process).
  server side  RemoteActionMiddleware (added to the FastAPI app by
               workloads/memoryarena/services.py and webshop_lite.py): the header becomes
               the remote_parent_action_id of the request's root actions, and each request
               is recorded as one http_request event (server-side time, including JSON
               (de)serialization, and request / response sizes).
"""
import functools
import time

from agent_state_profiler.tracing.action_context import ACTION_HEADER, CURRENT_ACTION, REMOTE_ACTION
from agent_state_profiler.tracing.events import event


def install_http_propagation():
    """Send the current action id with every `requests` call (idempotent)."""
    import requests
    original_request = requests.Session.request
    if getattr(original_request, '_asp', False):
        return

    @functools.wraps(original_request)
    def request(self, method, url, *args, **kwargs):
        action_id = CURRENT_ACTION.get()
        if action_id:
            headers = dict(kwargs.get('headers') or {})
            headers.setdefault(ACTION_HEADER, action_id)
            kwargs['headers'] = headers
        return original_request(self, method, url, *args, **kwargs)
    request._asp = True
    requests.Session.request = request


def _header_value(scope, header_name):
    wanted = header_name.lower()
    return next((value.decode() for key, value in scope.get('headers', [])
                 if key.decode().lower() == wanted), None)


class RemoteActionMiddleware:
    """ASGI middleware: X-ASP-Action -> remote parent of the request's root actions, plus one
    http_request event per request."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get('type') != 'http':
            return await self.app(scope, receive, send)
        remote_action = _header_value(scope, ACTION_HEADER)
        token = REMOTE_ACTION.set(remote_action)
        sizes = {'request_bytes': 0, 'response_bytes': 0, 'status': None}

        async def counting_receive():
            message = await receive()
            if message.get('type') == 'http.request':
                sizes['request_bytes'] += len(message.get('body', b''))
            return message

        async def counting_send(message):
            if message.get('type') == 'http.response.start':
                sizes['status'] = message.get('status')
            elif message.get('type') == 'http.response.body':
                sizes['response_bytes'] += len(message.get('body', b''))
            await send(message)

        started = time.monotonic_ns()
        try:
            await self.app(scope, counting_receive, counting_send)
        finally:
            event('http_request', path=scope.get('path'), method=scope.get('method'),
                  remote_parent_action_id=remote_action, start_mono_ns=started,
                  duration_ns=time.monotonic_ns() - started, **sizes)
            REMOTE_ACTION.reset(token)
