"""State accesses of the shopping environment: the external world the agent acts on.

Environment state is not memory the agent holds (configs/taxonomy/kind_taxonomy_states.json
lists these objects under external_objects). It spans two processes, which share ids: the
env server's client knows the WebShop env index as env_id, the same index the WebShop process
keys its sessions by.

  env.observation   page text the env server returns to the runner (plus the task's
                    instruction): one state per distinct text, EXTRACTED_FROM the WebShop
                    session it was read from. The runner finds the same text in its prompts.
  env.task_state    MemoryArena's purchase tracking in the env server (purchases, expense,
                    rounds, done); CREATE / UPDATE at reset, READ + UPDATE at step; a purchase
                    is EXTRACTED_FROM the WebShop session it was read from
  webshop.session   one WebShop browsing session (current page, search results, clicked
                    items); WebShop process. CREATE at create, UPDATE at reset / step, READ
                    at step (the action is applied to the current page), DELETE at close
  webshop.catalog   the product DB and search index (one); READ by a search (picked by the
                    index: non-sequential) and by a click on a product (one item by key)

Attached in the env server (workloads/memoryarena/services.py env) and in the WebShop process
(workloads/memoryarena/webshop_lite.py):

    observe(WebshopPlusEnvClient, 'step', 'webshop.step', include_self=True, around=around_env_step)
"""
import json
import os

from agent_state_profiler.tracing.action_context import current_action
from agent_state_profiler.tracing.states.core import PREVIEW, derive, emit, first_seen, text_size
from agent_state_profiler.tracing.states.runner import observation_id

ENV_SERVER = 'env server process'
WEBSHOP = 'WebShop process'
TASK_STATE_FIELDS = ('completed_steps', 'purchased_asins', 'purchased_prices', 'current_total_expense',
                     'round_count', 'episode_done', 'success')
PRODUCT_ID_PREFIX = 'B0'         # ASINs start with it: a click on one opens a product page
MAX_QUERY_CHARS = 200


# ------------------------------------------------------------------- env server
def around_env_observation(env, args, kwargs):
    """The observation the env server returns: CREATE once per distinct text."""
    action_id = current_action()

    def finish(result):
        text = result.get('state') if isinstance(result, dict) else None
        if not isinstance(text, str) or not text:
            return {}
        state_id = observation_id(text)
        if first_seen(state_id):
            emit('CREATE', state_id, 'env.observation', 'env-server', 'env server -> runner',
                 text_size(text), action_id=action_id, preview=text[:PREVIEW], text=text)
            env_id = result.get('upstream_env_id')
            if env_id is not None:
                derive(state_id, [f'webshop:session:{env_id}'], 'EXTRACTED_FROM', action_id=action_id)
        return {}
    return finish


def _task_state_id(env_client):
    return f'env:task_state:{getattr(env_client, "env_id", None)}'


def _task_state_size(env_client):
    text = json.dumps({name: getattr(env_client, name, None) for name in TASK_STATE_FIELDS}, default=str)
    return text_size(text)


def _purchases(env_client):
    return len(getattr(env_client, 'purchased_asins', None) or [])


def around_env_reset(env_client, args, kwargs):
    action_id = current_action()

    def finish(result):
        state_id = _task_state_id(env_client)
        emit('CREATE' if first_seen(state_id) else 'UPDATE', state_id, 'env.task_state', 'env-server',
             ENV_SERVER, _task_state_size(env_client), action_id=action_id)
        return {}
    return finish


def around_env_step(env_client, args, kwargs):
    action_id = current_action()
    state_id = _task_state_id(env_client)
    purchases_before = _purchases(env_client)
    if not first_seen(state_id):
        emit('READ', state_id, 'env.task_state', 'env-server', ENV_SERVER,
             _task_state_size(env_client), action_id=action_id)

    def finish(result):
        emit('UPDATE', state_id, 'env.task_state', 'env-server', ENV_SERVER,
             _task_state_size(env_client), action_id=action_id)
        if _purchases(env_client) > purchases_before:
            session = f'webshop:session:{getattr(env_client, "env_id", None)}'
            derive(state_id, [session], 'EXTRACTED_FROM', action_id=action_id)
        return {}
    return finish


# ------------------------------------------------------------------ WebShop process
def _page_size(server, env_idx):
    try:
        return {'bytes': len(server.env[env_idx].browser.page_source.encode('utf-8', 'replace'))}
    except Exception:
        return {}


def _catalog_size(server, env_idx):
    size = {}
    try:
        from env.env_systems.web_shopping_env.runtime.service.web_agent_site.utils import DEFAULT_FILE_PATH
        size['bytes'] = os.path.getsize(os.environ.get('MEMORYARENA_WEBSHOP_ITEMS_FILE') or DEFAULT_FILE_PATH)
    except Exception:
        pass
    try:
        size['items'] = len(server.env[env_idx].server.all_products)
    except Exception:
        pass
    return size


def _env_idx(args, kwargs):
    return args[0] if args else kwargs.get('env_idx')


def around_webshop_create(server, args, kwargs):
    action_id = current_action()

    def finish(env_idx):
        state_id = f'webshop:session:{env_idx}'
        if first_seen(state_id):
            emit('CREATE', state_id, 'webshop.session', 'webshop', WEBSHOP, _page_size(server, env_idx),
                 action_id=action_id)
        if first_seen('webshop:catalog'):
            emit('CREATE', 'webshop:catalog', 'webshop.catalog', 'webshop',
                 'WebShop process (products + search index)', _catalog_size(server, env_idx),
                 action_id=action_id)
        return {}
    return finish


def around_webshop_reset(server, args, kwargs):
    action_id = current_action()
    env_idx = _env_idx(args, kwargs)

    def finish(result):
        emit('UPDATE', f'webshop:session:{env_idx}', 'webshop.session', 'webshop', WEBSHOP,
             _page_size(server, env_idx), action_id=action_id)
        return {}
    return finish


def _emit_catalog_read(action, action_id):
    """A search reads the catalog through its index; a click on a product reads one item."""
    command = action.strip().lower()
    if command.startswith('search['):
        emit('READ', 'webshop:catalog', 'webshop.catalog', 'webshop', 'WebShop process (search index)',
             action_id=action_id, pattern='non-sequential', query=action[7:-1][:MAX_QUERY_CHARS])
        return
    if command.startswith('click['):
        clicked = command[6:-1].strip().upper()
        if clicked.startswith(PRODUCT_ID_PREFIX):
            emit('READ', 'webshop:catalog', 'webshop.catalog', 'webshop', 'WebShop process (one product by ASIN)',
                 action_id=action_id, pattern='non-sequential', asin=clicked)


def around_webshop_step(server, args, kwargs):
    action_id = current_action()
    env_idx = _env_idx(args, kwargs)
    action = str(args[1] if len(args) > 1 else kwargs.get('action', ''))
    state_id = f'webshop:session:{env_idx}'
    emit('READ', state_id, 'webshop.session', 'webshop', WEBSHOP, _page_size(server, env_idx), action_id=action_id)
    _emit_catalog_read(action, action_id)

    def finish(result):
        emit('UPDATE', state_id, 'webshop.session', 'webshop', WEBSHOP, _page_size(server, env_idx),
             action_id=action_id)
        return {}
    return finish


def around_webshop_close(server, args, kwargs):
    action_id = current_action()
    env_idx = _env_idx(args, kwargs)

    def finish(result):
        if result:
            emit('DELETE', f'webshop:session:{env_idx}', 'webshop.session', 'webshop', WEBSHOP,
                 action_id=action_id)
        return {}
    return finish
