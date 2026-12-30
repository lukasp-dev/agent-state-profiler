"""BEAM (long-term memory over 100K-10M token conversations) with one memory method, traced.

    python -m agent_state_profiler.workloads.beam.run --size 100K --chats 1,2 --method mem0 --out RUN_DIR

Started by scripts/run/beam.sh (after the model servers and, for the server methods, the
memory server are up); it is the traced agent runner of a BEAM run.

BEAM (third_party/BEAM, unmodified) gives, per conversation, chat.json and
probing_questions/probing_questions.json (10 question types). For every question the method
builds a context, the LLM answers, and BEAM's own evaluation (src/evaluation) scores the
answer with an LLM judge against the question's rubric.

Methods
  longcontext      BEAM's long-context method: the whole conversation as chat messages,
                   pruned from the head as BEAM does (prune_from_tail) to the context we have
  rag, light       BEAM's own RAG (pair chunks + dense retriever bge-small-en-v1.5) and LIGHT,
                   run through BEAM's code (src/answer_probing_questions)
  mem0 memgpt hipporag2 memorag server-bm25 server-longcontext
                   the shared memory server (the same backends as the MemoryArena and
                   AMA-Bench runs): each session of the conversation is added as BEAM's
                   USER/ASSISTANT pair text, then each question gets the memory context from
                   /memory/wrap_user_prompt and is answered with BEAM's RAG answer prompt

All LLM calls go to the run's own vLLM servers. BEAM's code names API models (gpt-4.1-mini
for the judge and for LIGHT, a Llama / Qwen endpoint from src/llms_config.json); this runner
supplies those objects (src.llm) pointing at the run's model instead, so the judge is the run's
model, not gpt-4.1-mini: a difference from the paper to state.

Output in --out:
  results/<size>/<chat>/<method>.json        BEAM's answer file (questions + llm_response)
  results/<size>/<chat>/eval_<method>.json   BEAM's per-question scores
  beam_summary.json                          mean score per question type and overall
Settings (environment): ASP_LLM_PORT / ASP_LLM_NAME / ASP_LLM_MODEL (tokenizer),
ASP_MEM_PORT, ASP_MEMORY_INIT_KWARGS, ASP_BEAM_CONTEXT_TOKENS (longcontext budget; default
ASP_MAX_MODEL_LEN minus the answer budget), ASP_BEAM_ANSWER_TOKENS (4096), ASP_BEAM (repo).
"""
import argparse
import json
import os
import re
import sys
import types
import uuid
from pathlib import Path

import requests

from agent_state_profiler.paths import REPO_ROOT
from agent_state_profiler.tracing.trace import event, install_llm_observer, observe

BEAM = Path(os.environ.get('ASP_BEAM', REPO_ROOT / 'third_party' / 'BEAM')).resolve()
SERVER_METHODS = {'mem0': 'mem0', 'memgpt': 'letta', 'hipporag2': 'hipporag', 'memorag': 'memorag',
                  'server-bm25': 'bm25', 'server-longcontext': 'long_context'}
BEAM_METHODS = ('longcontext', 'rag', 'light')
_CONTEXT = re.compile(r'<memory_context>(.*?)</memory_context>', re.DOTALL)
QUESTION_NOTE = """
            NOTE: Only provide the answer without any explanations.
            Question: {query}"""          # BEAM long-context question message, verbatim


def llm_url():
    return f"http://127.0.0.1:{os.environ['ASP_LLM_PORT']}/v1"


def chat_model(max_tokens):
    """A langchain ChatOpenAI on the run's LLM server (what BEAM's code calls .invoke on)."""
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=os.environ['ASP_LLM_NAME'], openai_api_key='local-placeholder',
                      openai_api_base=llm_url(), temperature=0, max_tokens=max_tokens, timeout=3600)


def install_beam_shims():
    """BEAM's src.llm builds API clients at import from src/llms_config.json; replace it with the
    run's model. Bedrock and Gemini clients are imported but unused here: stub them if absent."""
    sys.path.insert(0, str(BEAM))
    judge = chat_model(int(os.environ.get('ASP_BEAM_JUDGE_TOKENS', '4096')))
    llm = types.ModuleType('src.llm')
    llm.gpt_llm = llm.qwen_llm = llm.llama_llm = judge
    llm.english_only_regex = r'^[\t\n\r -~]*$'

    class BuildLLm:                                   # same constructor as BEAM's; local model
        def __init__(self, *a, **k):
            self.llm = judge

        def build_llm(self):
            return self.llm

        def get_llm(self):
            return self.llm
    llm.BuildLLm = BuildLLm
    import src  # noqa: F401  (BEAM's package)
    sys.modules['src.llm'] = llm
    for name in ('langchain_aws', 'google.generativeai'):
        try:
            __import__(name)
        except ImportError:
            mod = types.ModuleType(name)
            mod.ChatBedrockConverse = mod.configure = mod.GenerativeModel = None
            sys.modules[name] = mod
            if name == 'google.generativeai':
                g = sys.modules.setdefault('google', types.ModuleType('google'))
                g.generativeai = mod


def chat_messages(data, size):
    """BEAM's message order (long_term_memory_methods.probing_question_evaluation)."""
    batches = [b for plan in data for b in list(plan.values())[0]] if size == '10M' else data
    for batch in batches:
        for turn in batch['turns']:
            for m in turn:
                yield {'role': m['role'], 'content': m['content']}


def sessions(data, size):
    """Each BEAM batch (session) as BEAM's pair_chunk text: USER / ASSISTANT pairs."""
    batches = [b for plan in data for b in list(plan.values())[0]] if size == '10M' else data
    for batch in batches:
        parts = []
        for turn in batch['turns']:
            for i in range(0, len(turn), 2):
                pair = turn[i:i + 2]
                ans = pair[1]['content'] if len(pair) == 2 else 'N/A'
                parts.append(f"USER: {pair[0]['content']}\n\nASSISTANT: {ans}")
        if parts:
            yield '\n\n'.join(parts)


def _total_tokens(messages, enc):
    """BEAM's total_tokens (long_term_memory_methods.py): 4 per message + content + 2."""
    return 2 + sum(4 + len(enc.encode(m['content'])) for m in messages)


def prune_from_tail(messages, max_tokens, encoder):
    """BEAM's prune_from_tail, copied unchanged in behaviour (its module also imports
    langchain 0.3 APIs the run's venv does not have): when the chat is within 10,000 tokens
    of max_tokens, keep the newest messages worth max_tokens - 2,000, starting on a user turn."""
    if _total_tokens(messages, encoder) <= max_tokens - 10000:
        return messages
    count = 0
    for index, message in enumerate(reversed(messages)):
        count += _total_tokens([message], encoder)
        if count > max_tokens - 2000:
            kept = messages[-(index + 1):]
            return kept[1:] if len(kept) % 2 == 1 else kept
    return []


BEAM_ST_MODELS = ('BAAI/bge-small-en-v1.5',)


def _stage_beam_models():
    """BEAM's retrievers load SentenceTransformer models from ./models/<repo> and download them
    there only when that folder is missing (long_term_memory_methods._get_st_client). Runs are
    offline, so link each to the copy in the HF cache (scripts/setup/setup.sh fetched it) inside a
    work directory of the run, and work from there."""
    from huggingface_hub import snapshot_download
    work = Path(os.environ.get('ASP_OUT') or '.').resolve() / 'beam-work'
    for repo in BEAM_ST_MODELS:
        link = work / 'models' / repo
        if not link.exists():
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(snapshot_download(repo, local_files_only=True))
    os.chdir(work)


class Answerer:
    """One method over one conversation; answer(question) -> response text."""

    def __init__(self, method, chat_dir, size, out_dir):
        self.method, self.chat_dir, self.size, self.out_dir = method, Path(chat_dir), size, out_dir
        self.data = json.load(open(self.chat_dir / 'chat.json'))
        self.answer_tokens = int(os.environ.get('ASP_BEAM_ANSWER_TOKENS', '4096'))
        self.state = {}
        if method in SERVER_METHODS:
            self._server_setup()
        elif method == 'longcontext':
            self._longcontext_setup()
        else:
            _stage_beam_models()

    # ---- long context (BEAM's, with the run's tokenizer and context)
    def _longcontext_setup(self):
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(os.environ['ASP_LLM_MODEL'])

        class Enc:
            def encode(self, text):
                return tok.encode(text, add_special_tokens=False)
        budget = int(os.environ.get('ASP_BEAM_CONTEXT_TOKENS') or
                     int(os.environ.get('ASP_MAX_MODEL_LEN', '131072')) - self.answer_tokens - 1024)
        msgs = list(chat_messages(self.data, self.size))
        kept = prune_from_tail(messages=msgs, max_tokens=budget, encoder=Enc())
        self.messages = kept or msgs
        self.model = chat_model(self.answer_tokens)
        event('beam_context', method='longcontext', messages=len(msgs), kept=len(self.messages), budget_tokens=budget)

    # ---- shared memory server
    def _post(self, path, payload):
        r = self.http.post(self.base_url + path, json=payload, timeout=float(os.environ.get('ASP_MEMORY_TIMEOUT', '7200')))
        r.raise_for_status()
        return r.json()

    def _server_setup(self):
        port = os.environ.get('ASP_MEM_PORT', '18000')
        self.base_url = os.environ.get('ASP_MEMORY_URL', f'http://127.0.0.1:{port}').rstrip('/')
        self.http = requests.Session()
        self.backend = SERVER_METHODS[self.method]
        self.user_id = f'beam-{uuid.uuid4().hex[:12]}'
        payload = {'user_id': self.user_id, 'memory_system_name': self.backend}
        kw = json.loads(os.environ.get('ASP_MEMORY_INIT_KWARGS') or '{}')
        if kw:
            payload['init_kwargs'] = kw
        self._post('/memory/initialize', payload)
        n = 0
        for n, text in enumerate(sessions(self.data, self.size), 1):
            self.add_session(n, text)
        event('beam_memory_built', method=self.method, sessions=n)
        self.model = chat_model(self.answer_tokens)

    def add_session(self, session_idx, text):
        return self._post('/memory/add', {'user_id': self.user_id, 'memory_system_name': self.backend, 'chunk': text})

    # ---- answering
    def answer(self, question):
        if self.method == 'longcontext':
            msgs = self.messages + [{'role': 'user', 'content': QUESTION_NOTE.format(query=question)}]
            return self.model.invoke(msgs).content
        if self.method in SERVER_METHODS:
            data = self._post('/memory/wrap_user_prompt', {'user_id': self.user_id, 'memory_system_name': self.backend,
                                                           'question': question})
            prompt = data.get('prompt') or ''
            m = _CONTEXT.search(prompt)
            context = m.group(1).strip() if m else prompt
            from src.prompts import answer_generation_for_rag
            return self.model.invoke(answer_generation_for_rag.replace('<context>', context).replace('<question>', question)).content
        # BEAM's own rag / light
        from src.answer_probing_questions.long_term_memory_methods import probing_question_evaluation
        cfg = {'retrieval_method': 'pair_chunk' if self.method == 'rag' else 'light', 'retriever': 'dense',
               'k': int(os.environ.get('ASP_BEAM_K', '5'))}
        llm = sys.modules['src.llm']
        res = probing_question_evaluation(
            query=question, chat_directory=str(self.out_dir), chat_address=str(self.chat_dir / 'chat.json'),
            chat_size=self.size, evaluation_type='rag', gpt_llm=llm.gpt_llm, qwen_llm=llm.qwen_llm,
            model=chat_model(self.answer_tokens), retrieval_config=cfg,
            saved_retriever=self.state.get('retriever'), chunks=self.state.get('chunks'),
            short_term_chunks=self.state.get('short_term_chunks'), scratch_pad=self.state.get('scratch_pad'))
        response, retriever, chunks, short_term, pad = res
        if not self.state:
            self.state = dict(retriever=retriever, chunks=chunks, short_term_chunks=short_term, scratch_pad=pad)
        return response


def run_episode(step_num, chat_dir, size, method, out_dir):
    """One conversation: build the method's memory, answer every probing question, then BEAM's
    evaluation. (Named run_episode so trace.episode_locals tags actions with step / turn.)"""
    out_dir.mkdir(parents=True, exist_ok=True)
    questions = json.load(open(chat_dir / 'probing_questions' / 'probing_questions.json'))
    per_type = int(os.environ.get('ASP_BEAM_MAX_QUESTIONS') or 0)   # smoke tests: first N per question type
    if per_type:
        questions = {k: v[:per_type] for k, v in questions.items()}
    answerer = Answerer(method, chat_dir, size, out_dir)
    answers, turn_idx = {}, 0
    for qtype, qs in questions.items():
        answers[qtype] = []
        for q in qs:
            turn_idx += 1
            try:
                response = answer_question(answerer, q['question'])
            except Exception as e:                    # BEAM records the error as the answer too
                response = f'Error in {qtype} question type and {q["question"]}: {type(e).__name__}: {e}'
                event('beam_answer_error', chat=chat_dir.name, qtype=qtype, error=repr(e))
            answers[qtype].append(dict(q, llm_response=response))
        # closed here, not left to the garbage collector: a still-open earlier handle flushed
        # into the rewritten file and left two JSON documents in it (job 17854493)
        (out_dir / f'{method}.json').write_text(json.dumps(answers, indent=2))
    failed = sum(r['llm_response'].startswith('Error in ') for v in answers.values() for r in v)
    if failed == turn_idx:            # nothing was answered: judging error strings would score them
        raise RuntimeError(f'chat {chat_dir.name}: every {method} answer failed (see beam_answer_error events)')
    if failed:
        print(f'chat {chat_dir.name}: {failed}/{turn_idx} answers failed', flush=True)
    evaluate(chat_dir, out_dir, method)
    return json.load(open(out_dir / f'eval_{method}.json'))


def evaluate(chat_dir, out_dir, method):
    """BEAM's evaluation (LLM judge per rubric item); traced as beam.evaluate, apart from the turns."""
    from src.evaluation.run_evaluation import run_evaluation
    run_evaluation(probing_questions_address=str(chat_dir / 'probing_questions' / 'probing_questions.json'),
                   answers_directory=str(out_dir / f'{method}.json'),
                   output_address=str(out_dir / f'eval_{method}.json'), model=sys.modules['src.llm'].gpt_llm)


def answer_question(answerer, question):
    return answerer.answer(question)


def _mean(values):
    return sum(values) / len(values) if values else None


def score(evals):
    """Per question type: mean over questions of the mean over rubric items, as BEAM's
    report_results (event_ordering uses tau_norm, the others llm_judge_score)."""
    out = {}
    for qtype, items in evals.items():
        vals = []
        for objects in items:
            objs = objects if isinstance(objects, list) else [objects]
            key = 'tau_norm' if qtype == 'event_ordering' else 'llm_judge_score'
            s = [o.get(key, 0) or 0 for o in objs if isinstance(o, dict)]
            if s:
                vals.append(sum(s) / len(s))
        out[qtype] = sum(vals) / len(vals) if vals else None
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--size', choices=['100K', '500K', '1M', '10M'], default='100K')
    ap.add_argument('--chats', default='1', help='conversation ids, e.g. 1,2,3 (directories under chats/<size>)')
    ap.add_argument('--method', required=True, choices=list(BEAM_METHODS) + list(SERVER_METHODS))
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--summary', default='beam_summary.json',
                    help='file name under --out for the scores (concurrent agents: one per agent, merged by beam/summary.py)')
    a = ap.parse_args()
    a.out = a.out.resolve()              # rag / light work from a directory under it (_stage_beam_models)

    install_beam_shims()
    from agent_state_profiler.tracing import state_access as st
    install_llm_observer(around=st.around_runner_llm)
    observe(Answerer, '_server_setup', 'beam.memory_build')
    observe(Answerer, '_longcontext_setup', 'beam.memory_build')
    observe(Answerer, 'add_session', 'beam.add_session')
    observe(Answerer, '_post', 'memory.http', around=st.around_runner_memory_post)
    observe(_Turn, 'answer', 'agent.generate_action')
    observe(_Eval, 'run', 'beam.evaluate')
    sys.modules[__name__].evaluate = _traced_evaluate
    # each question is one agent turn (turn_table / Turns tab), each conversation one step
    sys.modules[__name__].answer_question = _traced_answer
    event('session_start', definition='BEAM run', size=a.size, chats=a.chats, method=a.method)
    summary = {}
    try:
        for step_num, cid in enumerate(a.chats.split(','), 1):
            chat_dir = BEAM / 'chats' / a.size / cid.strip()
            event('episode_start', episode_step=step_num, chat=cid)
            evals = run_episode(step_num, chat_dir, a.size, a.method, a.out / 'results' / a.size / cid.strip())
            summary[cid] = score(evals)
            event('episode_end', episode_step=step_num, chat=cid, scores=summary[cid])
    except BaseException as e:
        event('session_end', status='error', error=f'{type(e).__name__}: {e}')
        raise
    question_types = sorted({qtype for scores in summary.values() for qtype in scores})
    per_type = {qtype: _mean([scores[qtype] for scores in summary.values() if scores.get(qtype) is not None])
                for qtype in question_types}
    result = dict(size=a.size, method=a.method, chats=summary, per_type=per_type,
                  overall=_mean([v for v in per_type.values() if v is not None]),
                  judge=os.environ.get('ASP_LLM_NAME'))
    (a.out / a.summary).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    event('session_end', status='runner_returned')


# observe() wraps methods, so the two module-level steps that should be traced actions are
# routed through these static methods once main() installs the hooks: run_episode calls
# answer_question / evaluate by their module-level names, which main() rebinds to
# _traced_answer / _traced_evaluate.
class _Turn:
    """Answering one question, traced as the agent's action of that turn."""
    @staticmethod
    def answer(answerer, question):
        return answerer.answer(question)


class _Eval:
    """BEAM's evaluation of one conversation, traced as beam.evaluate."""
    @staticmethod
    def run(chat_dir, out_dir, method):
        return _evaluate_impl(chat_dir, out_dir, method)


_evaluate_impl = evaluate


def _traced_evaluate(chat_dir, out_dir, method):
    return _Eval.run(chat_dir, out_dir, method)


def _traced_answer(answerer, question):
    return _Turn.answer(answerer, question)


if __name__ == '__main__':
    main()
