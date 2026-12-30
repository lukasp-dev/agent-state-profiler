"""report.md of one shopping run (in Korean): what ran, and its Action–State graph.

Runs after export_graph.py at the end of the shopping runner (workloads/shopping/run.py), or
by hand on a finished run directory:

    ASP_OUT=<run dir> python -m agent_state_profiler.workloads.shopping.report

Reads from the run directory graph.json, trace.jsonl and graph_views/*.mmd (export_graph.py),
task.json and config.json (the run's inputs), run_manifest.json (per-run setup, written by
scripts/run/shopping.sh; optional), results/**/summary.json and memory-server.log. Sections:
1 benchmark, task, commands and results; 2 session scope; 3 the actions in order; 4 the
states; 5 the graph per product episode (Mermaid); 6 open design decisions.
"""
import datetime
import json

from agent_state_profiler.paths import out_dir

CELL_CHARS = 240
NO_STATES = '—'


def cell(value):
    """value as one Markdown table cell."""
    return str(value).replace('|', '/').replace('\n', ' ')[:CELL_CHARS]


def stamp(ns):
    return datetime.datetime.fromtimestamp(ns / 1e9, datetime.timezone.utc).isoformat()


def _read_json(path):
    return json.loads(path.read_text())


class RunFiles:
    """Everything the report reads from the run directory."""

    def __init__(self, out):
        self.out = out
        self.graph = _read_json(out / 'graph.json')
        self.events = [json.loads(line) for line in (out / 'trace.jsonl').read_text().splitlines()]
        self.task = _read_json(out / 'task.json')
        self.config = _read_json(out / 'config.json')
        manifest = out / 'run_manifest.json'
        self.manifest = _read_json(manifest) if manifest.exists() else {}
        self.starts = [e for e in self.events if e['kind'] == 'session_start']
        self.ends = [e for e in self.events if e['kind'] == 'session_end']


# ------------------------------------------------------------------- 1. the run
def _setup_line(manifest):
    if manifest:
        # run_manifest.json keys before 2026-12-29 (Mem0 only): mem0_setup; since: memory_system + memory_setup
        system = manifest.get('memory_system', 'mem0')
        setup = manifest.get('memory_setup') or manifest.get('mem0_setup')
        if system == 'mem0':
            return (f'- LLM: {manifest["llm"]}, agent와 Mem0 추출에 같은 endpoint 사용. Embedding: {manifest["embedding"]}. '
                    f'Mem0: {setup}, Qdrant local + SQLite.')
        return (f'- LLM: {manifest["llm"]}, agent와 memory system({system})에 같은 endpoint 사용. '
                f'Embedding: {manifest["embedding"]}. Memory system: {system}, {setup}.')
    return ('- LLM: 로컬 Qwen2.5-7B-Instruct / vLLM, agent와 Mem0 추출에 같은 endpoint 사용. '
            'Embedding: 로컬 all-MiniLM-L6-v2 CPU. Mem0: vendored OSS, Qdrant local + SQLite.')


def run_section(run):
    graph, task, manifest = run.graph, run.task, run.manifest
    return [
        '# 실제 shopping 실행과 Action–State 매핑', '',
        f'상태: **{graph["status"]}**. 아래 표는 trace에서 관측한 호출과 객체에만 근거한다.', '',
        '## 1. Benchmark, task, 명령, 결과', '',
        '- Benchmark: 공식 MemoryArena `ZexueHe/memoryarena`, 실제 loader 설정 `bundled_shopping` / `test`.',
        f'- Task: `{task["task_id"]}` (HF row ID {task["metadata"]["hf_id"]}), {len(task["steps"])}개 제품을 순서대로 '
        f'구매하는 원본 bundle.',
        '- 선택 기준: 공식 전체 task 중 구매 단계 수 최소 → 지시문 길이 최소 → row ID 순. task를 새로 만들거나 목표 제품을 '
        '바꾸지 않았다.',
        _setup_line(manifest),
        f'- 제한: 제품별 최대 {run.config["task_specific"]["max_steps"]} action turn. 실패해도 재시도 benchmark를 '
        f'추가하지 않는다.',
        '- 상품 universe와 검색 인덱스는 공식 full 자료. `Buy Now`는 로컬 benchmark의 simulated purchase이며 외부 '
        '주문·결제와 연결하지 않는다.', '',
        '실제 제출 명령:', '```bash', 'scripts/run/shopping.sh  # slurm job ' + str(manifest.get('slurm_job_id')), '```',
        'GPU job 안에서 실행한 명령:', '```bash',
        f'python -m agent_state_profiler.workloads.shopping.run --config {run.out / "config.json"}', '```', '',
    ]


def results_section(run):
    lines = []
    if run.ends:
        ending = {k: v for k, v in run.ends[-1].items() if k in ['status', 'error']}
        lines.append('실행 종료: `' + cell(ending) + '`.')
    results = run.out / 'results'
    for path in sorted(results.rglob('summary.json')) if results.exists() else []:
        lines += ['', f'실제 summary `{path.relative_to(run.out)}`:', '```json', path.read_text().strip(), '```']
    for e in run.events:
        if e['kind'] == 'episode_end':
            artifact = e['artifact']
            lines.append(f'- 제품 단계 {e.get("step")}: turns={len(artifact.get("turns", []))}, '
                         f'done={artifact.get("done")}, reward={artifact.get("reward")}, '
                         f'error={artifact.get("error")}; info={cell(artifact.get("info"))}')
    lines += _missing_utils_note(run.out)
    record_count = sum('Qdrant' in s['storage'] for s in run.graph['states'])
    lines += ['', f'관측된 persistent Mem0 record: {record_count}개. streaming SDK create의 반환 시각은 stream handle '
                  f'반환 시각이며 전체 토큰 생성 종료 시각으로 해석하지 않는다. LLM 호출 PID는 호출한 client 위치이며 '
                  f'vLLM 추론 프로세스는 vllm.log에 별도로 있다.']
    return lines


def _missing_utils_note(out):
    """A setup defect seen in one run: the memory server logged missing `utils` imports."""
    log_path = out / 'memory-server.log'
    memory_log = log_path.read_text() if log_path.exists() else ''
    missing_utils = memory_log.count("No module named 'utils'")
    if not missing_utils:
        return []
    return ['', f'**실행 중 확인한 설정 결함:** 첫 제품의 Mem0 저장 시 vendored OpenAILLM가 요구하는 공용 '
                f'`utils.llm_utils` 패키지가 빠져 {missing_utils}건의 내부 오류 로그가 발생했다. 해당 쓰기는 HTTP 200과 '
                f'빈 results를 반환했으므로 저장 성공으로 세지 않는다. 실행 도중 원본 저장소의 utils 패키지를 복원했고, '
                f'이후 생성된 memory record만 그래프에 포함했다. task를 처음부터 재실행하지 않았다. 복원 기록은 '
                f'setup_events.jsonl에 있다.']


# ----------------------------------------------------------------- 2. session
def session_section(run):
    lines = ['', '## 2. Session 범위', '',
             f'`session_id = {run.graph["session_id"]}`. 원본 bundled task 하나 전체를 한 session으로 잡았다. 내부 6개 '
             f'product episode는 같은 bundle의 budget/compatibility 의존성과 같은 Mem0 user scope를 공유하기 때문이다. '
             f'benchmark 내부의 product별 UUID/task_id, upstream reset의 session_id=0과 연구용 session_id는 구분한다.']
    if run.starts:
        lines.append(f'- 시작: runner.main 진입 직전 session_start ({stamp(run.starts[0]["time_ns"])}).')
    if run.ends:
        lines.append(f'- 종료: runner.main 반환/예외 직후 session_end ({stamp(run.ends[-1]["time_ns"])}).')
    lines += ['- Session 종료는 state 삭제가 아니다. Mem0/Qdrant/SQLite 및 저장 결과는 session 뒤에도 남는다.',
              '- 이 파일은 persistent graph의 한 session view이며 session별 state 삭제·분리 정책을 구현한 것이 아니다. '
              'Mem0 record의 실제 identity는 UUID이며 S 번호는 이 export의 표시 ID다. Session은 그래프 node가 아니라 '
              '각 Action의 session_id다. PID/thread/host는 graph.json.runtime_bindings로 분리한다.', '']
    return lines


# ----------------------------------------------------------------- 3. actions
def actions_section(run):
    graph = run.graph
    lines = ['## 3. 실제 호출 순서', '',
             '시작 timestamp 순. 중첩·병렬 호출은 겹칠 수 있으므로 행 순서를 의존 관계로 해석하지 않는다. 원본 trace에는 '
             '시작·종료 timestamp, parent_action_id, PID, thread가 있다.', '',
             '| 순서 | session_id | action_id | 수행 내용 | 읽은 state | 생성/갱신한 state |', '|---:|---|---|---|---|---|']
    for number, action in enumerate(graph['actions'], 1):
        edges = [e for e in graph['action_state_edges'] if e['action_id'] == action['action_id']]
        reads = ', '.join(e['state_id'] for e in edges if e['access'] == 'READ') or NO_STATES
        writes = ', '.join(e['state_id'] + ' ' + e['access'] for e in edges if e['access'] != 'READ') or NO_STATES
        description = action['operation'] + ' [' + action['status'] + ']'
        if action.get('episode_step') is not None:
            description += f' product={action["episode_step"]}, turn={action.get("turn_idx")}'
        lines.append(f'| {number} | {graph["session_id"]} | {action["action_id"]} | {cell(description)} | '
                     f'{reads} | {writes} |')
    return lines


# ------------------------------------------------------------------ 4. states
def _lifetime(state, out):
    if 'Qdrant' in state['storage'] or str(out / 'results') in state['storage']:
        return '디스크 보관; 실행 종료 후에도 존재'
    return '관측 마지막 ' + stamp(state['last_observed_ns']) + '까지 확인; 해제 미계측'


def states_section(run):
    lines = ['', '## 4. State 목록', '',
             '| state_id | 실제 코드상의 객체/저장 위치 | 내용·역할 | 생성 시점 | 보관 수명 |', '|---|---|---|---|---|']
    for state in run.graph['states']:
        lines.append(f'| {state["state_id"]} | {cell(state["storage"])} | {cell(state["role"])} | '
                     f'{cell(state["creation"])} / 최초 관측 {stamp(state["created_or_first_observed_ns"])} | '
                     f'{_lifetime(state, run.out)} |')
    lines += [
        '',
        '각 state의 실제 내용과 관측 버전은 `state_snapshots/`에 저장했다. runner turns append는 다음 객체 snapshot의 '
        '길이 증가로 확인하며 R 보관 Action에 매핑한다. 이 UPDATE의 정확한 시각 대신 관측 구간 상한을 기록한다. Python '
        'id는 해당 PID 안에서만 의미가 있다. id와 길이를 함께 사용해 교체된 conversation/prompt 목록을 구분하며, '
        'append되는 turns 목록은 같은 state ID를 유지한다.', '',
        '### 코드에서 확인한 사실과 매핑 선택', '',
        '- **사실:** `_clone_api_messages`는 새 list와 message dict들을 만든다. 이후 conversation은 '
        '`input_messages + [...]`로 새 outer list를 만든다. 앞부분 message dict는 공유된다. 따라서 prompt와 '
        'conversation을 하나의 동일 객체로 합치지 않았다.',
        '- **사실:** `agent.turns`와 runner `turns`는 서로 다른 list다. 같은 observation dict가 양쪽 turn에 참조되는지는 '
        'raw trace의 `observation_aliases`에서 확인한다. 이 공유를 별도 observation 복사로 계산하지 않는다.',
        '- **사실:** 환경 응답은 HTTP JSON으로 전달되므로 agent observation은 외부 환경의 메모리 객체와 다르다. '
        'WebshopPlusEnvClient의 구매 추적 상태는 관측했지만, 별도 upstream 프로세스의 `SimServer.user_sessions` '
        'page/options도 별도 state로 계측했다. 관찰된 실제 메모리 객체와 HTTP로 복사된 observation을 같은 state로 '
        '합치지 않는다.',
        '- **사실:** local Qdrant insert/update/search/get은 실제 memory UUID를 사용한다. 여러 검색이 같은 UUID를 '
        '반환하면 같은 state ID다. 같은 텍스트를 HTTP로 복사한 chunk는 PID별 다른 state이며 `COPIED_FROM`으로 '
        '구분했다.',
        '- **매핑 선택:** conversation, prompt, history는 container 단위, Mem0는 record UUID 단위, 외부 구매 tracker는 '
        '객체 aggregate 단위로 잡았다. 모든 변수·일시적 embedding·LLM 응답을 state로 만들지 않았다.',
        '- **매핑 선택:** prompt assembly와 보관 동작은 실제 실행 line checkpoint를 Action으로 표현했다. 초기값/파일 '
        '저장의 생성 action을 직접 계측하지 못한 경우 creator를 추측하지 않고 first observed로 표시했다.',
        '- 메모리 사용량·성능 비교는 수행하지 않았다. 강제 객체 참조 유지나 allocator/kernel 계층은 추가하지 않았다.', '',
    ]
    return lines


# -------------------------------------------------------------------- 5. graph
def _view_blocks(out):
    return '\n'.join('\n### ' + path.stem + '\n\n```mermaid\n' + path.read_text().strip() + '\n```\n'
                     for path in sorted((out / 'graph_views').glob('*.mmd')))


def graph_section(run):
    return [
        '## 5. 관측 Action–State 그래프', '',
        '실선은 Action–State READ/CREATE/UPDATE. 점선은 코드와 호출 provenance로 확인한 파생/복사 관계만 나타낸다. '
        '시간적 선후 관계만으로 State–State edge를 만들지 않았다. runtime binding은 이 그래프에서 분리했다.', '',
        '전체 그래프는 `graph.mmd`에 있다. 기본 Mermaid edge 제한을 넘으므로 아래에서는 같은 state/action ID를 유지한 '
        '제품 단계별 view로 표시한다. view 사이에서 같은 state를 별도 객체로 생성한 것이 아니다.',
        _view_blocks(run.out), '',
    ]


# ------------------------------------------------------------ 6. open decisions
OPEN_DECISIONS = [
    '## 6. 남은 설계 결정', '',
    '- 실제 객체 identity와 논리적 container/version identity의 경계: 교체되는 conversation을 이번처럼 별도 객체로 둘지, '
    '안정된 handle과 version으로 묶을지.',
    '- 외부 authority를 어느 범위까지 그래프에 포함할지: 현재 purchase tracker와 upstream page/options를 포함하며, 전체 '
    '상품 catalog의 node 범위는 제외했다.',
    '- 원격/복사 객체의 provenance와 하위 객체 공유를 container 수준에서만 표시할지, 필요한 경우 message/record 범위로 '
    '세분할지.',
    '- action 종료가 아닌 실제 reference 해제·disk 삭제를 어떤 관측 지점으로 확정할지. 이번 trace는 lifetime의 관측 '
    '하한만 제공한다.',
    '- 후속 session에서도 같은 영속 UUID를 같은 graph handle로 연결할 registry 범위. 이번에는 한 session만 실행했다.',
    '',
]


def main():
    out = out_dir()
    run = RunFiles(out)
    lines = (run_section(run) + results_section(run) + session_section(run) + actions_section(run)
             + states_section(run) + graph_section(run) + OPEN_DECISIONS)
    (out / 'report.md').write_text('\n'.join(lines))
    print('report:', out / 'report.md')


if __name__ == '__main__':
    main()
