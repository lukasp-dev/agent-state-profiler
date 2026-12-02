import os
from pathlib import Path
import json,datetime,collections
from agent_state_profiler.paths import out_dir
OUT=out_dir()
g=json.loads((OUT/'graph.json').read_text());events=[json.loads(s) for s in (OUT/'trace.jsonl').read_text().splitlines()]
task=json.loads((OUT/'task.json').read_text());config=json.loads((OUT/'config.json').read_text())
# Per-run setup, written by scripts/run_shopping.sh.
manifest=json.loads((OUT/'run_manifest.json').read_text()) if (OUT/'run_manifest.json').exists() else {}
starts=[e for e in events if e['kind']=='session_start'];ends=[e for e in events if e['kind']=='session_end']
def cell(s):return str(s).replace('|','/').replace('\n',' ')[:240]
def stamp(ns):return datetime.datetime.fromtimestamp(ns/1e9,datetime.timezone.utc).isoformat()
lines=['# 실제 shopping 실행과 Action–State 매핑','',f'상태: **{g["status"]}**. 아래 표는 trace에서 관측한 호출과 객체에만 근거한다.','',
'## 1. Benchmark, task, 명령, 결과','',f'- Benchmark: 공식 MemoryArena `ZexueHe/memoryarena`, 실제 loader 설정 `bundled_shopping` / `test`.',f'- Task: `{task["task_id"]}` (HF row ID {task["metadata"]["hf_id"]}), {len(task["steps"])}개 제품을 순서대로 구매하는 원본 bundle.',
'- 선택 기준: 공식 전체 task 중 구매 단계 수 최소 → 지시문 길이 최소 → row ID 순. task를 새로 만들거나 목표 제품을 바꾸지 않았다.',
(f'- LLM: {manifest["llm"]}, agent와 Mem0 추출에 같은 endpoint 사용. Embedding: {manifest["embedding"]}. Mem0: {manifest["mem0_setup"]}, Qdrant local + SQLite.' if manifest else f'- LLM: 로컬 Qwen2.5-7B-Instruct / vLLM, agent와 Mem0 추출에 같은 endpoint 사용. Embedding: 로컬 all-MiniLM-L6-v2 CPU. Mem0: vendored OSS, Qdrant local + SQLite.'),
f'- 제한: 제품별 최대 {config["task_specific"]["max_steps"]} action turn. 실패해도 재시도 benchmark를 추가하지 않는다.',
'- 상품 universe와 검색 인덱스는 공식 full 자료. `Buy Now`는 로컬 benchmark의 simulated purchase이며 외부 주문·결제와 연결하지 않는다.','',
'실제 제출 명령:','```bash','scripts/run_shopping.sh  # slurm job '+str(manifest.get('slurm_job_id')),'```','GPU job 안에서 실행한 명령:','```bash',f'python -m agent_state_profiler.workloads.shopping.run --config {OUT/"config.json"}','```','']
if ends:lines.append('실행 종료: `'+cell({k:v for k,v in ends[-1].items() if k in ['status','error']})+'`.')
for p in sorted((OUT/'results').rglob('summary.json')) if (OUT/'results').exists() else []:
 lines+=['',f'실제 summary `{p.relative_to(OUT)}`:','```json',p.read_text().strip(),'```']
for e in events:
 if e['kind']=='episode_end':
  a=e['artifact'];lines.append(f'- 제품 단계 {e.get("step")}: turns={len(a.get("turns",[]))}, done={a.get("done")}, reward={a.get("reward")}, error={a.get("error")}; info={cell(a.get("info"))}')
memory_log=(OUT/'memory-server.log').read_text() if (OUT/'memory-server.log').exists() else ''
missing_utils=memory_log.count("No module named 'utils'")
if missing_utils:
 lines+=['',f'**실행 중 확인한 설정 결함:** 첫 제품의 Mem0 저장 시 vendored OpenAILLM가 요구하는 공용 `utils.llm_utils` 패키지가 빠져 {missing_utils}건의 내부 오류 로그가 발생했다. 해당 쓰기는 HTTP 200과 빈 results를 반환했으므로 저장 성공으로 세지 않는다. 실행 도중 원본 저장소의 utils 패키지를 복원했고, 이후 생성된 memory record만 그래프에 포함했다. task를 처음부터 재실행하지 않았다. 복원 기록은 setup_events.jsonl에 있다.']
record_count=sum('Qdrant' in s['storage'] for s in g['states'])
lines+=['',f'관측된 persistent Mem0 record: {record_count}개. streaming SDK create의 반환 시각은 stream handle 반환 시각이며 전체 토큰 생성 종료 시각으로 해석하지 않는다. LLM 호출 PID는 호출한 client 위치이며 vLLM 추론 프로세스는 vllm.log에 별도로 있다.']
lines+=['','## 2. Session 범위','',f'`session_id = {g["session_id"]}`. 원본 bundled task 하나 전체를 한 session으로 잡았다. 내부 6개 product episode는 같은 bundle의 budget/compatibility 의존성과 같은 Mem0 user scope를 공유하기 때문이다. benchmark 내부의 product별 UUID/task_id, upstream reset의 session_id=0과 연구용 session_id는 구분한다.']
if starts:lines.append(f'- 시작: runner.main 진입 직전 session_start ({stamp(starts[0]["time_ns"])}).')
if ends:lines.append(f'- 종료: runner.main 반환/예외 직후 session_end ({stamp(ends[-1]["time_ns"])}).')
lines+=['- Session 종료는 state 삭제가 아니다. Mem0/Qdrant/SQLite 및 저장 결과는 session 뒤에도 남는다.','- 이 파일은 persistent graph의 한 session view이며 session별 state 삭제·분리 정책을 구현한 것이 아니다. Mem0 record의 실제 identity는 UUID이며 S 번호는 이 export의 표시 ID다. Session은 그래프 node가 아니라 각 Action의 session_id다. PID/thread/host는 graph.json.runtime_bindings로 분리한다.','',
'## 3. 실제 호출 순서','', '시작 timestamp 순. 중첩·병렬 호출은 겹칠 수 있으므로 행 순서를 의존 관계로 해석하지 않는다. 원본 trace에는 시작·종료 timestamp, parent_action_id, PID, thread가 있다.','',
'| 순서 | session_id | action_id | 수행 내용 | 읽은 state | 생성/갱신한 state |','|---:|---|---|---|---|---|']
for n,a in enumerate(g['actions'],1):
 es=[e for e in g['action_state_edges'] if e['action_id']==a['action_id']]
 read=', '.join(e['state_id'] for e in es if e['access']=='READ') or '—'
 write=', '.join(e['state_id']+' '+e['access'] for e in es if e['access']!='READ') or '—'
 desc=a['operation']+' ['+a['status']+']'
 if a.get('episode_step') is not None:desc+=f' product={a["episode_step"]}, turn={a.get("turn_idx")}'
 lines.append(f'| {n} | {g["session_id"]} | {a["action_id"]} | {cell(desc)} | {read} | {write} |')
lines+=['','## 4. State 목록','', '| state_id | 실제 코드상의 객체/저장 위치 | 내용·역할 | 생성 시점 | 보관 수명 |','|---|---|---|---|---|']
for s in g['states']:
 lifetime='관측 마지막 '+stamp(s['last_observed_ns'])+'까지 확인; 해제 미계측'
 if 'Qdrant' in s['storage'] or str(OUT/'results') in s['storage']:lifetime='디스크 보관; 실행 종료 후에도 존재'
 lines.append(f'| {s["state_id"]} | {cell(s["storage"])} | {cell(s["role"])} | {cell(s["creation"])} / 최초 관측 {stamp(s["created_or_first_observed_ns"])} | {lifetime} |')
lines+=['','각 state의 실제 내용과 관측 버전은 `state_snapshots/`에 저장했다. runner turns append는 다음 객체 snapshot의 길이 증가로 확인하며 R 보관 Action에 매핑한다. 이 UPDATE의 정확한 시각 대신 관측 구간 상한을 기록한다. Python id는 해당 PID 안에서만 의미가 있다. id와 길이를 함께 사용해 교체된 conversation/prompt 목록을 구분하며, append되는 turns 목록은 같은 state ID를 유지한다.','',
'### 코드에서 확인한 사실과 매핑 선택','',
'- **사실:** `_clone_api_messages`는 새 list와 message dict들을 만든다. 이후 conversation은 `input_messages + [...]`로 새 outer list를 만든다. 앞부분 message dict는 공유된다. 따라서 prompt와 conversation을 하나의 동일 객체로 합치지 않았다.',
'- **사실:** `agent.turns`와 runner `turns`는 서로 다른 list다. 같은 observation dict가 양쪽 turn에 참조되는지는 raw trace의 `observation_aliases`에서 확인한다. 이 공유를 별도 observation 복사로 계산하지 않는다.',
'- **사실:** 환경 응답은 HTTP JSON으로 전달되므로 agent observation은 외부 환경의 메모리 객체와 다르다. WebshopPlusEnvClient의 구매 추적 상태는 관측했지만, 별도 upstream 프로세스의 `SimServer.user_sessions` page/options도 별도 state로 계측했다. 관찰된 실제 메모리 객체와 HTTP로 복사된 observation을 같은 state로 합치지 않는다.',
'- **사실:** local Qdrant insert/update/search/get은 실제 memory UUID를 사용한다. 여러 검색이 같은 UUID를 반환하면 같은 state ID다. 같은 텍스트를 HTTP로 복사한 chunk는 PID별 다른 state이며 `COPIED_FROM`으로 구분했다.',
'- **매핑 선택:** conversation, prompt, history는 container 단위, Mem0는 record UUID 단위, 외부 구매 tracker는 객체 aggregate 단위로 잡았다. 모든 변수·일시적 embedding·LLM 응답을 state로 만들지 않았다.',
'- **매핑 선택:** prompt assembly와 보관 동작은 실제 실행 line checkpoint를 Action으로 표현했다. 초기값/파일 저장의 생성 action을 직접 계측하지 못한 경우 creator를 추측하지 않고 first observed로 표시했다.',
'- 메모리 사용량·성능 비교는 수행하지 않았다. 강제 객체 참조 유지나 allocator/kernel 계층은 추가하지 않았다.','',
'## 5. 관측 Action–State 그래프','',
'실선은 Action–State READ/CREATE/UPDATE. 점선은 코드와 호출 provenance로 확인한 파생/복사 관계만 나타낸다. 시간적 선후 관계만으로 State–State edge를 만들지 않았다. runtime binding은 이 그래프에서 분리했다.','',
'전체 그래프는 `graph.mmd`에 있다. 기본 Mermaid edge 제한을 넘으므로 아래에서는 같은 state/action ID를 유지한 제품 단계별 view로 표시한다. view 사이에서 같은 state를 별도 객체로 생성한 것이 아니다.', '\n'.join('\n### '+p.stem+'\n\n```mermaid\n'+p.read_text().strip()+'\n```\n' for p in sorted((OUT/'graph_views').glob('*.mmd'))),'',
'## 6. 남은 설계 결정','',
'- 실제 객체 identity와 논리적 container/version identity의 경계: 교체되는 conversation을 이번처럼 별도 객체로 둘지, 안정된 handle과 version으로 묶을지.',
'- 외부 authority를 어느 범위까지 그래프에 포함할지: 현재 purchase tracker와 upstream page/options를 포함하며, 전체 상품 catalog의 node 범위는 제외했다.',
'- 원격/복사 객체의 provenance와 하위 객체 공유를 container 수준에서만 표시할지, 필요한 경우 message/record 범위로 세분할지.',
'- action 종료가 아닌 실제 reference 해제·disk 삭제를 어떤 관측 지점으로 확정할지. 이번 trace는 lifetime의 관측 하한만 제공한다.', '- 후속 session에서도 같은 영속 UUID를 같은 graph handle로 연결할 registry 범위. 이번에는 한 session만 실행했다.','']
(OUT/'report.md').write_text('\n'.join(lines))
print('report:',OUT/'report.md')
