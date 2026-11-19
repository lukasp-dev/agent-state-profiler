# 초기 범위

## 첫 번째 실행 경로

MemoryArena의 한 시나리오를 Mem0 backend로 실행하고, 세션 내 연속 request에서 생성·검색·갱신되는 memory를 관찰한다. 실제 연동 방식과 upstream 버전은 코드 조사 후 고정한다.

## 관찰 모델 후보

- Action node: LLM 호출, memory API 호출, tool 호출 등의 실행 단위. 중첩 관계와 세분화 수준은 trace를 보고 결정한다.
- State node: 독립적으로 식별하고 수명을 추적할 논리적 데이터 객체. Mem0 memory record와 실제 저장 객체 사이의 대응을 조사한다.
- Action–State edge: CREATE / READ / UPDATE 사용 관계. 삭제 이벤트와 객체 수명 종료는 별도로 기록할 필요가 있다.
- State–State relation: 확인 가능한 파생·의존 관계. 단순한 시간적 선후 관계로 추정하지 않는다.
- Runtime binding: Action과 실행 PID의 대응. Session, Action, State의 identity는 PID와 분리한다.

## 첫 profiling에서 답할 질문

1. Request A와 B 사이에서 어떤 state가 재사용되는가?
2. Memory API 호출, 개별 memory record, vector store operation을 어떻게 구분할 것인가?
3. Mem0와 저장 backend는 어느 프로세스에서 실행되는가?
4. 프로세스 수준 메모리 측정과 개별 state 크기를 어디까지 연결할 수 있는가?
5. 원본·요약·embedding의 관계를 어떤 instrumentation 지점에서 확인할 수 있는가?

프로세스 RSS를 개별 state의 resident bytes로 간주하지 않는다. 논리적 state 공유와 물리 메모리 공유도 별도로 확인한다.

## 이후 구현 시 결정

- MemoryArena / Mem0 upstream commit 및 실행 환경
- 최소 시나리오와 모델·embedding·저장 backend 설정
- Trace schema, object identity, update/version 표현
- 계측 위치, timestamp, 실패 이벤트, profiler overhead
- 커널 hint로 요약할 정보와 그 근거
