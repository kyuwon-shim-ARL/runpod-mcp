---
name: cost-safety
description: RunPod 비용 안전 규칙. RunPod 팟을 만들거나(create_pod, create_pod_auto), 지우거나 멈추거나(delete_pod, stop_pod), 데이터를 올리거나, 훈련을 띄우기 전에 반드시 먼저 읽는다. Use before creating, stopping or deleting any RunPod pod, uploading data to a pod, or launching training on RunPod.
---

# RunPod 비용 안전 규칙

> 이 스킬은 플러그인으로 설치한 사용자에게도 같은 규칙을 전달하려고 둔다. 플러그인 폴더의
> `CLAUDE.md`는 설치한 사람의 Claude Code에 로드되지 않기 때문이다. 아래 "COST SAFETY RULES"
> 블록은 저장소 `CLAUDE.md`의 같은 절과 글자 그대로 같아야 한다(`src/__tests__/cost-safety-skill.test.ts`가 검사).

## COST SAFETY RULES (최우선 적용 — 다른 규칙보다 상위)

GPU 시간 = 돈. 훈련에만 써야 한다.

### 팟 생성 순서 (반드시 지킬 것)

```
1. 로컬 서버에서 전처리 완료  ← GPU 불필요한 작업 전부 여기서
2. 전송 전용 팟 생성 (1-GPU 최저가, ~$0.1-0.6/hr) → 데이터 전송 → 팟 삭제
   ├─ 데이터 > 50GB: containerDiskInGb=200, rootfs에 직접 (NV quota trap 회피)
   └─ 데이터 ≤ 50GB: NV 50GB 생성 → 팟 마운트 → 전송 → 팟만 삭제, NV 보존
3. 로컬 or 1-GPU로 검증 테스트 (VRAM, 속도, 코드 정상 동작 확인)
4. 검증 통과 후 실제 GPU 팟 생성 (4-GPU 등 고비용)
5. 훈련 → 결과 수집 → 팟 즉시 삭제 (stop 금지 — 과금 계속됨)
```

### 절대 금지 (위반 시 즉시 수정)

- **4-GPU 팟(gpuCount ≥ 2)에서 데이터 전송** — $1.36/hr으로 9시간 전송 = $12 낭비 (T14/T15 사고 이력)
- **GPU 팟 먼저 생성 후 데이터 준비** — idle 과금 (T3 사고 이력)
- **pod stop** — 항상 delete (stop은 과금 계속됨)
- **검증 없이 바로 4-GPU 팟** — 코드 버그로 고비용 팟 낭비

### costSafetyConfirmed 사용 규칙

`create_pod_auto`에서 gpuCount >= 2 + dryRun: false 호출 시 `costSafetyConfirmed: true` 없으면 사전 차단됨.
- `costSafetyConfirmed: true`는 **사용자가 체크리스트를 직접 확인한 후 명시적으로 재호출을 요청할 때만** 전달.
- **Claude가 사용자 동의 없이 자동으로 true를 설정하여 차단을 우회하는 것은 엄격히 금지.**

### MIGRATION_THRESHOLD (gpu_cost_compare 결과 기준)

- 온디맨드 기준 **20%+ 저렴한 대안** → 마이그레이션 강력 권유 (스팟 제외 — NEVER spot 규칙)
- 근거: Pod 삭제+재생성 소요 ~15분 = 전환 비용 약 $0.1-0.3. 20% 미만 절약이면 전환 비용이 절약분을 상쇄.
- 성능 차이(속도)와 데이터 이전 비용을 함께 고지. 최종 결정은 사용자.

### 예외 (사용자가 명시적으로 요청한 경우만)

사용자가 "바로 4-GPU로 해줘" 등을 명시하면: 위험을 경고한 뒤 진행. 경고 없이 진행 금지.

## 같이 지킬 것 (저장소 CLAUDE.md의 Critical Rules 요약)

- **스팟 금지.** 항상 온디맨드(`spot: false`, 기본값). 사용자가 고집하면 선점 시 컨테이너 디스크가 사라진다고 경고하고 네트워크 볼륨 체크포인트를 요구한다.
- **장기 훈련은 `launch_supervised_training`으로 띄운다.** 맨 `nohup`은 끝난 작업과 죽은 작업을 구분할 수 없게 만든다(2026-09-17, 14.5시간 과금 사고).
- **아티팩트 보존 전 삭제 금지.** NV가 있으면 `rsync ... && echo RSYNC_OK`에서 `RSYNC_OK`를 확인하고, 없으면 `download_files` 완료를 확인한 뒤 `delete_pod`. `artifactsSavedConfirmed: true`는 사용자 확인 없이 넣지 않는다.
- **상태 확인은 `plan_monitoring_cadence`의 `checkSchedule`대로.** 고정 간격 polling 금지.
- **배치 크기 자동 조정·GPU 자동 이전 금지.** 권고만 하고 결정은 사용자에게 맡긴다.
