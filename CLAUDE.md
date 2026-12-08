# runpod-mcp: Claude Code Project Instructions

<!-- 아래 COST SAFETY RULES 절을 고치면 skills/cost-safety/SKILL.md 에도 그대로 옮긴다. 플러그인 설치자에게는 이 파일이 아니라 그 스킬이 전달된다(src/__tests__/cost-safety-skill.test.ts 가 일치를 검사). -->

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

---

## GPU Optimization Workflow

When a user is doing ML training on RunPod, follow this optimization pattern:

### Tool Sequencing
**팟 생성 전 (rootfs 사이징 필수):**
랜덤 액세스 훈련(이미지/molecule/셔플 데이터)은 NV가 rootfs보다 **~18× 느리다** (e049 측정: 43 vs 775 files/sec). NV에 데이터를 두고 훈련 돌리면 epoch I/O가 10분+ 걸린다. 데이터를 rootfs로 복사 후 훈련해야 한다. **rootfs는 팟 생성 후 절대 못 늘린다** → `plan_gpu_job` 호출 시 `randomAccessTrainingGb` 전달, 권장 `containerDiskInGb` 받아서 사용.

```
plan_gpu_job(randomAccessTrainingGb=N) → containerDiskInGb 권장값 출력
→ create_pod_auto(containerDiskInGb=권장값) — 랜덤 액세스 훈련은 데이터 크기*1.3 + 30GB 시스템 오버헤드 필요
```

**팟 생성 후 워크플로우:**
1. `create_pod_auto` → `wait_for_pod` → `upload_files` (NV로)
   → `execute_ssh_command` (setup: apt install, pip install 등)
   → `execute_ssh_command` (`mkdir -p /root/data && cp -r --reflink=auto /workspace/<dataset> /root/data/`) — NV→rootfs 복사 (랜덤 액세스 훈련 시 필수)
   → **`run_preflight(trainDataPath="/root/data/<dataset>", expectedRandomAccessGb=N, trainingSmokeCmd="python3 train.py --smoke-test")`** ← CUDA + NV→rootfs + 사이즈 + **훈련 스크립트 실행 가능성** 검증 (필수)
     - `trainingSmokeCmd`는 처음 실행하는 스크립트(또는 e215/e219처럼 새로 작성된 것)에 **반드시** 포함. NotImplementedError/skeleton script을 launch 전에 잡음.
     - smokeCmd가 어려우면 fallback: `trainingEntryModule="src.train"` (import-time 오류만 잡음)
   → **`launch_supervised_training`** (training launch — 스크립트가 `/root/data/<dataset>` 읽도록 설정)
     - 맨 `nohup`으로 띄우지 말 것. 감시견 없이 띄우면 훈련이 죽어도 팟은 RUNNING이라 구분이 안 된다 (2026-09-17 사고: 14.5시간 과금)
     - `idleAlertMinutes`는 **epoch 1회 시간보다 크게**. 16분/epoch이면 25가 적정, 10이면 오경보
2. **Step A: cache-warm 검증 (T+0~5min) — `gpu_sample_burst`** 호출 (필수)
   - OMC 환경: `ScheduleWakeup(delaySeconds=120)` 설정 → wakeup 시 `gpu_sample_burst` 호출
   - 직접(OMC 없는 환경): `execute_ssh_command("sleep 120")` 완료 후 `gpu_sample_burst` 호출
   → `CONSISTENTLY_IDLE` → 즉시 중단 + 로그 확인 (CPU fallback / NV 스트리밍 / NotImplementedError 잔여 의심)
   → `STABLE_OPTIMAL` / `IMPROVING` → Step B로
3. **Step B: 처리량 측정 (T+5~10min)** — 1 epoch (또는 1 step) 실측 시간 확보
   - `execute_ssh_command(... "tail -100 /workspace/log | grep -E 'epoch|step|it/s' | tail -5")`
   - 실측 X초 / epoch, 총 N epoch 수집
4. **Step C: `plan_monitoring_cadence` 호출 (T+10min, 필수)** — 임의 polling 금지
   - `plan_monitoring_cadence(podId, firstEpochSeconds=X, totalEpochs=N, sessionRemainingMinutes=<남은시간>, runpodCostPerHr=<podPrice>)`
   - 출력의 `recommendation`이 `"handoff"`면 handoffTemplate를 `MONITORING_HANDOFF.md`로 저장 후 새 세션에서 ETA 시점에 재진입
   - `"supervise"`면 출력의 `checkSchedule`을 그대로 따라 50/80/100% 시점에만 체크
   - **30분 fixed polling 금지** (cache miss × N = $0.6/회 누적, 흔히 RunPod 비용을 초과)
   - 대신 `watch_running_pods`로 백그라운드 헬스체크 인계 가능 (token-free)
5. 훈련 완료 후 **아티팩트 보존** (필수):
   - **NV 있는 경우**: `execute_ssh_command("rsync -a /root/outputs/ /workspace/outputs/ && echo RSYNC_OK")`
     → 출력에서 `RSYNC_OK` 확인 필수 (partial transfer 방지) → `delete_pod(artifactsSavedConfirmed: true)`
   - **NV 없는 경우**: `download_files(remotePath="/workspace", localPath="./outputs/")` → `delete_pod(artifactsSavedConfirmed: true)`
   - ⚠️ `RSYNC_OK` 또는 `download_files` 완료 확인 전 `delete_pod` 호출 금지

**아티팩트 보존 규칙 (입출력 디렉토리)**
- 훈련 입력 (랜덤 액세스): `/root/data/` (rootfs — NV보다 18× 빠름)
- 체크포인트 write (훈련 중): `/root/outputs/` (rootfs — write 빈도 높아 NV 병목 방지)
  - `containerDiskInGb` 계산 시 체크포인트 예상 크기 포함 필수 → `plan_gpu_job(checkpointBudgetGb=N)` 전달
- 훈련 완료 직후: `rsync /root/outputs/ /workspace/outputs/` (NV 영속화, RSYNC_OK 확인)
- NV 없는 경우: `download_files` → `delete_pod(artifactsSavedConfirmed: true)`

**ARTIFACT SAFETY (costSafetyConfirmed 동일 규칙)**
Claude는 사용자 명시 없이 `artifactsSavedConfirmed: true` 자동 설정 금지.
NV 없는 팟에서 `delete_pod` 호출 전 반드시 download 완료를 사용자에게 확인할 것.

**예외 (run_preflight allowNvStreaming:true):** 훈련이 순수 sequential read만 한다면 (드물다 — 대부분의 ML은 random shuffle) NV 직접 사용 가능. 이 경우만 opt-out.

**Step B/C 보조 진단 (선택, supervise 경로에서):**
- Underutilized로 판정되면 `gpu_health_check(perSampleMb=...)` 호출 → batch size 권장값 확인
- `gpu_cost_compare`로 더 저렴한 GPU 대안 탐색 (NV 미바운드일 때)
- ※ Step C가 산출한 `checkSchedule` 외 추가 polling은 금지. 이 진단은 cadence가 권하는 체크 시각 안에서만 수행.

### Critical Rules
- **NEVER use spot instances** — always use on-demand (`spot: false`, which is the default). Spot pods can be preempted at any time and there is NO automatic backup or checkpoint-on-preemption mechanism in this MCP server. If the user explicitly insists on spot, warn them that data on container disk will be lost on preemption and require checkpointing to a network volume.
- **Background long-running commands**: `execute_ssh_command` blocks the MCP server (spawnSync). Use `nohup cmd > /workspace/log 2>&1 &` and poll with `tail`
- **Never auto-adjust batch size or migrate GPUs** — always present recommendations and let the user decide
- **Overprovisioning**: If `create_pod_auto` reports overprovisioning, flag it to the user
- **Always recommend `optimizePytorch: true`** for PyTorch workloads — enables `expandable_segments:True` which reduces VRAM fragmentation significantly
- **Proactively suggest network volumes** when the user describes iterative experiments, repeated fine-tuning, or datasets > 1GB — avoids re-uploading data on every pod

### Proactive GPU Management Protocol

Before and during GPU work, follow this decision tree to maximize VRAM utilization and minimize idle time:

```
User requests GPU work
│
├─ Data upload needed (>500MB)?
│   ├─ YES → Use Staging Pod Pattern (see below)
│   └─ NO  → Direct upload on GPU pod is OK
│
├─ Iterative experiments (multiple runs)?
│   ├─ YES → Create network volume first, upload once
│   └─ NO  → Container volume is fine
│
├─ After training starts (1-2 min):
│   └─ Call gpu_health_check
│       ├─ IDLE (<30% VRAM)
│       │   └─ Check: did training actually start? Check logs.
│       │       ├─ Not started → Fix launch command
│       │       └─ Started but low VRAM → Increase batch size or use smaller GPU
│       │
│       ├─ UNDERUTILIZED (30-59%)
│       │   ├─ NV 미바운드 (networkVolumeId 없음) → gpu_cost_compare 즉시 호출 [필수]
│       │   │     비교 풀: 온디맨드만 (스팟 제외 — NEVER spot 규칙)
│       │   │     결과: 현재 대비 MIGRATION_THRESHOLD(20%)+ 저렴한 대안 → 마이그레이션 강력 권유
│       │   │     (사용자 결정. 데이터 이전 비용·속도 차이 함께 고지)
│       │   ├─ NV 바운드 (networkVolumeId 있음) → gpu_cost_compare 선택적 권고
│       │   │     (GPU 변경 시 NV DC 제약으로 NV 재생성 필요함을 명시)
│       │   └─ 병행: increase batch size (provide perSampleMb for recommendation)
│       │
│       ├─ MODERATE (60-74%)
│       │   └─ Acceptable. Suggest batch size increase if easy.
│       │
│       ├─ OPTIMAL (75-89%)
│       │   └─ Good. No action needed.
│       │
│       └─ NEAR_OOM (>=90%)
│           └─ Risk of crash. Suggest: reduce batch size, enable gradient
│               checkpointing, or use mixed precision (fp16/bf16)
│
├─ Low gpuUtil (<30%) but high VRAM usage (>50%)?
│   └─ Data loader bottleneck. Recommend:
│       num_workers=<cpu_count-1>, pin_memory=True, prefetch_factor=2
│
└─ Cadence after first burst: ALWAYS use `plan_monitoring_cadence` output
    ├─ Run after Step B (~T+10min) once first epoch/step time is measured
    ├─ Follow `checkSchedule` exactly (50/80/100% of measured ETA, not fixed 5-10 min)
    └─ If `recommendation: "handoff"` → save `MONITORING_HANDOFF.md`, end session, resume at ETA
```

### Staging Pod Pattern

**Use this when data upload or preprocessing is needed before GPU training.** Avoids paying GPU rates ($0.44+/hr) while uploading or preprocessing data.

1. `create_network_volume` (size = `ceil((dataset_gb + outputs_gb) * 1.3)`, **min 50GB** — see NV Sizing Formula below)
2. `create_pod_auto` with `networkVolumeId` — use a **cheap GPU or smallest available** just for upload
3. `upload_files` to `/workspace` + run any CPU preprocessing
4. `stop_pod` or `delete_pod` — data persists on the network volume
5. `create_pod_auto` with same `networkVolumeId` — now with the real GPU for training
6. Training starts immediately — data is already there, zero idle time

**When to use:** datasets > 500MB, or any preprocessing (tokenization, feature extraction) that doesn't need GPU.

### Supervised Training Launch (`launch_supervised_training`)

`create_pod`가 "컨테이너가 떴다"를 성공으로 보고하듯, 팟이 RUNNING이라는 사실은 **그 위의 작업이 살아 있다는 뜻이 아니다.** 2026-09-17에 훈련이 tmux 세션 재사용으로 죽었는데 아무도 14.5시간 동안 몰랐다. 큐는 멀쩡했고, 없었던 건 "이거 살아 있나?"를 SSH 6번 없이 묻는 방법이었다.

`launch_supervised_training`은 작업을 감시견과 함께 띄우고 **상태 파일 하나**를 유지한다. 그 한 줄이 전체 답이다:

```
RUNNING run1 epoch=7/30 gpu=100% idle=0min 2026-09-18T10:00:00+09:00
ALERT   idle 47min - log has not moved | run1 epoch=7/30 gpu=0% <ts>
DONE    run1 rc=0 elapsed=29449s <ts>
FAILED  run1 rc=1 elapsed=12s - tail /root/outputs/train.log <ts>
```

```
launch_supervised_training(podId, command="python3 train.py --epochs 30",
                           label="run1", totalSteps=30, idleAlertMinutes=25,
                           skipIfExists="/root/outputs/predictions.json")
→ execute_ssh_command(podId, "cat /root/outputs/STATUS")   ← 이후 상태 확인은 이 한 줄
```

**규칙:**
- 장기 훈련을 **맨 `nohup ...`으로 띄우지 않는다.** 끝난 작업과 죽은 작업을 구분할 방법이 남지 않는다.
- `idleAlertMinutes`는 **epoch 1회 소요 시간보다 크게** 잡는다. 로그가 안 자라는 시간으로 정체를 판정하므로, 임계가 epoch보다 짧으면 매 epoch마다 오경보가 난다.
- `command`에 작은따옴표를 쓸 수 없다(도구가 거부한다). 따옴표가 필요하면 팟에 스크립트 파일을 두고 그걸 호출한다.
- `skipIfExists`로 재실행을 멱등하게 만든다 — 이미 산출물이 있으면 DONE으로 건너뛴다.
- 상태 확인 빈도는 여전히 `plan_monitoring_cadence`를 따른다. 상태 파일이 싸다고 고정 간격 polling을 하지 않는다.

**좀비 함정 (이 도구가 이미 막고 있음 — 직접 스크립트를 쓸 때 주의):** 메인 셸에서 `kill -0 $PID`로 생존을 판정하면 안 된다. `kill -0`은 **종료됐으나 회수되지 않은 좀비** 자식에도 성공하고, 그 루프가 끝날 때 잡히는 종료코드는 훈련이 아니라 **루프의 것**이다. 실측: `exit 3`으로 죽은 훈련이 `DONE rc=0`으로 보고된다 — 멈추는 게 아니라 **실패를 성공으로 둔갑**시킨다. 감시견이 존재 이유 그 상황에서 조용히 실패한다. 감시견은 별도 프로세스로 두고 메인 셸은 `wait`로 회수한다(`wait`는 회수와 동시에 자식의 진짜 종료코드를 준다). 회귀 테스트로 고정되어 있다(`src/__tests__/supervised-launch.test.ts` — `wait`를 `kill -0` 폴링으로 되돌리면 실패한다).

### Background GPU Monitoring

For long training runs, deploy a lightweight background monitor on the pod:

```bash
# Deploy monitor (via execute_ssh_command)
nohup bash -c 'echo $$ > /workspace/gpu_monitor.pid; while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu --format=csv,noheader >> /workspace/gpu_metrics.csv; sleep 60; done' > /dev/null 2>&1 &

# Check metrics (via execute_ssh_command)
tail -5 /workspace/gpu_metrics.csv

# Cleanup when done
kill $(cat /workspace/gpu_monitor.pid) 2>/dev/null; rm -f /workspace/gpu_monitor.pid
```

### Network Volume Workflow

For persistent data that survives pod termination:

1. `create_network_volume` → Create volume in target datacenter (min 10GB)
2. `create_pod_auto` with `networkVolumeId` → Pod auto-placed in volume's datacenter
3. Upload data to `/workspace` (mounted from network volume)
4. Stop/delete pod — data persists on the volume
5. Later: create new pod with same `networkVolumeId` — data is still there

**Key rules:**
- Network volumes are datacenter-bound — pods must be in the same datacenter
- `create_pod_auto` automatically resolves datacenter affinity when `networkVolumeId` is provided
- `delete_network_volume` requires `confirmName` safety check — user must type exact volume name
- Use `list_network_volumes` to see all volumes with their datacenter locations

#### NV Sizing Formula

**Do not default to 20GB** — that's a trap for any non-trivial dataset. The 20GB
quota silently truncates files (rsync/tar will produce 0-byte files when full).

```
size_gb = ceil((dataset_gb + outputs_gb) * 1.3)   # 30% headroom for checkpoints, logs, tmp
minimum recommended = 50GB                         # below this, the cost saving is negligible
```

**Cost reference:** RunPod NV is ~$0.07/GB/month → 50GB = ~$3.50/mo, 100GB = ~$7/mo.
Even if you forget for a month, the cost of a too-small NV (re-upload, debug time,
truncated training data) vastly exceeds the storage cost.

**Sizing examples:**
- 1GB dataset, 2GB checkpoints → `ceil(3 * 1.3) = 4` → use **50GB** (minimum)
- 22GB dataset, 5GB outputs → `ceil(27 * 1.3) = 36` → use **50GB**
- 80GB dataset, 20GB outputs → `ceil(100 * 1.3) = 130` → use **150GB**

When you suggest `create_network_volume` to the user, always state the computed
size and the formula. Never accept "use the default" — there is no good default.

### Pod Metadata Persistence (`save_pod_metadata`)

After a pod is fully provisioned (image installed, packages installed, data
uploaded, training launched), call `save_pod_metadata` to capture the full
provisioning recipe. Without this, debugging a failed run later is impossible —
the pod is gone and so is every detail of how it was set up.

**When to call:**
1. **After post-create setup completes** — image, apt/pip installs, data upload
   done, training command launched in tmux/nohup
2. **After encountering an incident** — append to `incidents[]` and re-save
3. **Before deleting the pod** — set `deleted_at` and final `cost_actual_usd`

**Default save path:** `./.omc/pods/{YYYY-MM-DD}_{podName}.yaml` (relative
to the user's working directory, aligned with the existing `.omc/*` convention).
Output is YAML for human readability of multi-line `post_create_steps` and
`incidents`. Override with `path` argument if the project uses a different
convention.

**Auto-prefill stub:** `create_pod` and `create_pod_auto` now echo a `## Pod
Metadata Stub` block in their response, pre-filled with everything known at
pod-creation time (pod_id, datacenter, gpu, image, cost_per_hr,
container_disk_gb, network_volume). You only need to fill in `purpose` and
later append to `post_create_steps` / `incidents`. **Pass that stub straight
to `save_pod_metadata` once `purpose` is set** — there is no excuse for
forgetting to record a pod.

**Required schema fields:**
```
pod_id, name, purpose, created_at
datacenter, gpu, gpu_count, cost_per_hr, image
```

**Recommended fields (fill what you know):**
```
deleted_at, container_disk_gb, network_volume {id, name, size_gb, datacenter},
ssh {host, port}, post_create_steps [], data {source, dest, transfer_method},
code {source, commit}, execution {script, log, output_dir, expected_*},
monitor {cron_id}, incidents []
```

**Workflow rule:** the metadata file lives in the **user's project repo**, NOT
in runpod-mcp. It should be tracked in git so future debugging has the full
history. After saving, commit with the format `chore(pod): record {pod_name}`.

**Example call sequence:**
```
create_pod_auto                              ← response includes Pod Metadata Stub
→ save_pod_metadata({metadata: <stub + purpose>})  ← record IMMEDIATELY, don't wait
→ git add .omc/pods/<file>.yaml && git commit -m "chore(pod): record <name>"
→ wait_for_pod → upload_files → execute_ssh_command (setup)
→ (after each major setup step) read existing yaml, append to post_create_steps, save_pod_metadata again
→ execute_ssh_command (training launch) → append launch command to post_create_steps
→ (on incident) read yaml, append to incidents[], save_pod_metadata again, commit
→ (before delete_pod) set deleted_at + cost_actual_usd, save_pod_metadata, commit
```

### Utilization Labels
- **IDLE** (<30%): GPU is wasted — check if training actually started
- **UNDERUTILIZED** (30-59%): Increase batch size or use a smaller/cheaper GPU
- **MODERATE** (60-74%): Room for improvement
- **OPTIMAL** (75-89%): Good utilization
- **NEAR_OOM** (>=90%): Risk of crash — reduce batch size or enable gradient checkpointing


## Mode marker (added by global setup)
@/home/kyuwon/.claude/templates/code-CLAUDE.md
