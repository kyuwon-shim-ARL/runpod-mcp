import { createConnection } from "node:net";
import { spawn } from "node:child_process";
import type { Pod, GpuType, CreatePodOptions, RunPodApiConfig, NetworkVolume } from "./types.js";

/** Result shape matching spawnSync for drop-in compatibility */
export interface SpawnResult {
  stdout: string;
  stderr: string;
  status: number | null;
  error?: Error;
}

const MAX_BUFFER = 50 * 1024 * 1024; // 50 MB

/**
 * Async spawn wrapper — does NOT block the Node.js event loop.
 * Returns the same shape as spawnSync for drop-in replacement.
 */
export function spawnAsync(
  cmd: string,
  args: string[],
  opts: { timeout?: number } = {}
): Promise<SpawnResult> {
  return new Promise((resolve) => {
    const child = spawn(cmd, args, { timeout: opts.timeout });
    const stdoutChunks: Buffer[] = [];
    const stderrChunks: Buffer[] = [];
    let stdoutLen = 0;
    let stderrLen = 0;
    let killed = false;

    child.stdout?.on("data", (chunk: Buffer) => {
      stdoutLen += chunk.length;
      if (stdoutLen > MAX_BUFFER) {
        if (!killed) { killed = true; child.kill(); }
        return;
      }
      stdoutChunks.push(chunk);
    });

    child.stderr?.on("data", (chunk: Buffer) => {
      stderrLen += chunk.length;
      if (stderrLen > MAX_BUFFER) {
        if (!killed) { killed = true; child.kill(); }
        return;
      }
      stderrChunks.push(chunk);
    });

    child.on("error", (err) => {
      resolve({ stdout: "", stderr: "", status: null, error: err });
    });

    child.on("close", (code) => {
      if (killed) {
        resolve({
          stdout: Buffer.concat(stdoutChunks).toString("utf-8"),
          stderr: Buffer.concat(stderrChunks).toString("utf-8"),
          status: code,
          error: new Error("stdout/stderr exceeded max buffer size"),
        });
        return;
      }
      resolve({
        stdout: Buffer.concat(stdoutChunks).toString("utf-8"),
        stderr: Buffer.concat(stderrChunks).toString("utf-8"),
        status: code,
      });
    });
  });
}

/**
 * RunPod REST control plane. rest.runpod.io/v1 is gone (NXDOMAIN); v2 is what
 * runpodctl v3.1.1 uses (internal/api/client.go DefaultBaseURL).
 */
export const REST_BASE_URL = (process.env.RUNPOD_REST_URL || "https://api.runpod.io/v2").replace(/\/+$/, "");

/** REST error carrying the HTTP status, so callers can tell a refusal (4xx) from a failure. */
export class RunPodRestError extends Error {
  constructor(message: string, readonly status: number) {
    super(message);
  }
}

/** A create refused before anything was sent — no pod can exist. */
export class CreateRefusedError extends Error {}

/** GraphQL answered with errors and no data — the request was refused, nothing was created. */
export class RunPodGraphQLError extends Error {}

/**
 * True only when a create definitely did not create a pod: a 400/409 refusal, a
 * GraphQL error answer, or a local pre-send validation error. Anything else (timeout,
 * 5xx, 429, unreadable 2xx, network error) may have created a billing pod.
 */
export function isCreateRefusal(e: unknown): boolean {
  if (e instanceof CreateRefusedError || e instanceof RunPodGraphQLError) return true;
  return e instanceof RunPodRestError && (e.status === 400 || e.status === 409);
}

/** A pod as REST v2 reports it (runpodctl internal/api/pods_v2.go v2Pod). */
interface V2Pod {
  id: string;
  name: string;
  status: string;
  image?: string;
  gpu?: { id: string; count: number; vcpuCount?: number; memory?: number } | null;
  cpu?: { id: string; vcpuCount?: number; memory?: number } | null;
  disk?: number;
  mounts?: {
    persistent?: { size: number; path: string } | null;
    network?: Array<{ volumeId: string; path: string }> | null;
  };
  ports?: string[];
  cost?: number;
  env?: Record<string, string>;
  dataCenterId?: string;
  runtime?: {
    uptime?: number | null;
    ports?: Array<{ ip: string | null; private: number; public: number | null; type: string }>;
  } | null;
}

/** Smallest persistent pod volume v2 creates (runpodctl podcreate_v2.go MinPodVolumeInGb). */
const MIN_POD_VOLUME_GB = 10;

/**
 * v2's observed status → the requested-state value the MCP has always reported as
 * desiredStatus (runpodctl pods_v2.go legacyDesiredStatus).
 */
function legacyDesiredStatus(status: string): string {
  const s = (status ?? "").toUpperCase();
  return s === "PROVISIONING" || s === "STARTING" || s === "RUNNING" ? "RUNNING" : s;
}

/** Reachable from the internet (runpodctl pods_v2.go isPublicIP): not private, loopback, link-local or CGNAT. */
function isPublicIp(ip: string): boolean {
  const m = /^(\d+)\.(\d+)\.(\d+)\.(\d+)$/.exec(ip);
  if (!m) return false;
  const [a, b] = [Number(m[1]), Number(m[2])];
  if (a === 0 || a === 10 || a === 127 || a >= 224) return false;
  if (a === 172 && b >= 16 && b <= 31) return false;
  if (a === 192 && b === 168) return false;
  if (a === 169 && b === 254) return false;
  if (a === 100 && b >= 64 && b <= 127) return false;
  return true;
}

/** Map a v2 pod onto the MCP's Pod shape (field names callers already use). */
function fromV2Pod(p: V2Pod, now: number = Date.now()): Pod {
  const pod: Pod = {
    id: p.id,
    name: p.name,
    desiredStatus: legacyDesiredStatus(p.status),
    imageName: p.image,
    containerDiskInGb: p.disk,
    ports: p.ports,
    costPerHr: p.cost,
    env: p.env,
  };
  if (p.gpu) {
    // v2 reports only the gpu type id; RunPod's type ids are the display names.
    pod.gpu = { id: p.gpu.id, displayName: p.gpu.id, count: p.gpu.count };
    pod.vcpuCount = p.gpu.vcpuCount;
    pod.memoryInGb = p.gpu.memory;
  } else if (p.cpu) {
    pod.cpuFlavorId = p.cpu.id;
    pod.vcpuCount = p.cpu.vcpuCount;
    pod.memoryInGb = p.cpu.memory;
  }
  const persistent = p.mounts?.persistent;
  const network = p.mounts?.network?.[0];
  if (persistent) {
    pod.volumeInGb = persistent.size;
    pod.volumeMountPath = persistent.path;
  }
  if (network) {
    pod.networkVolumeId = network.volumeId;
    pod.volumeMountPath ??= network.path;
  }
  if (p.runtime) {
    if (typeof p.runtime.uptime === "number") {
      pod.lastStartedAt = new Date(now - p.runtime.uptime * 1000).toISOString();
    }
    // Published tcp ports on a public address — what v1 reported as publicIp/portMappings.
    const tcp = (p.runtime.ports ?? []).filter(
      (pt) => pt.type?.toLowerCase() === "tcp" && pt.ip && pt.public && isPublicIp(pt.ip)
    );
    if (tcp.length) {
      pod.portMappings = Object.fromEntries(tcp.map((pt) => [String(pt.private), pt.public as number]));
      pod.publicIp = (tcp.find((pt) => pt.private === 22) ?? tcp[0]).ip as string;
    }
  }
  return pod;
}

/** Reject ids that would leave an empty or dot path segment (v2 redirects those to the collection). */
function idSegment(id: string): string {
  if (!id || id === "." || id === ".." || id.includes("/")) {
    throw new Error(`invalid resource id ${JSON.stringify(id)}`);
  }
  return encodeURIComponent(id);
}

/**
 * Docker args string → v2 cmd/entrypoint (runpodctl podcreate_v2.go ParseDockerArgs):
 * a JSON {"cmd":[...],"entrypoint":[...]} object is used as-is, anything else is
 * shell-split into cmd.
 */
export function parseDockerArgs(args: string): { cmd?: string[]; entrypoint?: string[] } {
  try {
    const parsed = JSON.parse(args);
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed) && (Array.isArray(parsed.cmd) || Array.isArray(parsed.entrypoint))) {
      return {
        cmd: Array.isArray(parsed.cmd) ? parsed.cmd : undefined,
        entrypoint: Array.isArray(parsed.entrypoint) ? parsed.entrypoint : undefined,
      };
    }
  } catch {
    // not JSON — shell-split below
  }
  const tokens: string[] = [];
  let cur = "";
  let inToken = false;
  let quote: "'" | '"' | null = null;
  for (let i = 0; i < args.length; i++) {
    const ch = args[i];
    if (quote) {
      if (ch === quote) quote = null;
      else if (ch === "\\" && quote === '"' && i + 1 < args.length) cur += args[++i];
      else cur += ch;
    } else if (ch === "'" || ch === '"') {
      quote = ch;
      inToken = true;
    } else if (ch === "\\" && i + 1 < args.length) {
      cur += args[++i];
      inToken = true;
    } else if (/\s/.test(ch)) {
      if (inToken) tokens.push(cur);
      cur = "";
      inToken = false;
    } else {
      cur += ch;
      inToken = true;
    }
  }
  // unbalanced quotes: fall back to a whitespace split, as runpodctl does
  if (quote) return { cmd: args.split(/\s+/).filter(Boolean) };
  if (inToken) tokens.push(cur);
  return { cmd: tokens };
}

/** Stock level rank (runpodctl gpu.go stockRank). */
function stockRank(s: string | undefined): number {
  const n = (s ?? "").trim().toLowerCase();
  if (!n || ["none", "unavailable", "out of stock", "no stock"].includes(n)) return 0;
  return ({ high: 4, medium: 3, low: 2 } as Record<string, number>)[n] ?? 1;
}

export class RunPodClient {
  readonly config: RunPodApiConfig;

  constructor(config: RunPodApiConfig) {
    this.config = config;
  }

  private async restRequest<T>(
    method: string,
    path: string,
    body?: unknown,
    opts?: { signal?: AbortSignal; timeoutMs?: number }
  ): Promise<T> {
    const timeoutMs = opts?.timeoutMs ?? 30_000;
    const timeoutSignal = AbortSignal.timeout(timeoutMs);
    const signals: AbortSignal[] = [timeoutSignal];
    if (opts?.signal) signals.push(opts.signal);
    const signal = signals.length === 1 ? signals[0] : AbortSignal.any(signals);

    try {
      const res = await fetch(`${this.config.restBaseUrl}${path}`, {
        method,
        headers: {
          Authorization: `Bearer ${this.config.apiKey}`,
          "Content-Type": "application/json",
        },
        body: body ? JSON.stringify(body) : undefined,
        signal,
        // A followed redirect can turn a write into a read reported as success
        // (runpodctl client.go noRedirects); surface it as an error instead.
        redirect: "manual",
      });
      if (!res.ok) {
        const text = await res.text();
        throw new RunPodRestError(`RunPod REST API ${method} ${path}: ${res.status} ${text}`, res.status);
      }
      const raw = await res.text();
      if (!raw) return undefined as T;
      return JSON.parse(raw) as T;
    } catch (e) {
      if (e instanceof DOMException && e.name === "TimeoutError") {
        throw new Error(`RunPod REST API ${method} ${path}: request timed out after ${timeoutMs / 1000}s`);
      }
      throw e;
    }
  }

  private async graphqlRequest<T>(
    query: string,
    variables?: Record<string, unknown>,
    opts?: { signal?: AbortSignal; timeoutMs?: number }
  ): Promise<T> {
    const timeoutMs = opts?.timeoutMs ?? 30_000;
    const timeoutSignal = AbortSignal.timeout(timeoutMs);
    const signals: AbortSignal[] = [timeoutSignal];
    if (opts?.signal) signals.push(opts.signal);
    const signal = signals.length === 1 ? signals[0] : AbortSignal.any(signals);

    try {
      const res = await fetch(this.config.graphqlUrl, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${this.config.apiKey}`,
        },
        body: JSON.stringify({ query, variables }),
        signal,
      });
      if (!res.ok) {
        const text = await res.text();
        throw new Error(`RunPod GraphQL API: ${res.status} ${text}`);
      }
      const json = (await res.json()) as { data?: T; errors?: Array<{ message: string }> };
      if (json.errors?.length) {
        if (json.data) {
          const uniqueMessages = [...new Set(json.errors.map((e) => e.message))];
          process.stderr.write(`RunPod GraphQL partial error (data still returned): ${uniqueMessages.join("; ")}\n`);
        } else {
          throw new RunPodGraphQLError(`RunPod GraphQL: ${json.errors.map((e) => e.message).join(", ")}`);
        }
      }
      return json.data as T;
    } catch (e) {
      if (e instanceof DOMException && e.name === "TimeoutError") {
        throw new Error(`RunPod GraphQL API: request timed out after ${timeoutMs / 1000}s`);
      }
      throw e;
    }
  }

  // ── Pod CRUD (REST v2) ──

  /** GET /pods, following v2's cursor pagination (runpodctl pods_v2.go listV2Pods, client.go getV2AllPages). */
  async listPods(): Promise<Pod[]> {
    const pods: Pod[] = [];
    const seen = new Set<string>();
    let path = "/pods";
    for (;;) {
      const page = await this.restRequest<{
        pods?: V2Pod[];
        pagination?: { hasNextPage?: boolean; nextCursor?: string | null };
      }>("GET", path);
      for (const p of page.pods ?? []) pods.push(fromV2Pod(p));
      if (!page.pagination?.hasNextPage) return pods;
      const next = page.pagination.nextCursor;
      if (!next) throw new Error("RunPod REST API GET /pods: more pages reported but no cursor to fetch them");
      if (seen.has(next)) throw new Error(`RunPod REST API GET /pods: page cursor ${next} repeated`);
      seen.add(next);
      path = `/pods?cursor=${encodeURIComponent(next)}`;
    }
  }

  /** GET /pods/{id} (runpodctl pods.go GetPod). */
  async getPod(podId: string): Promise<Pod> {
    const pod = await this.restRequest<V2Pod>("GET", `/pods/${idSegment(podId)}`);
    return fromV2Pod(pod);
  }

  /**
   * POST /pods with the v2 body (runpodctl podcreate_v2.go v2PodCreate / CreatePodV2).
   * A CPU pod names exactly one flavor in v2, so the flavor list is walked here, and
   * cloudType "ALL" is tried as COMMUNITY then SECURE; only a refusal (isCreateRefusal)
   * moves on — anything else may mean a pod was created.
   */
  async createPod(opts: CreatePodOptions): Promise<Pod> {
    const isCpu = opts.computeType === "CPU";

    if (opts.interruptible) {
      throw new CreateRefusedError(
        "createPod: REST v2 has no interruptible/spot field (runpodctl creates on-demand only). " +
          "Use spot with a bid (bidPerGpu / maxBidPerGpu) — that goes through GraphQL podRentInterruptable."
      );
    }

    const env: Record<string, string> = { ...opts.env };
    if (opts.sshPublicKey) env.SSH_PUBLIC_KEY = opts.sshPublicKey;

    const body: Record<string, unknown> = {
      name: opts.name,
      image: opts.imageName,
      disk: opts.containerDiskInGb ?? 50,
      ports: opts.ports ?? ["22/tcp"],
      env,
      startSsh: true,
    };
    // v2 takes SECURE or COMMUNITY; "ALL" is expanded into both, community first.
    const cloud = opts.cloudType ?? "COMMUNITY";
    const clouds = cloud === "ALL" ? ["COMMUNITY", "SECURE"] : [cloud];

    // A network volume takes the pod volume's place; a CPU pod cannot have a pod
    // volume; a GPU pod volume is raised to v2's minimum (runpodctl V2Request).
    const mountPath = opts.volumeMountPath ?? "/workspace";
    const volumeInGb = opts.volumeInGb ?? 20;
    if (opts.networkVolumeId) {
      body.mounts = { network: [{ volumeId: opts.networkVolumeId, path: mountPath }] };
    } else if (!isCpu && volumeInGb > 0) {
      body.mounts = { persistent: { size: Math.max(volumeInGb, MIN_POD_VOLUME_GB), path: mountPath } };
    }

    if (opts.dockerStartCmd?.length) {
      body.cmd = opts.dockerStartCmd;
    } else if (opts.dockerArgs) {
      const { cmd, entrypoint } = parseDockerArgs(opts.dockerArgs);
      if (cmd?.length) body.cmd = cmd;
      if (entrypoint?.length) body.entrypoint = entrypoint;
    }
    if (opts.dataCenterIds?.length) body.dataCenterIds = opts.dataCenterIds;

    let compute: Array<Record<string, unknown>>;
    if (!isCpu) {
      if (!opts.gpuTypeIds?.length) {
        throw new CreateRefusedError("createPod requires gpuTypeIds for GPU pods (or set computeType: 'CPU')");
      }
      if (opts.gpuTypeIds.length > 1) {
        throw new CreateRefusedError("createPod: REST v2 takes exactly one GPU type per create (gpu.id); loop over types instead");
      }
      compute = [{ gpu: { id: opts.gpuTypeIds[0], count: opts.gpuCount ?? 1 } }];
    } else {
      const vcpuCount = opts.vcpuCount ?? 2;
      const flavors = await this.cpuFlavorOrder(opts.cpuFlavorIds, opts.cpuFlavorPriority, vcpuCount);
      compute = flavors.map((id) => ({ cpu: { id, vcpuCount } }));
    }

    let lastErr: unknown = new CreateRefusedError("createPod: no CPU flavors to try");
    for (const c of clouds) {
      for (const part of compute) {
        try {
          return await this.postPod({ ...body, cloud: c, ...part });
        } catch (e) {
          if (!isCreateRefusal(e)) throw e;
          lastErr = e;
        }
      }
    }
    throw lastErr;
  }

  private async postPod(body: Record<string, unknown>): Promise<Pod> {
    const pod = await this.restRequest<V2Pod>("POST", "/pods", body, { timeoutMs: 60_000 });
    if (!pod?.id) {
      throw new Error("RunPod REST API POST /pods: create accepted but the reply carried no pod id — check list_pods before retrying");
    }
    return fromV2Pod(pod);
  }

  /**
   * CPU flavors to try, in order. "custom" (or no priority) keeps the caller's order;
   * "availability" (or no list) orders by GET /catalog/cpus stock, most available first
   * (runpodctl podcreate_v2.go cpuFlavorsByStock).
   */
  private async cpuFlavorOrder(
    requested: string[] | undefined,
    priority: "availability" | "custom" | undefined,
    vcpuCount: number
  ): Promise<string[]> {
    if (requested?.length && priority !== "availability") return requested;
    const resp = await this.restRequest<{ cpus?: Array<{ id: string; availability?: string }> }>(
      "GET",
      `/catalog/cpus?include=AVAILABILITY&product=POD&vcpuCount=${vcpuCount}`
    );
    const rank = new Map((resp.cpus ?? []).map((c) => [c.id, stockRank(c.availability)]));
    const pool = requested?.length ? [...requested] : (resp.cpus ?? []).map((c) => c.id);
    return pool.sort((a, b) => (rank.get(b) ?? 0) - (rank.get(a) ?? 0));
  }

  /** DELETE /pods/{id} (runpodctl pods.go DeletePod). */
  async deletePod(podId: string): Promise<void> {
    await this.restRequest<unknown>("DELETE", `/pods/${idSegment(podId)}`);
  }

  // ── Pod Lifecycle: POST /pods/{id}/action {"action": ...} (runpodctl pods.go podAction) ──

  private podAction(podId: string, action: "stop" | "start" | "restart"): Promise<unknown> {
    return this.restRequest<unknown>("POST", `/pods/${idSegment(podId)}/action`, { action });
  }

  async stopPod(podId: string): Promise<unknown> {
    return this.podAction(podId, "stop");
  }

  async startPod(podId: string): Promise<unknown> {
    return this.podAction(podId, "start");
  }

  async restartPod(podId: string): Promise<unknown> {
    return this.podAction(podId, "restart");
  }

  // ── Spot Instances (GraphQL with variables) ──

  async createSpotPod(opts: CreatePodOptions & { bidPerGpu: number }): Promise<{ id: string }> {
    if (!opts.gpuTypeIds?.length) {
      throw new Error("createSpotPod requires gpuTypeIds — spot pricing is GPU-only");
    }
    const envArray = Object.entries(opts.env ?? {}).map(([key, value]) => ({ key, value }));
    if (opts.sshPublicKey) {
      envArray.push({ key: "SSH_PUBLIC_KEY", value: opts.sshPublicKey });
    }

    const query = `
      mutation CreateSpotPod($input: PodRentInterruptableInput!) {
        podRentInterruptable(input: $input) {
          id
          imageName
          machineId
        }
      }
    `;

    const input: Record<string, unknown> = {
      name: opts.name,
      gpuCount: opts.gpuCount ?? 1,
      gpuTypeId: opts.gpuTypeIds[0],
      imageName: opts.imageName,
      bidPerGpu: opts.bidPerGpu,
      containerDiskInGb: opts.containerDiskInGb ?? 50,
      volumeInGb: opts.volumeInGb ?? 20,
      volumeMountPath: opts.volumeMountPath ?? "/workspace",
      ports: (opts.ports ?? ["22/tcp"]).join(","),
      env: envArray,
      cloudType: opts.cloudType ?? "COMMUNITY",
      supportPublicIp: opts.supportPublicIp ?? true,
    };
    if (opts.networkVolumeId) input.networkVolumeId = opts.networkVolumeId;
    if (opts.dockerArgs) input.dockerArgs = opts.dockerArgs;
    if (opts.dataCenterIds?.length) input.dataCenterId = opts.dataCenterIds[0]; // RunPod GraphQL changed to singular

    const data = await this.graphqlRequest<{ podRentInterruptable: { id: string } }>(query, { input }, { timeoutMs: 60_000 });
    return data.podRentInterruptable;
  }

  // ── GPU Types ──

  async listGpuTypes(): Promise<GpuType[]> {
    const query = `
      query {
        gpuTypes {
          id
          displayName
          memoryInGb
          communityCloud
          secureCloud
          communityPrice
          communitySpotPrice
          securePrice
          secureSpotPrice
          lowestPrice {
            minimumBidPrice
            uninterruptablePrice
            stockStatus
          }
        }
      }
    `;
    const data = await this.graphqlRequest<{ gpuTypes: GpuType[] }>(query);
    return data.gpuTypes;
  }

  // ── Network Volumes ──

  async listNetworkVolumes(): Promise<NetworkVolume[]> {
    const query = `
      query {
        myself {
          networkVolumes {
            id
            name
            size
            dataCenterId
          }
        }
      }
    `;
    const data = await this.graphqlRequest<{ myself: { networkVolumes: NetworkVolume[] } }>(query);
    return data.myself.networkVolumes;
  }

  async getNetworkVolume(volumeId: string): Promise<NetworkVolume | null> {
    const volumes = await this.listNetworkVolumes();
    return volumes.find((v) => v.id === volumeId) ?? null;
  }

  async createNetworkVolume(name: string, size: number, dataCenterId: string): Promise<NetworkVolume> {
    const query = `
      mutation CreateNetworkVolume($input: CreateNetworkVolumeInput!) {
        createNetworkVolume(input: $input) {
          id
          name
          size
          dataCenterId
        }
      }
    `;
    const data = await this.graphqlRequest<{ createNetworkVolume: NetworkVolume }>(query, {
      input: { name, size, dataCenterId },
    });
    return data.createNetworkVolume;
  }

  async deleteNetworkVolume(volumeId: string): Promise<void> {
    // runpodctl volumes.go DeleteNetworkVolume
    await this.restRequest<unknown>("DELETE", `/network-volumes/${idSegment(volumeId)}`);
  }

  // ── SSH Helpers (return args arrays for spawn, not shell strings) ──

  getSshArgs(pod: Pod): string[] | null {
    if (!pod.publicIp || !pod.portMappings?.["22"]) return null;
    const args = [
      "ssh",
      "-o", "StrictHostKeyChecking=no",
      "-o", "ConnectTimeout=15",
      "-o", "BatchMode=yes",
      "-o", "ServerAliveInterval=15",
      "-o", "ServerAliveCountMax=3",
      "-p", String(pod.portMappings["22"]),
    ];
    if (this.config.sshKeyPath) args.push("-i", this.config.sshKeyPath);
    args.push(`root@${pod.publicIp}`);
    return args;
  }

  getSshCommandString(pod: Pod): string | null {
    const args = this.getSshArgs(pod);
    return args ? args.join(" ") : null;
  }

  getRsyncArgs(pod: Pod, localPath: string, remotePath: string, direction: "upload" | "download"): string[] | null {
    if (!pod.publicIp || !pod.portMappings?.["22"]) return null;
    const sshCmd = ["-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=15", "-o", "BatchMode=yes", "-p", String(pod.portMappings["22"])];
    if (this.config.sshKeyPath) sshCmd.push("-i", this.config.sshKeyPath);
    const sshArg = `ssh ${sshCmd.join(" ")}`;

    const remote = `root@${pod.publicIp}:${remotePath}`;
    // --no-owner/--no-group: skip owner/group preservation (prevents chown errors on download).
    // NOTE: --no-same-owner/--no-same-group are *tar* options, not rsync ones; rsync rejects
    // them with "unknown option" (verified on 3.1.3). EXP-046 and the 2026-09-02 PIU-v2
    // upload failure were both this.
    const rsyncFlags = "-azP --no-owner --no-group --stats --timeout=120 --skip-compress=gz/bz2/xz/zst/zip/pt/safetensors/bin/gguf";
    if (direction === "upload") {
      return ["rsync", ...rsyncFlags.split(" "), "-e", sshArg, localPath, remote];
    }
    return ["rsync", ...rsyncFlags.split(" "), "-e", sshArg, remote, localPath];
  }

  // ── Wait for Pod (with TCP probe + SSH auth probe) ──

  private tcpProbe(host: string, port: number, timeoutMs: number = 5000): Promise<boolean> {
    return new Promise((resolve) => {
      const sock = createConnection({ host, port, timeout: timeoutMs });
      sock.on("connect", () => {
        sock.destroy();
        resolve(true);
      });
      sock.on("error", () => {
        sock.destroy();
        resolve(false);
      });
      sock.on("timeout", () => {
        sock.destroy();
        resolve(false);
      });
    });
  }

  // Probe whether SSH key auth is working (authorized_keys injected by RunPod).
  // TCP open ≠ auth ready: RunPod injects keys after the SSH daemon starts,
  // causing a race window where connections get "Permission denied (publickey)".
  private async sshAuthProbe(pod: Pod): Promise<"ok" | "auth_fail"> {
    if (!pod.publicIp || !pod.portMappings?.["22"]) return "auth_fail";
    const args = [
      "-o", "StrictHostKeyChecking=no",
      "-o", "ConnectTimeout=5",
      "-o", "BatchMode=yes",
      "-p", String(pod.portMappings["22"]),
    ];
    if (this.config.sshKeyPath) args.push("-i", this.config.sshKeyPath);
    args.push(`root@${pod.publicIp}`, "--", "true");
    const result = await spawnAsync("ssh", args, { timeout: 8_000 });
    if (result.status === 0) return "ok";
    if (result.status === 255 && result.stderr.includes("Permission denied")) return "auth_fail";
    // Other errors (connection reset, etc.) — don't block forever, let caller surface the real error.
    return "ok";
  }

  async waitForPod(
    podId: string,
    timeoutMs: number = 300_000,
    intervalMs: number = 10_000,
    onProgress?: (message: string) => void
  ): Promise<Pod> {
    const start = Date.now();
    let last: Pod | undefined;
    while (Date.now() - start < timeoutMs) {
      const pod = await this.getPod(podId);
      last = pod;
      const elapsed = Math.round((Date.now() - start) / 1000);
      if (pod.desiredStatus === "RUNNING" && pod.publicIp && pod.portMappings?.["22"]) {
        onProgress?.(`[${elapsed}s] Pod RUNNING, probing SSH at ${pod.publicIp}:${pod.portMappings["22"]}...`);
        const tcpReady = await this.tcpProbe(pod.publicIp, pod.portMappings["22"]);
        if (tcpReady) {
          const authResult = await this.sshAuthProbe(pod);
          if (authResult === "ok") return pod;
          onProgress?.(`[${elapsed}s] SSH port open but authorized_keys not injected yet, retrying...`);
        } else {
          onProgress?.(`[${elapsed}s] SSH not ready yet, retrying...`);
        }
      } else if (pod.desiredStatus === "EXITED" || pod.desiredStatus === "ERROR") {
        throw new Error(`Pod ${podId} entered terminal state: ${pod.desiredStatus}`);
      } else {
        onProgress?.(`[${elapsed}s] Pod status: ${pod.desiredStatus}, waiting...`);
      }
      await new Promise((r) => setTimeout(r, intervalMs));
    }
    if (last?.desiredStatus === "RUNNING" && !(last.publicIp && last.portMappings?.["22"])) {
      // v2 cannot request a public IP; on COMMUNITY a pod may never get a public SSH port.
      throw new Error(
        `Pod ${podId} did not become ready: no public SSH port after ${timeoutMs / 1000}s; ` +
          `pod ${podId} is still running and billing — delete_pod, or retry with cloudType SECURE`
      );
    }
    throw new Error(`Pod ${podId} did not become ready within ${timeoutMs / 1000}s`);
  }
}
