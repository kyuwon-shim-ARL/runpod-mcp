/**
 * An uncertain create (timeout, 5xx, 429, unreadable reply) may already have
 * created a billing pod. create_pod_auto must stop its DC/GPU fallback loop on
 * one — retrying would buy a second pod — and keep falling back only on a
 * definite refusal (400/409). Real RunPodClient, HTTP-level fetch mock.
 */
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

process.env.RUNPOD_API_KEY = "rp_test_key";
delete process.env.SSH_KEY_PATH;

const { server } = await import("../index.js");

const GPU_TYPE = {
  id: "NVIDIA GeForce RTX 3090",
  displayName: "RTX 3090",
  memoryInGb: 24,
  secureCloud: false,
  communityCloud: true,
  securePrice: 0.44,
  communityPrice: 0.22,
  lowestPrice: { minimumBidPrice: 0.11, uninterruptablePrice: 0.22, stockStatus: "High" },
};

type PostReply = Response | Error;

/** Routes GraphQL (gpu types), GET /pods (list) and POST /pods (scripted replies). */
function installFetch(postReplies: PostReply[], listed: unknown[] = []) {
  const posts: Array<Record<string, unknown>> = [];
  const fetchMock = vi.fn(async (url: string, init: RequestInit) => {
    if (url.endsWith("/graphql")) {
      if (String(init.body).includes("networkVolumes")) {
        return new Response(JSON.stringify({ data: { myself: { networkVolumes: [{ id: "nv-1", name: "data", size: 50, dataCenterId: "DC-A" }] } } }));
      }
      return new Response(JSON.stringify({ data: { gpuTypes: [GPU_TYPE] } }));
    }
    if (url.endsWith("/v2/pods") && init.method === "POST") {
      posts.push(JSON.parse(init.body as string));
      const reply = postReplies[posts.length - 1];
      if (reply instanceof Error) throw reply;
      return reply;
    }
    if (url.endsWith("/v2/pods") && init.method === "GET") {
      return new Response(JSON.stringify({ pods: listed, pagination: { hasNextPage: false } }));
    }
    throw new Error(`unexpected request ${init.method} ${url}`);
  });
  vi.stubGlobal("fetch", fetchMock);
  return posts;
}

const created = () => new Response(JSON.stringify({ id: "pod-ok", name: "job-1", status: "PROVISIONING" }));
const status = (code: number) => new Response(`{"error":"status ${code}"}`, { status: code });
const timeout = () => new DOMException("The operation was aborted due to timeout", "TimeoutError");

async function callCreatePodAuto(args: Record<string, unknown>) {
  const tool = (server as any)._registeredTools["create_pod_auto"];
  const result = await tool.handler(
    {
      name: "job-1",
      imageName: "img",
      gpuPreference: [GPU_TYPE.id],
      minVram: 12,
      gpuCount: 1,
      spot: false,
      maxBidPerGpu: 0.3,
      containerDiskInGb: 50,
      optimizePytorch: false,
      cloudType: "COMMUNITY",
      dryRun: false,
      cpuOnly: false,
      vcpuCount: 2,
      skipReadinessGate: true,
      dcPriority: ["DC-A", "DC-B"],
      ...args,
    },
    {}
  );
  return { text: result.content[0].text as string, isError: !!result.isError };
}

const MODES = {
  "GPU DC×GPU loop": {},
  "CPU DC loop": { cpuOnly: true, cpuFlavorIds: ["cpu3c"] },
};

describe.each(Object.entries(MODES))("create_pod_auto %s", (_label, mode) => {
  let dir: string;
  const cwd = process.cwd();

  beforeEach(async () => {
    dir = await mkdtemp(join(tmpdir(), "create-uncertain-"));
    process.chdir(dir);
  });

  afterEach(async () => {
    process.chdir(cwd);
    vi.unstubAllGlobals();
    await rm(dir, { recursive: true, force: true });
  });

  it.each([
    ["a 502", () => status(502), "HTTP 502"],
    ["a 429", () => status(429), "HTTP 429"],
    ["a timeout", () => timeout(), "timed out"],
  ])("%s on the first POST: exactly one POST and the uncertain message", async (_n, reply, cause) => {
    const posts = installFetch([reply(), created()], [{ id: "pod-ghost", name: "job-1", status: "PROVISIONING" }]);

    const out = await callCreatePodAuto(mode);

    expect(posts).toHaveLength(1);
    expect(out.isError).toBe(true);
    expect(out.text).toContain("create outcome uncertain for pod job-1 (");
    expect(out.text).toContain(cause);
    expect(out.text).toContain("a pod may already be billing; check list_pods before retrying");
    expect(out.text).toContain("pod-ghost"); // the same-named pod found by listPods
  });

  it("an unreadable 2xx reply is uncertain too", async () => {
    const posts = installFetch([new Response("<html>ok</html>", { status: 200 }), created()]);
    const out = await callCreatePodAuto(mode);
    expect(posts).toHaveLength(1);
    expect(out.text).toContain("create outcome uncertain for pod job-1");
    expect(out.text).toContain('No pod named "job-1"');
  });

  it("a 400 then success: two POSTs and the pod is created", async () => {
    const posts = installFetch([status(400), created()]);

    const out = await callCreatePodAuto(mode);

    expect(posts).toHaveLength(2);
    expect(posts.map((b) => b.dataCenterIds)).toEqual([["DC-A"], ["DC-B"]]);
    expect(out.isError).toBe(false);
    expect(out.text).toContain("pod-ok");
    expect(out.text).not.toContain("uncertain");
  });
});

describe("create_pod_auto CPU volume notes", () => {
  let dir: string;
  const cwd = process.cwd();

  beforeEach(async () => {
    dir = await mkdtemp(join(tmpdir(), "create-uncertain-"));
    process.chdir(dir);
  });

  afterEach(async () => {
    process.chdir(cwd);
    vi.unstubAllGlobals();
    await rm(dir, { recursive: true, force: true });
  });

  it("warns that a CPU pod without a network volume has no persistent /workspace", async () => {
    installFetch([created()]);
    const out = await callCreatePodAuto({ cpuOnly: true, cpuFlavorIds: ["cpu3c"] });
    expect(out.text).toContain(
      "CPU pods have no pod volume on v2: /workspace is container disk and is lost on stop; use networkVolumeId for data that must persist."
    );
  });

  it("with a network volume, an explicit volumeInGb is reported as ignored", async () => {
    const posts = installFetch([created()]);
    const out = await callCreatePodAuto({ cpuOnly: true, cpuFlavorIds: ["cpu3c"], networkVolumeId: "nv-1", volumeInGb: 30 });
    expect(out.text).toContain("volumeInGb=30 was ignored");
    expect(out.text).not.toContain("CPU pods have no pod volume");
    expect(posts[0].mounts).toEqual({ network: [{ volumeId: "nv-1", path: "/workspace" }] });
  });
});

describe("cleanup_stale_pods on v2 (no status-change time)", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("lists EXITED pods for manual review and deletes nothing", async () => {
    installFetch([], [
      { id: "pod-x", name: "old-run", status: "EXITED", cost: 0.05 },
      { id: "pod-r", name: "live", status: "RUNNING" },
    ]);
    const tool = (server as any)._registeredTools["cleanup_stale_pods"];
    const result = await tool.handler({ graceHours: 2, dryRun: false }, {});
    const out = result.content[0].text as string;

    expect(out).toContain("Cannot judge idleness: RunPod REST v2 reports no status-change time");
    expect(out).toContain("old-run (pod-x) — $0.05/hr");
    expect(out).not.toContain("live (pod-r)");
    expect(out).not.toContain("No stale pods found");
    const calls = (fetch as any).mock.calls as Array<[string, RequestInit]>;
    expect(calls.some(([, init]) => init.method === "DELETE")).toBe(false);
  });
});
