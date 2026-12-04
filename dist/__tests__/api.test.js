import { describe, it, expect, vi, beforeEach } from "vitest";
import { RunPodClient } from "../api.js";
// Mock global fetch
const mockFetch = vi.fn();
vi.stubGlobal("fetch", mockFetch);
function makeClient() {
    return new RunPodClient({
        apiKey: "rp_test123",
        restBaseUrl: "https://api.runpod.io/v2",
        graphqlUrl: "https://api.runpod.io/graphql",
        sshKeyPath: "/tmp/test_key",
    });
}
function jsonResponse(data, status = 200) {
    return new Response(JSON.stringify(data), {
        status,
        headers: { "Content-Type": "application/json" },
    });
}
function errorResponse(status, body) {
    return new Response(body, { status });
}
beforeEach(() => {
    mockFetch.mockReset();
});
// ── REST API (v2) ──
const BASE = "https://api.runpod.io/v2";
/** The [url, method, parsed body] of the n-th fetch call. */
function call(n) {
    const [url, init] = mockFetch.mock.calls[n];
    return { url, method: init.method, body: init.body === undefined ? undefined : JSON.parse(init.body) };
}
// A v2 pod as runpodctl internal/api/pods_v2.go v2Pod decodes it.
const V2_GPU_POD = {
    id: "pod1",
    name: "test",
    status: "RUNNING",
    image: "img:1",
    gpu: { id: "NVIDIA A40", count: 2, vcpuCount: 16, memory: 100 },
    disk: 50,
    mounts: { persistent: { size: 20, path: "/workspace" } },
    ports: ["22/tcp"],
    cost: 0.8,
    env: { A: "1" },
    dataCenterId: "EU-RO-1",
    runtime: {
        uptime: 3600,
        ports: [
            { ip: "1.2.3.4", private: 22, public: 10022, type: "tcp" },
            { ip: "100.65.17.95", private: 8888, public: 60476, type: "http" },
        ],
    },
};
describe("REST base URL", () => {
    it("defaults to api.runpod.io/v2 (rest.runpod.io/v1 is dead)", async () => {
        const { REST_BASE_URL } = await import("../api.js");
        expect(REST_BASE_URL).toBe("https://api.runpod.io/v2");
    });
});
describe("restRequest (v2)", () => {
    it("listPods: GET /pods, maps v2 fields onto the MCP Pod shape", async () => {
        mockFetch.mockResolvedValueOnce(jsonResponse({ pods: [V2_GPU_POD], pagination: { hasNextPage: false, nextCursor: null } }));
        const result = await makeClient().listPods();
        expect(call(0)).toEqual({ url: `${BASE}/pods`, method: "GET", body: undefined });
        expect(mockFetch.mock.calls[0][1].headers).toEqual(expect.objectContaining({ Authorization: "Bearer rp_test123" }));
        expect(result).toHaveLength(1);
        const pod = result[0];
        expect(pod).toMatchObject({
            id: "pod1",
            name: "test",
            desiredStatus: "RUNNING",
            imageName: "img:1",
            gpu: { id: "NVIDIA A40", displayName: "NVIDIA A40", count: 2 },
            vcpuCount: 16,
            memoryInGb: 100,
            containerDiskInGb: 50,
            volumeInGb: 20,
            volumeMountPath: "/workspace",
            ports: ["22/tcp"],
            costPerHr: 0.8,
            env: { A: "1" },
            publicIp: "1.2.3.4",
            // only published tcp ports on a public address (the http port is on the CGNAT proxy range)
            portMappings: { "22": 10022 },
        });
        expect(pod.lastStatusChange).toBeUndefined(); // v2 has no lastStatusChange
        expect(Date.now() - new Date(pod.lastStartedAt).getTime()).toBeGreaterThanOrEqual(3600_000 - 5_000);
    });
    it("listPods follows v2 cursor pagination", async () => {
        mockFetch
            .mockResolvedValueOnce(jsonResponse({ pods: [{ id: "a", name: "a", status: "RUNNING" }], pagination: { hasNextPage: true, nextCursor: "c1" } }))
            .mockResolvedValueOnce(jsonResponse({ pods: [{ id: "b", name: "b", status: "EXITED" }], pagination: { hasNextPage: false, nextCursor: null } }));
        const result = await makeClient().listPods();
        expect(result.map((p) => [p.id, p.desiredStatus])).toEqual([["a", "RUNNING"], ["b", "EXITED"]]);
        expect(call(1)).toEqual({ url: `${BASE}/pods?cursor=c1`, method: "GET", body: undefined });
    });
    it("listPods refuses a repeated cursor instead of looping", async () => {
        mockFetch.mockImplementation(async () => jsonResponse({ pods: [], pagination: { hasNextPage: true, nextCursor: "same" } }));
        await expect(makeClient().listPods()).rejects.toThrow(/repeated/);
    });
    it("getPod: GET /pods/{id}; PROVISIONING/STARTING report as desiredStatus RUNNING (runpodctl legacyDesiredStatus)", async () => {
        mockFetch.mockResolvedValueOnce(jsonResponse({ id: "pod1", name: "t", status: "STARTING", runtime: null }));
        const pod = await makeClient().getPod("pod1");
        expect(call(0)).toEqual({ url: `${BASE}/pods/pod1`, method: "GET", body: undefined });
        expect(pod.desiredStatus).toBe("RUNNING");
        expect(pod.publicIp).toBeUndefined();
        expect(pod.portMappings).toBeUndefined();
    });
    it("getPod: an ssh port on a private/CGNAT address is not reported as publicIp", async () => {
        mockFetch.mockResolvedValueOnce(jsonResponse({
            id: "p", name: "t", status: "RUNNING",
            runtime: { uptime: 5, ports: [{ ip: "100.65.17.95", private: 22, public: 60476, type: "tcp" }] },
        }));
        const pod = await makeClient().getPod("p");
        expect(pod.publicIp).toBeUndefined();
        expect(makeClient().getSshArgs(pod)).toBeNull();
    });
    it("getPod: maps a CPU pod and a network-volume mount", async () => {
        mockFetch.mockResolvedValueOnce(jsonResponse({
            id: "c1", name: "cpu", status: "EXITED",
            cpu: { id: "cpu3g", vcpuCount: 2, memory: 8 },
            mounts: { network: [{ volumeId: "nv1", path: "/workspace" }] },
        }));
        const pod = await makeClient().getPod("c1");
        expect(pod).toMatchObject({ desiredStatus: "EXITED", cpuFlavorId: "cpu3g", vcpuCount: 2, memoryInGb: 8, networkVolumeId: "nv1", volumeMountPath: "/workspace" });
        expect(pod.gpu).toBeUndefined();
    });
    it("rejects an empty pod id before any request (v2 would redirect it to the collection)", async () => {
        await expect(makeClient().deletePod("")).rejects.toThrow(/invalid resource id/);
        await expect(makeClient().getPod("../x")).rejects.toThrow(/invalid resource id/);
        await expect(makeClient().deletePod(".")).rejects.toThrow(/invalid resource id/);
        await expect(makeClient().stopPod("..")).rejects.toThrow(/invalid resource id/);
        await expect(makeClient().deleteNetworkVolume("")).rejects.toThrow(/invalid resource id/);
        expect(mockFetch).not.toHaveBeenCalled();
    });
    it("does not follow redirects", async () => {
        mockFetch.mockResolvedValueOnce(jsonResponse({ id: "pod1", name: "t", status: "RUNNING" }));
        await makeClient().getPod("pod1");
        expect(mockFetch.mock.calls[0][1].redirect).toBe("manual");
    });
    it("a 3xx reply is an error, not a success", async () => {
        mockFetch.mockResolvedValueOnce(new Response(null, { status: 302, headers: { Location: "https://api.runpod.io/v2/pods" } }));
        await expect(makeClient().deletePod("pod1")).rejects.toThrow("RunPod REST API DELETE /pods/pod1: 302");
    });
    it("only tcp ports go into portMappings (an http port on a public address does not)", async () => {
        mockFetch.mockResolvedValueOnce(jsonResponse({
            id: "p", name: "t", status: "RUNNING",
            runtime: { uptime: 5, ports: [
                    { ip: "1.2.3.4", private: 8888, public: 40888, type: "http" },
                    { ip: "1.2.3.4", private: 22, public: 40022, type: "TCP" },
                ] },
        }));
        const pod = await makeClient().getPod("p");
        expect(pod.portMappings).toEqual({ "22": 40022 });
        expect(pod.publicIp).toBe("1.2.3.4");
    });
    it("throws on HTTP error with status and body", async () => {
        mockFetch.mockResolvedValueOnce(errorResponse(401, "Unauthorized"));
        await expect(makeClient().listPods()).rejects.toThrow("RunPod REST API GET /pods: 401 Unauthorized");
    });
    it("throws on 500 server error", async () => {
        mockFetch.mockResolvedValueOnce(errorResponse(500, "Internal Server Error"));
        await expect(makeClient().getPod("pod1")).rejects.toThrow("RunPod REST API GET /pods/pod1: 500 Internal Server Error");
    });
    it("createPod (GPU): POST /pods with the exact v2 body", async () => {
        mockFetch.mockResolvedValueOnce(jsonResponse({ id: "new-pod", name: "my-pod", status: "PROVISIONING", cost: 0.44 }));
        const result = await makeClient().createPod({
            name: "my-pod",
            imageName: "runpod/pytorch:2.1.0",
            gpuTypeIds: ["NVIDIA GeForce RTX 3090"],
            gpuCount: 1,
            sshPublicKey: "ssh-ed25519 AAAA",
            env: { FOO: "bar" },
            dataCenterIds: ["US-TX-3"],
        });
        expect(result).toMatchObject({ id: "new-pod", desiredStatus: "RUNNING", costPerHr: 0.44 });
        expect(call(0)).toEqual({
            url: `${BASE}/pods`,
            method: "POST",
            body: {
                name: "my-pod",
                image: "runpod/pytorch:2.1.0",
                disk: 50,
                ports: ["22/tcp"],
                env: { FOO: "bar", SSH_PUBLIC_KEY: "ssh-ed25519 AAAA" },
                startSsh: true,
                cloud: "COMMUNITY",
                mounts: { persistent: { size: 20, path: "/workspace" } },
                dataCenterIds: ["US-TX-3"],
                gpu: { id: "NVIDIA GeForce RTX 3090", count: 1 },
            },
        });
    });
    it("createPod (GPU): network volume replaces the pod volume; dockerArgs → cmd; cloud ALL tries COMMUNITY first", async () => {
        mockFetch.mockResolvedValueOnce(jsonResponse({ id: "p", name: "n", status: "PROVISIONING" }));
        await makeClient().createPod({
            name: "n",
            imageName: "img",
            gpuTypeIds: ["NVIDIA A40"],
            gpuCount: 4,
            volumeInGb: 20,
            networkVolumeId: "nv-1",
            dockerArgs: `bash -c "sleep infinity"`,
            cloudType: "ALL",
        });
        const body = call(0).body;
        expect(body.mounts).toEqual({ network: [{ volumeId: "nv-1", path: "/workspace" }] });
        expect(body.cmd).toEqual(["bash", "-c", "sleep infinity"]);
        expect(body.gpu).toEqual({ id: "NVIDIA A40", count: 4 });
        expect(body.cloud).toBe("COMMUNITY");
        expect(mockFetch).toHaveBeenCalledTimes(1);
        // v1 field names must not leak into the v2 body
        for (const k of ["imageName", "gpuTypeIds", "gpuCount", "containerDiskInGb", "volumeInGb", "volumeMountPath", "networkVolumeId", "dockerArgs", "cloudType", "interruptible", "supportPublicIp", "computeType"]) {
            expect(body).not.toHaveProperty(k);
        }
    });
    it("createPod (GPU): a pod volume below v2's 10 GB minimum is raised to it", async () => {
        mockFetch.mockResolvedValueOnce(jsonResponse({ id: "p", name: "n", status: "PROVISIONING" }));
        await makeClient().createPod({ name: "n", imageName: "img", gpuTypeIds: ["X"], volumeInGb: 5 });
        expect(call(0).body.mounts).toEqual({ persistent: { size: 10, path: "/workspace" } });
    });
    it("createPod (GPU): volumeInGb 0 sends no mounts", async () => {
        mockFetch.mockResolvedValueOnce(jsonResponse({ id: "p", name: "n", status: "PROVISIONING" }));
        await makeClient().createPod({ name: "n", imageName: "img", gpuTypeIds: ["X"], volumeInGb: 0 });
        expect(call(0).body).not.toHaveProperty("mounts");
    });
    it("createPod (CPU, custom order): POST /pods with cpu {id, vcpuCount}, no gpu, no pod volume", async () => {
        mockFetch.mockResolvedValueOnce(jsonResponse({ id: "cpu-pod", name: "cpu-job", status: "PROVISIONING", cpu: { id: "cpu5c", vcpuCount: 16, memory: 32 } }));
        const result = await makeClient().createPod({
            name: "cpu-job",
            imageName: "ubuntu:22.04",
            computeType: "CPU",
            vcpuCount: 16,
            cpuFlavorIds: ["cpu5c", "cpu3c"],
            cpuFlavorPriority: "custom",
            volumeInGb: 20,
            dataCenterIds: ["EU-RO-1"],
        });
        expect(result).toMatchObject({ id: "cpu-pod", cpuFlavorId: "cpu5c" });
        expect(mockFetch).toHaveBeenCalledTimes(1); // custom order: no catalog lookup
        expect(call(0)).toEqual({
            url: `${BASE}/pods`,
            method: "POST",
            body: {
                name: "cpu-job",
                image: "ubuntu:22.04",
                disk: 50,
                ports: ["22/tcp"],
                env: {},
                startSsh: true,
                cloud: "COMMUNITY",
                dataCenterIds: ["EU-RO-1"],
                cpu: { id: "cpu5c", vcpuCount: 16 },
            },
        });
    });
    it("createPod (CPU): a 400/409 refusal moves on to the next flavor", async () => {
        mockFetch
            .mockResolvedValueOnce(errorResponse(409, '{"detail":"There are no longer any instances available"}'))
            .mockResolvedValueOnce(jsonResponse({ id: "cpu-pod", name: "x", status: "PROVISIONING", cpu: { id: "cpu3c" } }));
        const pod = await makeClient().createPod({ name: "x", imageName: "img", computeType: "CPU", cpuFlavorIds: ["cpu5c", "cpu3c"], cpuFlavorPriority: "custom" });
        expect(pod.cpuFlavorId).toBe("cpu3c");
        expect(call(0).body.cpu).toEqual({ id: "cpu5c", vcpuCount: 2 });
        expect(call(1).body.cpu).toEqual({ id: "cpu3c", vcpuCount: 2 });
    });
    it("createPod (CPU): a 5xx stops the walk (the pod may exist — never buy a second one)", async () => {
        mockFetch.mockResolvedValueOnce(errorResponse(502, "Bad Gateway"));
        await expect(makeClient().createPod({ name: "x", imageName: "img", computeType: "CPU", cpuFlavorIds: ["cpu5c", "cpu3c"], cpuFlavorPriority: "custom" })).rejects.toThrow("502");
        expect(mockFetch).toHaveBeenCalledTimes(1);
    });
    it("createPod (CPU, availability): orders flavors by GET /catalog/cpus stock", async () => {
        mockFetch
            .mockResolvedValueOnce(jsonResponse({ cpus: [{ id: "cpu5c", availability: "NONE" }, { id: "cpu3c", availability: "HIGH" }] }))
            .mockResolvedValueOnce(jsonResponse({ id: "cpu-pod", name: "x", status: "PROVISIONING", cpu: { id: "cpu3c" } }));
        await makeClient().createPod({ name: "x", imageName: "img", computeType: "CPU", cpuFlavorIds: ["cpu5c", "cpu3c"], cpuFlavorPriority: "availability" });
        expect(call(0)).toEqual({ url: `${BASE}/catalog/cpus?include=AVAILABILITY&product=POD&vcpuCount=2`, method: "GET", body: undefined });
        expect(call(1).body.cpu).toEqual({ id: "cpu3c", vcpuCount: 2 });
    });
    it("createPod cloud ALL: a 409 on COMMUNITY falls back to SECURE", async () => {
        mockFetch
            .mockResolvedValueOnce(errorResponse(409, '{"detail":"no instances"}'))
            .mockResolvedValueOnce(jsonResponse({ id: "p", name: "n", status: "PROVISIONING" }));
        await makeClient().createPod({ name: "n", imageName: "img", gpuTypeIds: ["X"], cloudType: "ALL" });
        expect([call(0), call(1)].map((c) => [c.method, c.url, c.body.cloud])).toEqual([
            ["POST", `${BASE}/pods`, "COMMUNITY"],
            ["POST", `${BASE}/pods`, "SECURE"],
        ]);
    });
    it("createPod cloud ALL (CPU): every flavor on COMMUNITY, then on SECURE", async () => {
        mockFetch
            .mockResolvedValueOnce(errorResponse(400, "{}"))
            .mockResolvedValueOnce(errorResponse(409, "{}"))
            .mockResolvedValueOnce(errorResponse(409, "{}"))
            .mockResolvedValueOnce(jsonResponse({ id: "p", name: "n", status: "PROVISIONING" }));
        await makeClient().createPod({ name: "n", imageName: "img", computeType: "CPU", cpuFlavorIds: ["cpu5c", "cpu3c"], cpuFlavorPriority: "custom", cloudType: "ALL" });
        expect([0, 1, 2, 3].map((n) => [call(n).body.cloud, call(n).body.cpu.id])).toEqual([
            ["COMMUNITY", "cpu5c"], ["COMMUNITY", "cpu3c"], ["SECURE", "cpu5c"], ["SECURE", "cpu3c"],
        ]);
    });
    it("createPod cloud ALL: an uncertain reply on COMMUNITY is not retried on SECURE", async () => {
        mockFetch.mockResolvedValueOnce(errorResponse(502, "Bad Gateway"));
        await expect(makeClient().createPod({ name: "n", imageName: "img", gpuTypeIds: ["X"], cloudType: "ALL" })).rejects.toThrow("502");
        expect(mockFetch).toHaveBeenCalledTimes(1);
    });
    it("isCreateRefusal: only 400/409, GraphQL error answers and local validation are refusals", async () => {
        const { isCreateRefusal, RunPodRestError, CreateRefusedError, RunPodGraphQLError } = await import("../api.js");
        expect(isCreateRefusal(new RunPodRestError("x", 400))).toBe(true);
        expect(isCreateRefusal(new RunPodRestError("x", 409))).toBe(true);
        expect(isCreateRefusal(new CreateRefusedError("x"))).toBe(true);
        expect(isCreateRefusal(new RunPodGraphQLError("x"))).toBe(true);
        for (const code of [422, 429, 500, 502, 503])
            expect(isCreateRefusal(new RunPodRestError("x", code))).toBe(false);
        expect(isCreateRefusal(new Error("request timed out"))).toBe(false);
        expect(isCreateRefusal(new TypeError("fetch failed"))).toBe(false);
        expect(isCreateRefusal(new SyntaxError("Unexpected token <"))).toBe(false);
    });
    it("createPod (GPU) throws when gpuTypeIds is missing", async () => {
        await expect(makeClient().createPod({ name: "x", imageName: "img" })).rejects.toThrow(/gpuTypeIds/);
        expect(mockFetch).not.toHaveBeenCalled();
    });
    it("createPod refuses interruptible (v2 has no spot field) without sending anything", async () => {
        await expect(makeClient().createPod({ name: "x", imageName: "img", gpuTypeIds: ["X"], interruptible: true })).rejects.toThrow(/interruptible/);
        expect(mockFetch).not.toHaveBeenCalled();
    });
    it("createPod refuses more than one GPU type (v2 gpu.id is singular)", async () => {
        await expect(makeClient().createPod({ name: "x", imageName: "img", gpuTypeIds: ["A", "B"] })).rejects.toThrow(/exactly one GPU type/);
        expect(mockFetch).not.toHaveBeenCalled();
    });
    it("createPod reports an accepted create with no pod id instead of a blank pod", async () => {
        mockFetch.mockResolvedValueOnce(jsonResponse({}));
        await expect(makeClient().createPod({ name: "x", imageName: "img", gpuTypeIds: ["X"] })).rejects.toThrow(/no pod id/);
    });
    it("deletePod: DELETE /pods/{id}", async () => {
        mockFetch.mockResolvedValueOnce(new Response(null, { status: 204 }));
        await makeClient().deletePod("pod1");
        expect(call(0)).toEqual({ url: `${BASE}/pods/pod1`, method: "DELETE", body: undefined });
    });
    it.each(["stop", "start", "restart"])("%sPod: POST /pods/{id}/action {action}", async (action) => {
        mockFetch.mockResolvedValueOnce(jsonResponse({ id: "pod1", name: "t", status: "EXITED" }));
        const client = makeClient();
        if (action === "stop")
            await client.stopPod("pod1");
        if (action === "start")
            await client.startPod("pod1");
        if (action === "restart")
            await client.restartPod("pod1");
        expect(call(0)).toEqual({ url: `${BASE}/pods/pod1/action`, method: "POST", body: { action } });
    });
});
describe("parseDockerArgs (runpodctl ParseDockerArgs)", () => {
    it("uses a JSON {cmd, entrypoint} object as-is", async () => {
        const { parseDockerArgs } = await import("../api.js");
        expect(parseDockerArgs('{"cmd":["sleep","infinity"],"entrypoint":["/bin/sh","-c"]}')).toEqual({ cmd: ["sleep", "infinity"], entrypoint: ["/bin/sh", "-c"] });
    });
    it("shell-splits anything else into cmd", async () => {
        const { parseDockerArgs } = await import("../api.js");
        expect(parseDockerArgs(`python -u 'my app.py' --x "a b"`)).toEqual({ cmd: ["python", "-u", "my app.py", "--x", "a b"] });
    });
    it("takes cmd/entrypoint from JSON only when they are arrays; otherwise shell-splits the string", async () => {
        const { parseDockerArgs } = await import("../api.js");
        expect(parseDockerArgs('{"cmd":["a"],"entrypoint":"b"}')).toEqual({ cmd: ["a"], entrypoint: undefined });
        expect(parseDockerArgs('{"cmd":"sleep 1"}')).toEqual({ cmd: ["{cmd:sleep 1}"] });
    });
    it("falls back to a whitespace split on unbalanced quotes", async () => {
        const { parseDockerArgs } = await import("../api.js");
        expect(parseDockerArgs(`echo "oops`)).toEqual({ cmd: ["echo", '"oops'] });
    });
});
// ── GraphQL API ──
describe("graphqlRequest", () => {
    it("listGpuTypes parses GPU data", async () => {
        const data = {
            data: {
                gpuTypes: [
                    {
                        id: "NVIDIA GeForce RTX 3090",
                        displayName: "RTX 3090",
                        memoryInGb: 24,
                        communityCloud: true,
                        secureCloud: false,
                        communityPrice: 0.44,
                        communitySpotPrice: 0.2,
                        securePrice: null,
                        secureSpotPrice: null,
                        lowestPrice: { minimumBidPrice: 0.2, uninterruptablePrice: 0.44, stockStatus: "High" },
                    },
                ],
            },
        };
        mockFetch.mockResolvedValueOnce(jsonResponse(data));
        const client = makeClient();
        const gpus = await client.listGpuTypes();
        expect(gpus).toHaveLength(1);
        expect(gpus[0].displayName).toBe("RTX 3090");
        expect(gpus[0].memoryInGb).toBe(24);
        expect(gpus[0].lowestPrice?.stockStatus).toBe("High");
    });
    it("throws on GraphQL errors", async () => {
        const data = {
            data: null,
            errors: [{ message: "Invalid query" }, { message: "Field not found" }],
        };
        mockFetch.mockResolvedValueOnce(jsonResponse(data));
        const client = makeClient();
        await expect(client.listGpuTypes()).rejects.toThrow("RunPod GraphQL: Invalid query, Field not found");
    });
    it("throws on HTTP error for GraphQL", async () => {
        mockFetch.mockResolvedValueOnce(errorResponse(403, "Forbidden"));
        const client = makeClient();
        await expect(client.listGpuTypes()).rejects.toThrow("RunPod GraphQL API: 403 Forbidden");
    });
    it("createSpotPod throws when gpuTypeIds is missing (spot is GPU-only)", async () => {
        const client = makeClient();
        await expect(client.createSpotPod({
            name: "x",
            imageName: "img",
            bidPerGpu: 0.5,
        })).rejects.toThrow(/gpuTypeIds/);
        expect(mockFetch).not.toHaveBeenCalled();
    });
    it("createSpotPod sends mutation with variables", async () => {
        const data = { data: { podRentInterruptable: { id: "spot-pod-1", imageName: "test", machineId: "m1" } } };
        mockFetch.mockResolvedValueOnce(jsonResponse(data));
        const client = makeClient();
        const result = await client.createSpotPod({
            name: "spot-test",
            imageName: "runpod/pytorch:2.1.0",
            gpuTypeIds: ["NVIDIA GeForce RTX 3090"],
            gpuCount: 1,
            bidPerGpu: 0.25,
        });
        expect(result.id).toBe("spot-pod-1");
        const callBody = JSON.parse(mockFetch.mock.calls[0][1].body);
        expect(callBody.variables.input.bidPerGpu).toBe(0.25);
        expect(callBody.variables.input.name).toBe("spot-test");
    });
});
// ── SSH Helpers ──
describe("getSshArgs", () => {
    it("returns SSH args with key path", () => {
        const client = makeClient();
        const pod = { id: "p1", name: "test", desiredStatus: "RUNNING", publicIp: "1.2.3.4", portMappings: { "22": 10022 } };
        const args = client.getSshArgs(pod);
        expect(args).toEqual([
            "ssh",
            "-o", "StrictHostKeyChecking=no",
            "-o", "ConnectTimeout=15",
            "-o", "BatchMode=yes",
            "-o", "ServerAliveInterval=15",
            "-o", "ServerAliveCountMax=3",
            "-p", "10022",
            "-i", "/tmp/test_key",
            "root@1.2.3.4",
        ]);
    });
    it("returns null when pod has no public IP", () => {
        const client = makeClient();
        const pod = { id: "p1", name: "test", desiredStatus: "RUNNING", publicIp: null, portMappings: { "22": 10022 } };
        expect(client.getSshArgs(pod)).toBeNull();
    });
    it("returns null when pod has no SSH port", () => {
        const client = makeClient();
        const pod = { id: "p1", name: "test", desiredStatus: "RUNNING", publicIp: "1.2.3.4", portMappings: {} };
        expect(client.getSshArgs(pod)).toBeNull();
    });
    it("getSshCommandString returns joined string", () => {
        const client = makeClient();
        const pod = { id: "p1", name: "test", desiredStatus: "RUNNING", publicIp: "1.2.3.4", portMappings: { "22": 10022 } };
        const cmd = client.getSshCommandString(pod);
        expect(cmd).toBe("ssh -o StrictHostKeyChecking=no -o ConnectTimeout=15 -o BatchMode=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -p 10022 -i /tmp/test_key root@1.2.3.4");
    });
});
// ── Rsync Helpers ──
describe("getRsyncArgs", () => {
    it("returns upload rsync args", () => {
        const client = makeClient();
        const pod = { id: "p1", name: "test", desiredStatus: "RUNNING", publicIp: "1.2.3.4", portMappings: { "22": 10022 } };
        const args = client.getRsyncArgs(pod, "/local/data", "/workspace/data", "upload");
        expect(args).not.toBeNull();
        expect(args[0]).toBe("rsync");
        expect(args).toContain("/local/data");
        expect(args.at(-1)).toBe("root@1.2.3.4:/workspace/data");
    });
    it("returns download rsync args", () => {
        const client = makeClient();
        const pod = { id: "p1", name: "test", desiredStatus: "RUNNING", publicIp: "1.2.3.4", portMappings: { "22": 10022 } };
        const args = client.getRsyncArgs(pod, "/local/out", "/workspace/results", "download");
        expect(args).not.toBeNull();
        expect(args.at(-1)).toBe("/local/out");
        expect(args).toContain("root@1.2.3.4:/workspace/results");
    });
    it("returns null when pod not ready", () => {
        const client = makeClient();
        const pod = { id: "p1", name: "test", desiredStatus: "RUNNING", publicIp: null };
        expect(client.getRsyncArgs(pod, "/a", "/b", "upload")).toBeNull();
    });
    it("uses rsync's --no-owner/--no-group, never the tar-only --no-same-owner/--no-same-group", () => {
        const client = makeClient();
        const pod = { id: "p1", name: "test", desiredStatus: "RUNNING", publicIp: "1.2.3.4", portMappings: { "22": 10022 } };
        for (const direction of ["upload", "download"]) {
            const args = client.getRsyncArgs(pod, "/local/data", "/workspace/data", direction);
            expect(args).toContain("--no-owner");
            expect(args).toContain("--no-group");
            expect(args).not.toContain("--no-same-owner");
            expect(args).not.toContain("--no-same-group");
        }
    });
    it("includes --stats flag and excludes -v (verbose)", () => {
        const client = makeClient();
        const pod = { id: "p1", name: "test", desiredStatus: "RUNNING", publicIp: "1.2.3.4", portMappings: { "22": 10022 } };
        const args = client.getRsyncArgs(pod, "/local/data", "/workspace/data", "upload");
        expect(args).toContain("--stats");
        expect(args.join(" ")).not.toMatch(/\b-v\b/);
        expect(args.join(" ")).not.toMatch(/-avzP/);
    });
    it("includes --skip-compress for ML binary formats", () => {
        const client = makeClient();
        const pod = { id: "p1", name: "test", desiredStatus: "RUNNING", publicIp: "1.2.3.4", portMappings: { "22": 10022 } };
        const args = client.getRsyncArgs(pod, "/local/data", "/workspace/data", "upload");
        const skipCompress = args.find((a) => a.startsWith("--skip-compress="));
        expect(skipCompress).toBeDefined();
        expect(skipCompress).toContain("pt");
        expect(skipCompress).toContain("safetensors");
        expect(skipCompress).toContain("gguf");
    });
    it("includes --timeout=120 for rsync transfer timeout", () => {
        const client = makeClient();
        const pod = { id: "p1", name: "test", desiredStatus: "RUNNING", publicIp: "1.2.3.4", portMappings: { "22": 10022 } };
        const args = client.getRsyncArgs(pod, "/local/data", "/workspace/data", "upload");
        expect(args).toContain("--timeout=120");
    });
    it("includes ConnectTimeout and BatchMode in rsync ssh command", () => {
        const client = makeClient();
        const pod = { id: "p1", name: "test", desiredStatus: "RUNNING", publicIp: "1.2.3.4", portMappings: { "22": 10022 } };
        const args = client.getRsyncArgs(pod, "/local/data", "/workspace/data", "upload");
        const sshArg = args.find((a) => a.startsWith("ssh "));
        expect(sshArg).toContain("ConnectTimeout=15");
        expect(sshArg).toContain("BatchMode=yes");
        // ServerAlive excluded from rsync ssh (false positives during idle compression)
        expect(sshArg).not.toContain("ServerAliveInterval");
    });
});
// ── waitForPod ──
describe("waitForPod", () => {
    it("resolves when pod is running with SSH ready", async () => {
        const client = makeClient();
        const readyPod = {
            id: "p1", name: "test", desiredStatus: "RUNNING",
            publicIp: "1.2.3.4", portMappings: { "22": 10022 },
        };
        vi.spyOn(client, "getPod").mockResolvedValue(readyPod);
        vi.spyOn(client, "tcpProbe").mockResolvedValue(true);
        vi.spyOn(client, "sshAuthProbe").mockResolvedValue("ok");
        const pod = await client.waitForPod("p1", 5000, 100);
        expect(pod.id).toBe("p1");
    });
    it("throws on terminal state (EXITED)", async () => {
        const client = makeClient();
        const exitedPod = { id: "p1", name: "test", desiredStatus: "EXITED" };
        vi.spyOn(client, "getPod").mockResolvedValue(exitedPod);
        await expect(client.waitForPod("p1", 5000, 100)).rejects.toThrow("terminal state: EXITED");
    });
    it("throws on timeout when pod never becomes ready", async () => {
        const client = makeClient();
        const pendingPod = { id: "p1", name: "test", desiredStatus: "CREATED" };
        vi.spyOn(client, "getPod").mockResolvedValue(pendingPod);
        await expect(client.waitForPod("p1", 300, 100)).rejects.toThrow("did not become ready");
    });
    it("a RUNNING pod with no public SSH port times out with the billing / SECURE hint", async () => {
        const client = makeClient();
        vi.spyOn(client, "getPod").mockResolvedValue({ id: "p1", name: "t", desiredStatus: "RUNNING" });
        await expect(client.waitForPod("p1", 300, 100)).rejects.toThrow("no public SSH port after 0.3s; pod p1 is still running and billing — delete_pod, or retry with cloudType SECURE");
    });
    it("retries when TCP is ready but authorized_keys not yet injected (auth_fail race)", async () => {
        // Regression: authorized_keys injected after SSH daemon starts — TCP open ≠ auth ready.
        // waitForPod must keep retrying when sshAuthProbe returns auth_fail.
        const client = makeClient();
        const readyPod = {
            id: "p1", name: "test", desiredStatus: "RUNNING",
            publicIp: "1.2.3.4", portMappings: { "22": 10022 },
        };
        vi.spyOn(client, "getPod").mockResolvedValue(readyPod);
        vi.spyOn(client, "tcpProbe").mockResolvedValue(true);
        let authCallCount = 0;
        vi.spyOn(client, "sshAuthProbe").mockImplementation(async () => {
            authCallCount++;
            return authCallCount >= 3 ? "ok" : "auth_fail";
        });
        const pod = await client.waitForPod("p1", 5000, 10);
        expect(pod.id).toBe("p1");
        expect(authCallCount).toBeGreaterThanOrEqual(3);
    });
    it("calls onProgress callback with status updates", async () => {
        const client = makeClient();
        const pendingPod = { id: "p1", name: "test", desiredStatus: "CREATED" };
        const readyPod = {
            id: "p1", name: "test", desiredStatus: "RUNNING",
            publicIp: "1.2.3.4", portMappings: { "22": 10022 },
        };
        let callCount = 0;
        vi.spyOn(client, "getPod").mockImplementation(async () => {
            callCount++;
            return (callCount >= 2 ? readyPod : pendingPod);
        });
        vi.spyOn(client, "tcpProbe").mockResolvedValue(true);
        vi.spyOn(client, "sshAuthProbe").mockResolvedValue("ok");
        const messages = [];
        await client.waitForPod("p1", 5000, 50, (msg) => messages.push(msg));
        expect(messages.length).toBeGreaterThan(0);
        expect(messages.some((m) => m.includes("CREATED") || m.includes("RUNNING"))).toBe(true);
    });
});
// ── Network Volume API ──
describe("network volume methods", () => {
    it("listNetworkVolumes returns volumes from GraphQL", async () => {
        const volumes = [
            { id: "vol1", name: "train-data", size: 20, dataCenterId: "US-TX-3" },
            { id: "vol2", name: "checkpoints", size: 50, dataCenterId: "EU-RO-1" },
        ];
        mockFetch.mockResolvedValueOnce(new Response(JSON.stringify({ data: { myself: { networkVolumes: volumes } } })));
        const client = makeClient();
        const result = await client.listNetworkVolumes();
        expect(result).toHaveLength(2);
        expect(result[0].name).toBe("train-data");
        expect(result[1].dataCenterId).toBe("EU-RO-1");
    });
    it("getNetworkVolume returns matching volume", async () => {
        const volumes = [
            { id: "vol1", name: "train-data", size: 20, dataCenterId: "US-TX-3" },
        ];
        mockFetch.mockResolvedValueOnce(new Response(JSON.stringify({ data: { myself: { networkVolumes: volumes } } })));
        const client = makeClient();
        const result = await client.getNetworkVolume("vol1");
        expect(result).not.toBeNull();
        expect(result.name).toBe("train-data");
    });
    it("getNetworkVolume returns null for missing volume", async () => {
        mockFetch.mockResolvedValueOnce(new Response(JSON.stringify({ data: { myself: { networkVolumes: [] } } })));
        const client = makeClient();
        const result = await client.getNetworkVolume("nonexistent");
        expect(result).toBeNull();
    });
    it("createNetworkVolume sends correct GraphQL mutation", async () => {
        const created = { id: "vol-new", name: "my-vol", size: 10, dataCenterId: "US-TX-3" };
        mockFetch.mockResolvedValueOnce(new Response(JSON.stringify({ data: { createNetworkVolume: created } })));
        const client = makeClient();
        const result = await client.createNetworkVolume("my-vol", 10, "US-TX-3");
        expect(result.id).toBe("vol-new");
        expect(result.size).toBe(10);
        // Verify the request body
        const call = mockFetch.mock.calls[0];
        const body = JSON.parse(call[1].body);
        expect(body.query).toContain("createNetworkVolume");
        expect(body.variables.input).toEqual({ name: "my-vol", size: 10, dataCenterId: "US-TX-3" });
    });
    it("deleteNetworkVolume: DELETE /network-volumes/{id} (v2)", async () => {
        mockFetch.mockResolvedValueOnce(new Response(null, { status: 204 }));
        await makeClient().deleteNetworkVolume("vol-123");
        expect(call(0)).toEqual({ url: `${BASE}/network-volumes/vol-123`, method: "DELETE", body: undefined });
    });
});
// ── Network error simulation ──
describe("network errors", () => {
    it("handles fetch rejection (network timeout)", async () => {
        mockFetch.mockRejectedValueOnce(new TypeError("fetch failed"));
        const client = makeClient();
        await expect(client.listPods()).rejects.toThrow("fetch failed");
    });
});
// ── spawnAsync ──
import { spawnAsync } from "../api.js";
describe("spawnAsync", () => {
    it("captures stdout from a simple command", async () => {
        const result = await spawnAsync("echo", ["hello"]);
        expect(result.stdout.trim()).toBe("hello");
        expect(result.stderr).toBe("");
        expect(result.status).toBe(0);
        expect(result.error).toBeUndefined();
    });
    it("captures stderr and non-zero exit code", async () => {
        const result = await spawnAsync("bash", ["-c", "echo err >&2; exit 42"]);
        expect(result.stderr.trim()).toBe("err");
        expect(result.status).toBe(42);
    });
    it("returns error for non-existent command", async () => {
        const result = await spawnAsync("__nonexistent_cmd__", []);
        expect(result.error).toBeDefined();
    });
    it("respects timeout", async () => {
        const result = await spawnAsync("sleep", ["10"], { timeout: 500 });
        // Node kills the process on timeout, status is null (signaled, not exited)
        expect(result.status).toBeNull();
    });
});
//# sourceMappingURL=api.test.js.map