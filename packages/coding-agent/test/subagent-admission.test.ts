/**
 * Admission gate for subagent spawns: a single extension controller decides
 * before any native work starts, and every returned grant is released once.
 */

import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "bun:test";
import * as fs from "node:fs";
import * as path from "node:path";
import { AuthStorage } from "@oh-my-pi/pi-coding-agent/session/auth-storage";
import { ModelRegistry } from "@oh-my-pi/pi-coding-agent/config/model-registry";
import { SessionManager } from "@oh-my-pi/pi-coding-agent/session/session-manager";
import { ExtensionRunner } from "@oh-my-pi/pi-coding-agent/extensibility/extensions/runner";
import { loadExtensions } from "@oh-my-pi/pi-coding-agent/extensibility/extensions/loader";
import type {
	SubagentAdmissionEvent,
	SubagentAdmissionReleaseReason,
	SubagentAdmissionResult,
} from "@oh-my-pi/pi-coding-agent/extensibility/extensions/types";
import { acquireSubagentAdmission } from "@oh-my-pi/pi-coding-agent/task/subagent-admission";
import type { EmitSubagentAdmission } from "@oh-my-pi/pi-coding-agent/task/subagent-admission";
import { ToolAbortError } from "@oh-my-pi/pi-coding-agent/tools/tool-errors";
import { TempDir } from "@oh-my-pi/pi-utils";

const input = { phase: "spawn" as const, id: "worker-1", agent: "task", model: "openai/gpt-5", pinned: false };

/** Drain pending microtask chains without wall-clock waits. */
const flush = async (): Promise<void> => {
	for (let i = 0; i < 3; i += 1) {
		const { promise, resolve } = Promise.withResolvers<void>();
		setImmediate(resolve);
		await promise;
	}
};

type ReleaseRecord = { reason: SubagentAdmissionReleaseReason };

const admit = (
	releases: ReleaseRecord[],
	extra: Partial<Extract<SubagentAdmissionResult, { action: "admit" }>> = {},
) => ({
	action: "admit" as const,
	release: (reason: SubagentAdmissionReleaseReason) => {
		releases.push({ reason });
	},
	...extra,
});

describe("acquireSubagentAdmission", () => {
	it("returns undefined for an explicit pass and exposes only the typed event", async () => {
		const seen: SubagentAdmissionEvent[] = [];
		const emit: EmitSubagentAdmission = async event => {
			seen.push(event);
			return { action: "pass" };
		};
		const run = await acquireSubagentAdmission(emit, input);
		expect(run).toBeUndefined();
		expect(seen).toHaveLength(1);
		expect(seen[0]).toMatchObject({
			type: "subagent_admission",
			phase: "spawn",
			id: "worker-1",
			agent: "task",
			model: "openai/gpt-5",
			pinned: false,
		});
		expect(seen[0].signal).toBeInstanceOf(AbortSignal);
		expect("prompt" in seen[0]).toBe(false);
	});

	it("returns a run for an admit and releases it once on settle", async () => {
		const releases: ReleaseRecord[] = [];
		const run = await acquireSubagentAdmission(async () => admit(releases), input);
		expect(run?.model).toBe("openai/gpt-5");
		await run?.beforeRequest("openai/gpt-5");
		await run?.settle();
		await run?.settle();
		expect(releases).toEqual([{ reason: "settled" }]);
		await expect(run?.beforeRequest("openai/gpt-5")).rejects.toThrow();
	});

	it("throws on block and on malformed decisions", async () => {
		await expect(acquireSubagentAdmission(async () => ({ action: "block", reason: "quota" }), input)).rejects.toThrow(
			"quota",
		);
		await expect(acquireSubagentAdmission(async () => undefined as never, input)).rejects.toThrow();
		await expect(acquireSubagentAdmission(async () => ({ action: "admit" }) as never, input)).rejects.toThrow();
		await expect(acquireSubagentAdmission(async () => ({ action: "block" }) as never, input)).rejects.toThrow();
	});

	it("exposes canSelect only on an initial spawn, never on resume or transfer", async () => {
		const canSelect = (model: string) => model === "openai/gpt-5";
		const spawnEvents: SubagentAdmissionEvent[] = [];
		const spawnRun = await acquireSubagentAdmission(
			async event => {
				spawnEvents.push(event);
				return { action: "pass" };
			},
			{ ...input, canSelect },
		);
		expect(spawnRun).toBeUndefined();
		expect(spawnEvents[0].canSelect).toBe(canSelect);

		const resumeEvents: SubagentAdmissionEvent[] = [];
		await acquireSubagentAdmission(
			async event => {
				resumeEvents.push(event);
				return { action: "pass" };
			},
			{ ...input, phase: "resume", canSelect },
		);
		expect("canSelect" in resumeEvents[0]).toBe(false);

		const transferEvents: SubagentAdmissionEvent[] = [];
		const run = await acquireSubagentAdmission(
			async event => {
				transferEvents.push(event);
				return admit([], { model: event.model });
			},
			{ ...input, canSelect },
		);
		await run?.beforeRequest("anthropic/claude-sonnet-4-5");
		expect(transferEvents[0].canSelect).toBe(canSelect);
		expect("canSelect" in transferEvents[1]).toBe(false);
		expect(transferEvents[1]).toMatchObject({ phase: "transfer", model: "anthropic/claude-sonnet-4-5" });
		await run?.settle();
	});

	it("rejects a model change for a pinned spawn and releases the discarded grant", async () => {
		const releases: ReleaseRecord[] = [];
		await expect(
			acquireSubagentAdmission(async () => admit(releases, { model: "openai/other" }), { ...input, pinned: true }),
		).rejects.toThrow();
		expect(releases).toEqual([{ reason: "cancelled" }]);
	});

	it("rejects a model change on resume and allows an alternate on an unpinned spawn", async () => {
		const resumeReleases: ReleaseRecord[] = [];
		await expect(
			acquireSubagentAdmission(async () => admit(resumeReleases, { model: "openai/other" }), {
				...input,
				phase: "resume",
			}),
		).rejects.toThrow();
		expect(resumeReleases).toEqual([{ reason: "cancelled" }]);

		const run = await acquireSubagentAdmission(
			async () => admit([], { model: "anthropic/claude-sonnet-4-5" }),
			input,
		);
		expect(run?.model).toBe("anthropic/claude-sonnet-4-5");
	});

	it("aborts a waiting acquisition and releases a late grant once", async () => {
		const releases: ReleaseRecord[] = [];
		const gate = Promise.withResolvers<SubagentAdmissionResult>();
		const controller = new AbortController();
		const pending = acquireSubagentAdmission(async () => gate.promise, input, controller.signal);
		controller.abort();
		await expect(pending).rejects.toThrow(ToolAbortError);
		gate.resolve(admit(releases));
		await flush();
		expect(releases).toEqual([{ reason: "cancelled" }]);
	});

	it("does not call the controller when the signal is already aborted", async () => {
		let calls = 0;
		const controller = new AbortController();
		controller.abort();
		await expect(
			acquireSubagentAdmission(
				async () => {
					calls += 1;
					return { action: "pass" };
				},
				input,
				controller.signal,
			),
		).rejects.toThrow(ToolAbortError);
		expect(calls).toBe(0);
	});

	it("permits a transfer: prior grant released as transfer, new grant held until settle", async () => {
		const releases: ReleaseRecord[] = [];
		const events: SubagentAdmissionEvent[] = [];
		const emit: EmitSubagentAdmission = async event => {
			events.push(event);
			return admit(releases, { model: event.model });
		};
		const run = await acquireSubagentAdmission(emit, input);
		await run?.beforeRequest("anthropic/claude-sonnet-4-5");
		expect(events[1]).toMatchObject({
			phase: "transfer",
			id: "worker-1",
			model: "anthropic/claude-sonnet-4-5",
			pinned: true,
		});
		expect(events[1].runId).toBe(events[0].runId);
		expect(releases).toEqual([{ reason: "transfer" }]);
		await run?.beforeRequest("anthropic/claude-sonnet-4-5");
		expect(events).toHaveLength(2);
		await run?.settle();
		expect(releases).toEqual([{ reason: "transfer" }, { reason: "settled" }]);
	});

	it("rejects a blocked transfer and retires the run so the stale grant cannot be retried", async () => {
		const releases: ReleaseRecord[] = [];
		let calls = 0;
		const run = await acquireSubagentAdmission(async event => {
			calls += 1;
			return event.phase === "transfer" ? { action: "block", reason: "no switch" } : admit(releases);
		}, input);
		await expect(run?.beforeRequest("anthropic/claude-sonnet-4-5")).rejects.toThrow("no switch");
		expect(releases).toEqual([{ reason: "transfer" }]);
		const callsAfterTransfer = calls;
		await expect(run?.beforeRequest("openai/gpt-5")).rejects.toThrow();
		await expect(run?.beforeRequest("anthropic/claude-sonnet-4-5")).rejects.toThrow();
		expect(calls).toBe(callsAfterTransfer);
	});

	it("rejects a pass for a managed transfer", async () => {
		const releases: ReleaseRecord[] = [];
		const run = await acquireSubagentAdmission(
			async event => (event.phase === "transfer" ? { action: "pass" } : admit(releases)),
			input,
		);
		await expect(run?.beforeRequest("anthropic/claude-sonnet-4-5")).rejects.toThrow();
		expect(releases).toEqual([{ reason: "transfer" }]);
	});

	it("releases a late transfer grant as cancelled and retires the run", async () => {
		const releases: ReleaseRecord[] = [];
		const gate = Promise.withResolvers<SubagentAdmissionResult>();
		const entered = Promise.withResolvers<void>();
		const run = await acquireSubagentAdmission(async event => {
			if (event.phase !== "transfer") return admit(releases);
			entered.resolve();
			return gate.promise;
		}, input);
		const controller = new AbortController();
		const pending = run?.beforeRequest("anthropic/claude-sonnet-4-5", controller.signal);
		await entered.promise;
		controller.abort();
		await expect(pending).rejects.toThrow(ToolAbortError);
		gate.resolve(admit(releases));
		await flush();
		expect(releases).toEqual([{ reason: "transfer" }, { reason: "cancelled" }]);
		await expect(run?.beforeRequest("openai/gpt-5")).rejects.toThrow();
	});

	it("settles safely while a transfer is in flight", async () => {
		const releases: ReleaseRecord[] = [];
		const gate = Promise.withResolvers<SubagentAdmissionResult>();
		const run = await acquireSubagentAdmission(
			async event => (event.phase === "transfer" ? gate.promise : admit(releases)),
			input,
		);
		const transfer = run?.beforeRequest("anthropic/claude-sonnet-4-5");
		const settled = run?.settle();
		gate.resolve(admit(releases, { model: "anthropic/claude-sonnet-4-5" }));
		await transfer;
		await settled;
		expect(releases).toEqual([{ reason: "transfer" }, { reason: "settled" }]);
	});
});

describe("ExtensionRunner.emitSubagentAdmission", () => {
	let tempDir: TempDir;
	let sharedTempDir: TempDir;
	let modelRegistry: ModelRegistry;
	let authStorage: AuthStorage;

	const GATE_SOURCE = `
export default function(pi) {
	pi.on("subagent_admission", async (event) => {
		(globalThis.__admissionEvents ??= []).push(event);
		const gate = globalThis.__admissionGate;
		if (gate) await gate;
		return globalThis.__admissionDecision;
	});
}
`;

	const makeRunner = async (files: Record<string, string>) => {
		const dir = path.join(tempDir.path(), "ext");
		fs.mkdirSync(dir, { recursive: true });
		for (const [name, source] of Object.entries(files)) fs.writeFileSync(path.join(dir, name), source);
		const loaded = await loadExtensions(
			Object.keys(files).map(name => path.join(dir, name)),
			tempDir.path(),
		);
		expect(loaded.errors).toEqual([]);
		return new ExtensionRunner(
			loaded.extensions,
			loaded.runtime,
			tempDir.path(),
			SessionManager.inMemory(),
			modelRegistry,
		);
	};

	beforeAll(async () => {
		sharedTempDir = TempDir.createSync("pi-admission-shared-");
		authStorage = await AuthStorage.create(path.join(sharedTempDir.path(), "testauth.db"));
		modelRegistry = new ModelRegistry(authStorage);
	});

	afterAll(() => {
		authStorage.close();
		sharedTempDir.removeSync();
	});

	beforeEach(() => {
		tempDir = TempDir.createSync("pi-admission-test-");
		Reflect.set(globalThis, "__admissionEvents", []);
	});

	afterEach(() => {
		vi.useRealTimers();
		Reflect.deleteProperty(globalThis, "__admissionEvents");
		Reflect.deleteProperty(globalThis, "__admissionGate");
		Reflect.deleteProperty(globalThis, "__admissionDecision");
		tempDir.removeSync();
	});

	it("waits for a handler beyond the ordinary handler budget and admits through acquire", async () => {
		const runner = await makeRunner({ "gate.ts": GATE_SOURCE });
		vi.useFakeTimers();
		const releases: ReleaseRecord[] = [];
		const gate = Promise.withResolvers<void>();
		Reflect.set(globalThis, "__admissionGate", gate.promise);
		Reflect.set(globalThis, "__admissionDecision", admit(releases));
		let settled = false;
		const pending = acquireSubagentAdmission(event => runner.emitSubagentAdmission(event), input).then(run => {
			settled = true;
			return run;
		});
		expect(Reflect.get(globalThis, "__admissionEvents")).toHaveLength(1);
		vi.advanceTimersByTime(31_000);
		for (let i = 0; i < 10; i += 1) await Promise.resolve();
		expect(settled).toBe(false);
		gate.resolve();
		const run = await pending;
		expect(run?.model).toBe("openai/gpt-5");
		await run?.settle();
		expect(releases).toEqual([{ reason: "settled" }]);
	});

	it("cancels a waiting handler through the event signal and releases a late grant", async () => {
		const runner = await makeRunner({ "gate.ts": GATE_SOURCE });
		const releases: ReleaseRecord[] = [];
		const gate = Promise.withResolvers<void>();
		Reflect.set(globalThis, "__admissionGate", gate.promise);
		Reflect.set(globalThis, "__admissionDecision", admit(releases));
		const controller = new AbortController();
		const pending = acquireSubagentAdmission(event => runner.emitSubagentAdmission(event), input, controller.signal);
		controller.abort();
		await expect(pending).rejects.toThrow(ToolAbortError);
		gate.resolve();
		await flush();
		expect(releases).toEqual([{ reason: "cancelled" }]);
	});

	it("fails closed when two handlers claim the event", async () => {
		const runner = await makeRunner({ "a.ts": GATE_SOURCE, "b.ts": GATE_SOURCE });
		const controller = new AbortController();
		await expect(
			runner.emitSubagentAdmission({
				type: "subagent_admission",
				phase: "spawn",
				id: "worker-1",
				runId: "run-1",
				agent: "task",
				model: "openai/gpt-5",
				pinned: false,
				signal: controller.signal,
			}),
		).rejects.toThrow();
		expect(Reflect.get(globalThis, "__admissionEvents")).toEqual([]);
	});

	it("leaves ordinary before_subagent_spawn dispatch unchanged", async () => {
		const runner = await makeRunner({
			"spawn.ts": `
export default function(pi) {
	pi.on("before_subagent_spawn", () => ({ model: "anthropic/claude-sonnet-4-5" }));
}
`,
		});
		const result = await runner.emitBeforeSubagentSpawn({
			type: "before_subagent_spawn",
			agent: "task",
			invocationKind: "task",
			patterns: ["openai/gpt-5"],
		});
		expect(result?.model).toBe("anthropic/claude-sonnet-4-5");
	});
});
