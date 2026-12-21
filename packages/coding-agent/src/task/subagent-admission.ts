import { logger } from "@oh-my-pi/pi-utils";
import type { SubagentAdmissionEvent, SubagentAdmissionResult } from "../extensibility/extensions/types";
import { throwIfAborted, ToolAbortError } from "../tools/tool-errors";

export type EmitSubagentAdmission = (event: SubagentAdmissionEvent) => Promise<SubagentAdmissionResult>;
type Grant = Extract<SubagentAdmissionResult, { action: "admit" }>;
type AdmissionInput = Pick<SubagentAdmissionEvent, "id" | "agent" | "modelRole" | "model" | "pinned" | "canSelect"> & {
	phase: "spawn" | "resume";
};

/** A plain record so the worker bridge can proxy the callbacks to the owning session. */
export interface SubagentAdmissionRun {
	model: string;
	note?: string;
	beforeRequest: (model: string, signal?: AbortSignal) => Promise<void>;
	settle: (reason?: "settled" | "cancelled") => Promise<void>;
}

// A failed cleanup must not mask a worker result or trigger a second release attempt.
async function retire(grant: Grant, reason: "settled" | "cancelled"): Promise<void> {
	try {
		await grant.release(reason);
	} catch (error) {
		logger.error("Subagent admission release failed", { reason, error: String(error) });
	}
}

/** Unlike ordinary extension events, waiting has no deadline. The caller can stop
 * immediately, but retains ownership of a grant the handler might return later. */
async function decide(emit: EmitSubagentAdmission, event: SubagentAdmissionEvent): Promise<Grant | undefined> {
	const { signal } = event;
	throwIfAborted(signal);
	const aborted = Promise.withResolvers<never>();
	const onAbort = () => aborted.reject(new ToolAbortError(undefined, { cause: signal.reason }));
	signal.addEventListener("abort", onAbort, { once: true });
	let decision: SubagentAdmissionResult;
	try {
		const answer = emit(event);
		try {
			decision = await Promise.race([answer, aborted.promise]);
		} catch (error) {
			if (signal.aborted) {
				void answer.then(
					late => {
						if (late?.action === "admit" && typeof late.release === "function") return retire(late, "cancelled");
					},
					() => {},
				);
				throwIfAborted(signal);
			}
			throw error;
		}
	} finally {
		signal.removeEventListener("abort", onAbort);
	}

	// JS extensions need runtime validation. Do it here rather than in the emitter:
	// even a malformed grant may own a resource that must be returned.
	if (decision?.action === "admit" && typeof decision.release === "function") {
		const model = decision.model ?? event.model;
		const fixed = event.phase !== "spawn" || event.pinned;
		if (
			signal.aborted ||
			typeof model !== "string" ||
			!model ||
			decision.model === null ||
			(fixed && model !== event.model) ||
			(decision.note !== undefined && typeof decision.note !== "string")
		) {
			await retire(decision, "cancelled");
			throwIfAborted(signal);
			throw new Error(`Invalid subagent admission grant for ${event.id} on ${event.model}`);
		}
		return decision;
	}
	throwIfAborted(signal);
	if (decision?.action === "pass" && event.phase !== "transfer") return undefined;
	if (decision?.action === "block" && typeof decision.reason === "string") {
		throw new Error(decision.reason || "Subagent admission blocked");
	}
	throw new Error(`Missing or invalid subagent admission decision for ${event.id}`);
}

export async function acquireSubagentAdmission(
	emit: EmitSubagentAdmission,
	input: AdmissionInput,
	signal?: AbortSignal,
): Promise<SubagentAdmissionRun | undefined> {
	const { canSelect, ...rest } = input;
	const event: SubagentAdmissionEvent = {
		...rest,
		type: "subagent_admission",
		runId: crypto.randomUUID(),
		// The eligibility query is bound to an initial spawn; never carry it
		// into a resume or a transfer decision.
		...(canSelect && input.phase === "spawn" ? { canSelect } : {}),
		signal: signal ?? new AbortController().signal,
	};
	let grant = await decide(emit, event);
	if (!grant) return undefined;
	let transfer: Promise<void> | undefined;
	let settlement: Promise<void> | undefined;
	const run: SubagentAdmissionRun = {
		model: grant.model ?? input.model,
		note: grant.note,
		async beforeRequest(model, requestSignal) {
			if (transfer) await transfer;
			throwIfAborted(requestSignal);
			if (!grant || settlement) throw new Error("Subagent run is no longer admitted");
			if (model === run.model) return;
			// No stale grant survives a refused switch. A release failure also stops
			// the transfer: the controller has not confirmed that capacity is free.
			const previous = grant;
			grant = undefined;
			transfer = (async () => {
				await previous.release("transfer");
				grant = await decide(emit, {
					type: event.type,
					phase: "transfer",
					id: event.id,
					runId: event.runId,
					agent: event.agent,
					...(event.modelRole !== undefined ? { modelRole: event.modelRole } : {}),
					model,
					pinned: true,
					signal: requestSignal ?? event.signal,
				});
				run.model = model;
			})();
			try {
				await transfer;
			} finally {
				transfer = undefined;
			}
		},
		settle(reason = "settled") {
			return (settlement ??= (async () => {
				if (transfer) await Promise.allSettled([transfer]);
				if (grant) await retire(grant, reason);
			})());
		},
	};
	return run;
}
