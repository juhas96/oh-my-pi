import { logger } from "@oh-my-pi/pi-utils";
import { formatModelString } from "../config/model-resolver";
import type { ExtensionRunner } from "../extensibility/extensions/runner";
import type { AgentSession } from "../session/agent-session";
import { acquireSubagentAdmission, type EmitSubagentAdmission, type SubagentAdmissionRun } from "./subagent-admission";

/** Only the owning session decides admission, including for a child placed on a worker thread. */
export function admissionController(runner: ExtensionRunner | undefined): EmitSubagentAdmission | undefined {
	return runner?.hasHandlers("subagent_admission") ? runner.emitSubagentAdmission.bind(runner) : undefined;
}

/**
 * The executor owns the first assignment (possibly several prompts). Later runs, including
 * workpool batches and IRC wakes, belong to the kept-alive session. Only the main conversation
 * stream changes the worker's model; an advisor or cache warmer is not a new assignment.
 */
export function bindSessionAdmission(
	session: AgentSession,
	emit: EmitSubagentAdmission,
	identity: { id: string; agent: string; modelRole?: string; pinned: boolean },
	launch?: { run: SubagentAdmissionRun | undefined },
): () => void {
	let resumed: Promise<SubagentAdmissionRun | undefined> | undefined;
	let releasing: Promise<void> | undefined;
	let admittedModel = launch?.run?.model;
	const send = session.agent.streamFn;
	session.agent.streamFn = async (model, context, options) => {
		const selector = formatModelString(model);
		const signal = options?.signal;
		let run = launch?.run;
		if (!launch) {
			if (!resumed) {
				if (releasing) await releasing;
				signal?.throwIfAborted();
				resumed = acquireSubagentAdmission(emit, { ...identity, phase: "resume", model: selector }, signal);
				admittedModel = selector;
			}
			run = await resumed;
		}
		// A run may live on a worker thread. Only a change of destination needs to cross back to its owner.
		if (run && admittedModel !== selector) {
			admittedModel = undefined;
			await run.beforeRequest(selector, signal);
			admittedModel = selector;
		}
		signal?.throwIfAborted();
		return send(model, context, options);
	};
	session.subscribeRunState(state => {
		if (state !== "idle" || !resumed) return;
		// Disposal can close the logical run while a decision or a cancelled tool is still unwinding.
		releasing = Promise.allSettled([resumed, session.agent.waitForIdle()]).then(([decision]) => {
			if (decision.status === "fulfilled") return decision.value?.settle();
		});
		resumed = undefined;
		void releasing.catch(error =>
			logger.error("Subagent admission release failed", { id: identity.id, error: String(error) }),
		);
	});
	return () => {
		// The structured launch releases its own grant after result publication and any deferred cleanup.
		launch = undefined;
	};
}
