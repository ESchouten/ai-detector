import type { KnownIndividual, PlaceEvent } from '../../generated/contract.ts';
import type { Fact } from '../../facts.ts';
import type { ProviderConnection, ProviderPlace, ProviderProblem } from '../../individuals.ts';

/** A place as its system tells of it. */
export type KnownPlace = Omit<ProviderPlace, 'cameras'>;

/**
 * A system outside this application that knows individuals, such as that of a farm's milking
 * robots. Each is a plug-in, which knows how that system is asked and what its answers mean; the
 * rest of the application and the detector know only this. Whatever is asked rejects with
 * `Unanswered` when the system gives no answer that is understood.
 */
export interface Provider {
	/** What people call the system. */
	readonly name: string;
	/** The kind of individuals it knows, by its ID in the settings. */
	readonly kind: string;
	/** The places where it knows who is there, each with who it identified last. */
	places(): Promise<KnownPlace[]>;
	/** The systems it reads itself to know individuals and who is where, and how each goes. */
	connections(): Promise<ProviderConnection[]>;
	/**
	 * What happened at its places since it was last asked, oldest first; at first all that it still
	 * knows. It may wait for something to happen.
	 */
	happened(signal: AbortSignal): Promise<PlaceEvent[]>;
	/**
	 * Everyone it knows, with what each can be recognised by on itself and what alerts can tell of
	 * it, in the language to write in now.
	 */
	individuals(signal: AbortSignal): Promise<KnownIndividual[]>;
	/** What it knows of the one with this name, in the language to write in now, in order. */
	facts(name: string): Promise<Fact[]>;
}

/** Why a system gave no answer. Its message goes into the log, so it quotes no address or token. */
export class Unanswered extends Error {
	readonly problem: ProviderProblem;

	constructor(message: string, problem: ProviderProblem = 'unreachable') {
		super(message);
		this.problem = problem;
	}
}
