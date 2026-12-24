import type { ProviderConnection, ProviderNotice, ProviderProblem } from '../../individuals.ts';
import type { Config } from '../../schema.ts';
import { connected } from './index.ts';
import { Unanswered, type Provider } from './provider.ts';

/** How often the systems are asked, in milliseconds. */
const EVERY = 60_000;
/** How many times in a row one has to be away before people are told: for five minutes. */
const NOTICED = 6;

interface Outage {
	provider: Provider;
	/** The system the provider cannot reach; none when it is the provider that gives no answer. */
	connection?: ProviderConnection;
	problem: ProviderProblem | ProviderConnection['problem'];
	times: number;
}

/**
 * Notes when a connected system, or one that it reads itself, goes away, as after its password was
 * changed. Names then stop coming without anything else going wrong.
 */
export class ProviderWatch {
	private outages: Outage[] = [];
	private systems = '';
	private askedAt = 0;

	/** Asks once a minute, and starts anew when the settings of the systems changed. */
	async look(
		config: Pick<Config, 'providers' | 'individuals'>,
		now: number = Date.now()
	): Promise<void> {
		// Of a kind that is not followed, nobody misses the names.
		const providers = connected(config)
			.map(([, provider]) => provider)
			.filter(({ kind }) => config.individuals[kind]);
		// With each its address and token.
		const systems = JSON.stringify(providers);
		if (systems !== this.systems) this.outages = [];
		else if (now - this.askedAt < EVERY) return;
		this.systems = systems;
		this.askedAt = now;
		const away = (await Promise.all(providers.map(awayAt))).flat();
		if (systems !== this.systems) return;
		this.outages = away.map((outage) => {
			const before = this.outages.find((other) => key(other) === key(outage));
			return { ...outage, times: (before?.times ?? 0) + 1 };
		});
	}

	/** In the language to write in now, one for each thing there is to do. */
	notices(): ProviderNotice[] {
		const noticed = this.outages.filter(({ times }) => times >= NOTICED);
		const alike = Map.groupBy(noticed, ({ provider, problem }) => `${provider.name} ${problem}`);
		return [...alike.values()].map(wording);
	}
}

function key({ provider, connection }: Outage): string {
	return JSON.stringify([provider.name, connection?.id]);
}

async function awayAt(provider: Provider): Promise<Outage[]> {
	try {
		return (await provider.connections())
			.filter(({ online, problem }) => !online && problem)
			.map((connection) => ({ provider, connection, problem: connection.problem, times: 0 }));
	} catch (failure) {
		if (failure instanceof Unanswered) return [{ provider, problem: failure.problem, times: 0 }];
		throw failure;
	}
}

function wording(outages: Outage[]): ProviderNotice {
	const [{ provider, problem }] = outages;
	const { name, kind } = provider;
	const systems = new Set(outages.flatMap(({ connection }) => connection?.name ?? []));
	const missing = 'Names and data may be missing or out of date.';
	if (systems.size)
		return {
			kind,
			title: `${name} cannot connect to ${[...systems].join(', ')}`,
			detail: problem === 'login' ? `The login is not accepted. Change it in ${name}.` : missing
		};
	return {
		kind,
		title: problem === 'token' ? `${name} does not accept the token` : `${name} does not answer`,
		detail: missing
	};
}
