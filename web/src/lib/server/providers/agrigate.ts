import * as v from 'valibot';
import type { KnownIndividual, PlaceEvent } from '../../generated/contract.ts';
import type { Fact } from '../../facts.ts';
import { amount, calendarDate, daysAgo } from '../../format.ts';
import type { FoundProvider, ProviderConnection } from '../../individuals.ts';
import { localAddresses, neighbours, open } from '../cameras/discovery.ts';
import { Unanswered, type KnownPlace, type Provider } from './provider.ts';

/** The port Agrigate answers on by default. */
const PORT = 8099;
/** How many seconds it may wait for something to happen before it answers. */
const WAIT = 30;

const text = v.nullish(v.pipe(v.string(), v.trim()), '');
const animal = v.object({ number: text, name: text });
const WHAT = {
	identified: 'identified',
	visitStarted: 'visit_started',
	visitEnded: 'visit_ended',
	refused: 'refused'
} as const;

// The answers of its API (https://github.com/ESchouten/agrigate, docs/api.md), as far as they are used.
const Event = v.object({
	time: v.string(),
	kind: v.picklist(Object.keys(WHAT) as (keyof typeof WHAT)[]),
	machine: v.object({ name: v.string() }),
	animal: v.nullish(animal)
});
const Events = v.object({ events: v.array(v.unknown()), last: v.number() });
const Machines = v.object({
	machines: v.array(
		v.object({
			name: v.string(),
			kind: v.string(),
			/** Whether it reads who is there. */
			identifies: v.boolean(),
			online: v.boolean(),
			animal: v.nullish(v.object({ ...animal.entries, since: v.nullish(v.string()) })),
			sources: v.array(v.object({ source: v.string() }))
		})
	)
});

const words = v.fallback(text, '');
const Sources = v.object({
	sources: v.array(
		v.object({
			id: v.string(),
			name: words,
			make: v.string(),
			online: v.boolean(),
			error: words,
			message: words,
			/** What is read from it, such as its animals. */
			reads: v.record(v.string(), v.unknown())
		})
	)
});

const count = v.fallback(v.nullish(v.number()), null);
const Animal = v.object({
	number: text,
	name: words,
	group: words,
	lactation: count,
	calvingDate: words,
	daysInMilk: count,
	production: words,
	reproduction: words,
	pregnantDays: count,
	daysSinceHeat: count,
	daysSinceInsemination: count,
	inseminationsThisLactation: count,
	expectedCalving: words,
	dryOffDate: words,
	birthDate: words,
	workNumber: words,
	lifeNumber: words
});
const Animals = v.object({ animals: v.array(Animal) });
type Cow = v.InferOutput<typeof Animal>;

function fertility(reproduction: string): string {
	switch (reproduction) {
		case 'open':
			return 'Not pregnant';
		case 'inseminated':
			return 'Inseminated';
		case 'pregnant':
			return 'Pregnant';
		case 'doNotBreed':
			return 'Do not inseminate';
		default:
			return '';
	}
}

/** Whether she is dry or young stock, or for how long she gives milk. */
function production({ production, daysInMilk }: Cow): string {
	switch (production) {
		case 'dry':
			return 'Dry';
		case 'young':
			return 'Young stock';
		default: {
			const days = daysInMilk == null ? '' : amount(daysInMilk, 'day');
			return days && /* @wc-include */ `${days} in milk`;
		}
	}
}

/** What an alert can tell of a cow, by the IDs that the `facts` of a detector have. */
function told(cow: Cow): Record<string, string> {
	const { reproduction, pregnantDays, daysSinceInsemination, expectedCalving, lactation } = cow;
	// Since her last calving; an insemination before it says nothing any more.
	const never = cow.inseminationsThisLactation === 0;
	let fertile = fertility(reproduction);
	let inseminated =
		daysSinceInsemination == null || never ? '' : `Inseminated ${daysAgo(daysSinceInsemination)}`;
	if (reproduction === 'open' && never) fertile = 'Not inseminated';
	if (reproduction === 'inseminated' && inseminated) fertile = '';
	if (reproduction === 'pregnant' && pregnantDays != null) {
		const days = amount(pregnantDays, 'day');
		fertile = /* @wc-include */ `${days} pregnant`;
		inseminated = '';
	}
	const facts = {
		production: production(cow),
		fertility: fertile,
		inseminated,
		expected_calving: expectedCalving && `Expected to calve on ${calendarDate(expectedCalving)}`,
		lactation: lactation == null ? '' : `Lactation ${amount(lactation)}`
	};
	return Object.fromEntries(Object.entries(facts).filter(([, fact]) => fact));
}

/** What people call a machine of this kind; nothing for one there is no word for. */
function machine(kind: string): string {
	switch (kind) {
		case 'milkingRobot':
			return 'Milking robot';
		case 'feedingStation':
			return 'Feeding station';
		case 'gate':
			return 'Gate';
		default:
			return '';
	}
}

/**
 * What Agrigate reads a place through, where that is not the machine itself: by the name of the
 * driver, which numbers a second one of the same.
 */
const PROGRAMS: Record<string, string> = {
	t4c: /* @wc-ignore */ 'T4C / Horizon',
	fullsense: 'FULLSENSE'
};

function program(sources: { source: string }[]): string | null {
	const programs = sources.map(({ source }) => PROGRAMS[source.replace(/-\d+$/, '')]);
	return programs.length && programs.every(Boolean) ? programs.join(', ') : null;
}

function problem(error: string): ProviderConnection['problem'] {
	switch (error) {
		case '':
			return null;
		case 'loginRejected':
			return 'login';
		case 'unreachable':
			return 'unreachable';
		default:
			return 'unexpected';
	}
}

/** Agrigate, which reads a dairy farm's own systems, such as its milking robots. */
export class Agrigate implements Provider {
	static readonly kind = 'cow';
	readonly name = 'Agrigate';
	readonly kind = Agrigate.kind;
	private readonly url: string;
	private readonly headers: Record<string, string>;
	/** The last event that was heard. */
	private after = 0;

	constructor(settings: { url: string; token?: string | null }) {
		this.url = settings.url.replace(/\/+$/, '');
		this.headers = settings.token
			? { Authorization: /* @wc-ignore */ `Bearer ${settings.token}` }
			: {};
	}

	async places(): Promise<KnownPlace[]> {
		const { machines } = await this.ask('/api/machines', Machines, AbortSignal.timeout(3000));
		return machines
			.filter(({ identifies }) => identifies)
			.map(({ name, kind, online, animal, sources }) => ({
				name,
				kind: machine(kind),
				program: program(sources),
				connected: online,
				last:
					animal?.number && animal.since
						? { name: animal.number, at: Date.parse(animal.since) }
						: null
			}));
	}

	async connections(): Promise<ProviderConnection[]> {
		const { sources } = await this.ask('/api/sources', Sources, AbortSignal.timeout(3000));
		return (
			sources
				// The others, such as a manure robot, tell nothing that is used here.
				.filter(({ reads }) => 'animals' in reads || 'presence' in reads)
				.map(({ id, name, make, online, error, message }) => ({
					id,
					name: name || make,
					online,
					problem: problem(error),
					said: message
				}))
		);
	}

	async happened(signal: AbortSignal): Promise<PlaceEvent[]> {
		const { events, last } = await this.ask(
			`/api/events?after=${this.after}&wait=${WAIT}`,
			Events,
			AbortSignal.any([signal, AbortSignal.timeout((WAIT + 10) * 1000)])
		);
		this.after = last;
		return events.flatMap((event) => {
			// Other things happen too, and new ones may with a newer version.
			const { success, output } = v.safeParse(Event, event);
			if (!success) return [];
			return {
				at: output.time,
				place: output.machine.name,
				what: WHAT[output.kind],
				individual: output.animal?.number || output.animal?.name || null
			};
		});
	}

	/**
	 * The places call an animal by her number. A Dutch ear tag shows large the last four digits of
	 * her life number before the check digit; what a farm prints itself is her work number.
	 */
	async individuals(signal: AbortSignal): Promise<KnownIndividual[]> {
		const { animals } = await this.ask(
			'/api/animals',
			Animals,
			AbortSignal.any([signal, AbortSignal.timeout(10_000)])
		);
		return animals
			.filter(({ number }) => number)
			.map((cow) => ({
				name: cow.number,
				numbers: cow.workNumber ? [cow.workNumber] : [],
				long_numbers: cow.lifeNumber
					? [cow.lifeNumber.replace(/[^\p{L}\p{N}]/gu, '').slice(0, -1)]
					: [],
				facts: told(cow)
			}));
	}

	async facts(name: string): Promise<Fact[]> {
		const cow = await this.ask(
			`/api/animals/${encodeURIComponent(name)}`,
			Animal,
			AbortSignal.timeout(3000)
		);
		// It also answers with the one whose transponder has this number.
		if (cow.number !== name) return [];
		const facts: (Omit<Fact, 'value'> & Partial<Record<'value', Fact['value'] | null>>)[] = [
			{ name: 'Name', type: 'text', value: cow.name },
			{ name: 'Group', type: 'text', value: cow.group },
			{ name: 'Lactation number', type: 'number', value: cow.lactation },
			{ name: 'Last calving', type: 'date', value: cow.calvingDate },
			{ name: 'Since calving', type: 'days', value: cow.daysInMilk },
			{ name: 'Fertility', type: 'text', value: fertility(cow.reproduction) },
			{ name: 'Since last heat', type: 'days', value: cow.daysSinceHeat },
			{ name: 'Since last insemination', type: 'days', value: cow.daysSinceInsemination },
			{
				name: 'Inseminations this lactation',
				type: 'number',
				value: cow.inseminationsThisLactation
			},
			{ name: 'Expected to calve', type: 'date', value: cow.expectedCalving },
			{ name: 'Dry off', type: 'date', value: cow.dryOffDate },
			{ name: 'Born', type: 'date', value: cow.birthDate },
			{ name: 'Life number', type: 'text', value: cow.lifeNumber }
		];
		return facts.filter((fact): fact is Fact => fact.value !== '' && fact.value != null);
	}

	private async ask<T extends v.GenericSchema>(
		what: string,
		answer: T,
		signal: AbortSignal
	): Promise<v.InferOutput<T>> {
		let response: Response;
		let body: unknown;
		try {
			response = await fetch(this.url + what, { headers: this.headers, signal });
			body = response.ok ? await response.json() : await response.body?.cancel();
		} catch (error) {
			// The error's own message can hold the address.
			throw new Unanswered(error instanceof SyntaxError ? 'not understood' : 'no answer');
		}
		// It does not listen for a minute after a few wrong tokens.
		if (response.status === 401 || response.status === 429)
			throw new Unanswered('it refuses the token', 'token');
		const { success, output } = v.safeParse(answer, body);
		if (!response.ok || !success) throw new Unanswered(`status ${response.status}`);
		return output;
	}
}

/**
 * Agrigate on this computer and on the others of its network, asked on the port it answers on by
 * default, as cameras are asked when they do not announce themselves.
 */
export async function findAgrigate(hosts = hostsToAsk(), ports = [PORT]): Promise<FoundProvider[]> {
	const found = await Promise.all(
		hosts.flatMap((host) =>
			ports.map(async (port) => ((await open(host, port)) ? recognised(host, port) : undefined))
		)
	);
	return found.filter((service) => service !== undefined);
}

/** This computer, then every other address of its networks once: two connections can share one. */
export function hostsToAsk(): string[] {
	const own = localAddresses().map(({ address }) => address);
	const others = new Set(own.flatMap(neighbours));
	return ['localhost', ...[...others].filter((host) => !own.includes(host))];
}

/** It says who it is, or refuses in words of its own when it asks for a token. */
async function recognised(host: string, port: number): Promise<FoundProvider | undefined> {
	const url = `http://${host}:${port}`;
	try {
		const response = await fetch(`${url}/api`, { signal: AbortSignal.timeout(2000) });
		const said = (await response.json().catch(() => ({}))) as { service?: string; error?: string };
		const refused = response.status === 401;
		if (said.service === 'agrigate' || (refused && said.error === 'unauthorized'))
			return { url, token: refused };
	} catch {
		// Something else on that port, or nothing that answers in time.
	}
}
