import type { Given, KnownIndividual, NumbersFile } from '../generated/contract.ts';

/** How many characters at the end of a long number tell it from the others, as for the detector. */
const ENDING_MIN = 4;

/** The number that it carries for life. */
const life = ({ long_numbers }: KnownIndividual) => long_numbers[0] ?? '';

/** The one value there is, if they are all the same. */
function only(values: Iterable<string>): string | undefined {
	const [first, second] = new Set(values);
	return second === undefined ? first : undefined;
}

/** Those with a number for life and a name that nobody else has. */
function toldApart(individuals: KnownIndividual[]): KnownIndividual[] {
	const names = Map.groupBy(individuals, ({ name }) => name);
	const lives = Map.groupBy(individuals, life);
	return individuals.filter(
		(one) => life(one) && lives.get(life(one))!.length === 1 && names.get(one.name)!.length === 1
	);
}

/** The name of the only one that carries what was read, on itself or as the end of a long number. */
function carrier(read: string, individuals: KnownIndividual[]): string | undefined {
	if (read.length < ENDING_MIN) return undefined;
	const carrying = individuals.filter(
		({ numbers, long_numbers }) =>
			numbers.includes(read) || long_numbers.some((number) => number.endsWith(read))
	);
	return only(carrying.map(({ name }) => name));
}

/** Whom the sightings under a name are of since the numbers changed. */
export interface Renumbering {
	known: NumbersFile['known'];
	/** The name of one whose name of before nobody has now. */
	moved(name: string): string | undefined;
	/** The name, for what was seen before the last look, when someone else has that number now. */
	takenOver(name: string): string | undefined;
}

/**
 * What changed since an outside system was last asked whom it knows; nothing while it knows nobody
 * that can be told apart.
 */
export function renumbering(
	{ checked, known: before }: NumbersFile,
	individuals: KnownIndividual[]
): Renumbering | null {
	const each = toldApart(individuals);
	if (!each.length) return null;
	const now = new Set(individuals.map(({ name }) => name));
	const known = { ...before };
	/** The names that were someone's until now, those someone had once, and those taken over. */
	const left = new Map<string, string>();
	const had: [string, string][] = [];
	const taken = new Set<string>();
	for (const one of each) {
		const names = before[life(one)] ?? [];
		const last = names.at(-1);
		if (last !== undefined && last !== one.name) {
			left.set(last, one.name);
			if (!names.includes(one.name)) taken.add(one.name);
		}
		known[life(one)] = [...names.filter((name) => name !== one.name), one.name];
		had.push(...names.map((name): [string, string] => [name, one.name]));
	}
	return {
		known,
		moved: (name) => {
			if (now.has(name)) return undefined;
			const once = had.filter(([old]) => old === name).map(([, since]) => since);
			return left.get(name) ?? only(once) ?? carrier(name, individuals);
		},
		takenOver: (name) => {
			if (!now.has(name) || !checked) return undefined;
			return left.get(name) ?? (taken.has(name) ? `${name} (${checked.slice(0, 10)})` : undefined);
		}
	};
}

/** Puts the names that the sightings have since then in the place of those they were given. */
export function renumber(
	{ renumbered }: NumbersFile,
	own: Record<string, string>,
	provided: Record<string, Given>
): void {
	for (const [id, { was, now }] of Object.entries(renumbered)) {
		if (own[id] === was) own[id] = now;
		if (provided[id]?.name === was) provided[id].name = now;
	}
}
