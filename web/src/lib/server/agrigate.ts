import { AGRIGATE_ADDRESS, type KnownProviderPlace, type ProviderProblem } from '../individuals.ts';

/** A place as Agrigate tells of it (https://github.com/ESchouten/agrigate, docs/farm/API.md). */
interface Place {
	name: string;
	kind: string;
	driver?: string;
	connected?: boolean;
	animal?: { number?: string; since?: number } | null;
}

/**
 * The places Agrigate's farm service knows, such as milking robots and feeding stations, each
 * with who it identified last, or why it does not say.
 */
export async function agrigatePlaces(settings: {
	url?: string;
	token?: string | null;
}): Promise<KnownProviderPlace[] | ProviderProblem> {
	const address = (settings.url ?? AGRIGATE_ADDRESS).replace(/\/+$/, '');
	try {
		const response = await fetch(`${address}/api/identity/places`, {
			headers: settings.token ? { Authorization: `Bearer ${settings.token}` } : {},
			signal: AbortSignal.timeout(3000)
		});
		if (response.status === 401) return 'token';
		const answer = (await response.json()) as { places: Place[] };
		return answer.places.map(({ name, kind, driver, connected, animal }) => ({
			name,
			kind,
			driver: driver ?? null,
			connected: connected ?? true,
			last: animal?.number && animal.since ? { name: animal.number, at: animal.since } : null
		}));
	} catch {
		return 'unreachable';
	}
}

/** An animal of the herd: her number, which places name her by, and the number on her tag. */
export interface HerdAnimal {
	number: string;
	tag: string;
}

/**
 * The tag number of an animal as a reader reads it: her work number, or else the four characters
 * before the check digit of her life number, as on a Dutch ear tag (NL 67312 2467 5).
 */
function tagNumber(lifeNumber: string, workNumber: string): string {
	if (workNumber) return workNumber;
	const characters = lifeNumber.replace(/[^0-9a-z]/gi, '');
	return characters.length > 4 ? characters.slice(-5, -1) : '';
}

/** The animals Agrigate's farm service knows, by number, or why it does not say. */
export async function agrigateHerd(settings: {
	url?: string;
	token?: string | null;
}): Promise<HerdAnimal[] | ProviderProblem> {
	const address = (settings.url ?? AGRIGATE_ADDRESS).replace(/\/+$/, '');
	try {
		const response = await fetch(`${address}/api/cow/animals`, {
			headers: settings.token ? { Authorization: `Bearer ${settings.token}` } : {},
			signal: AbortSignal.timeout(3000)
		});
		if (response.status === 401) return 'token';
		const answer = (await response.json()) as {
			animals: { number?: string | null; lifeNumber?: string | null; workNumber?: string | null }[];
		};
		return answer.animals
			.flatMap(({ number, lifeNumber, workNumber }) => {
				const own = String(number ?? '').trim();
				if (!own) return [];
				return [{ number: own, tag: tagNumber(lifeNumber ?? '', (workNumber ?? '').trim()) }];
			})
			.sort((a, b) => a.number.localeCompare(b.number, undefined, { numeric: true }));
	} catch {
		return 'unreachable';
	}
}
