import { AGRIGATE_ADDRESS, type ProviderPlace, type ProviderProblem } from '../individuals.ts';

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
}): Promise<
	| Omit<ProviderPlace, 'areas' | 'exits' | 'ignored' | 'found' | 'finding' | 'named'>[]
	| ProviderProblem
> {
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
