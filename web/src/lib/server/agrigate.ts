import { AGRIGATE_ADDRESS, type ProviderProblem } from '../individuals.ts';

/**
 * The names of the places Agrigate's farm service knows, such as the milking robots, or why it
 * does not say (https://github.com/ESchouten/agrigate, docs/farm/API.md).
 */
export async function agrigatePlaces(settings: {
	url?: string;
	token?: string | null;
}): Promise<string[] | ProviderProblem> {
	const address = (settings.url ?? AGRIGATE_ADDRESS).replace(/\/+$/, '');
	try {
		const response = await fetch(`${address}/api/identity/places`, {
			headers: settings.token ? { Authorization: `Bearer ${settings.token}` } : {},
			signal: AbortSignal.timeout(3000)
		});
		if (response.status === 401) return 'token';
		const answer = (await response.json()) as { places: { name: string }[] };
		return answer.places.map((place) => place.name);
	} catch {
		return 'unreachable';
	}
}
