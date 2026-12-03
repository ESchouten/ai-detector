import { AGRIGATE_ADDRESS, type ProviderProblem } from '../individuals.ts';

/**
 * The places Agrigate's farm service knows, such as milking robots and feeding stations, or why
 * it does not say (https://github.com/ESchouten/agrigate, docs/farm/API.md).
 */
export async function agrigatePlaces(settings: {
	url?: string;
	token?: string | null;
}): Promise<{ name: string; kind: string }[] | ProviderProblem> {
	const address = (settings.url ?? AGRIGATE_ADDRESS).replace(/\/+$/, '');
	try {
		const response = await fetch(`${address}/api/identity/places`, {
			headers: settings.token ? { Authorization: `Bearer ${settings.token}` } : {},
			signal: AbortSignal.timeout(3000)
		});
		if (response.status === 401) return 'token';
		const answer = (await response.json()) as { places: { name: string; kind: string }[] };
		return answer.places.map(({ name, kind }) => ({ name, kind }));
	} catch {
		return 'unreachable';
	}
}
