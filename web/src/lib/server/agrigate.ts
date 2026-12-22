import {
	AGRIGATE_ADDRESS,
	type FoundProvider,
	type ProviderPlace,
	type ProviderProblem
} from '../individuals.ts';
import { localAddresses, neighbours, open } from './cameras/discovery.ts';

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
}): Promise<Omit<ProviderPlace, 'cameras'>[] | ProviderProblem> {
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

/**
 * Agrigate's farm services on this computer and on the others of its network, asked on the port
 * Agrigate answers on by default, as cameras are asked when they do not announce themselves.
 */
export async function findAgrigate(
	hosts = hostsToAsk(),
	port = Number(new URL(AGRIGATE_ADDRESS).port)
): Promise<FoundProvider[]> {
	const found = await Promise.all(
		hosts.map(async (host) => ((await open(host, port)) ? farmService(host, port) : undefined))
	);
	return found.filter((service) => service !== undefined);
}

/** This computer, then every other address of its networks once: two connections can share one. */
export function hostsToAsk(): string[] {
	const own = localAddresses().map(({ address }) => address);
	const others = new Set(own.flatMap(neighbours));
	return ['localhost', ...[...others].filter((host) => !own.includes(host))];
}

/** A farm service tells itself by its server name, also when it refuses to answer more. */
async function farmService(host: string, port: number): Promise<FoundProvider | undefined> {
	const url = `http://${host}:${port}`;
	try {
		const response = await fetch(`${url}/api/status`, { signal: AbortSignal.timeout(2000) });
		await response.body?.cancel();
		if (response.headers.get('server')?.startsWith('agrigate-farm'))
			return { url, token: response.status === 401 };
	} catch {
		// Something else on that port, or nothing that answers in time.
	}
}
