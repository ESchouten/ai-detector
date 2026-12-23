import type { Contract } from '../../generated/contract.js';
import type { Config } from '../../schema.ts';
import { Agrigate } from './agrigate.ts';
import type { Provider } from './provider.ts';

export type ProviderId = Contract['happened']['provider'];

/** Every system that can be connected, by its ID in the settings. */
const PLUGINS = {
	agrigate: Agrigate
} satisfies {
	[Id in ProviderId]: new (settings: NonNullable<NonNullable<Config['providers']>[Id]>) => Provider;
};

/** The systems that are connected. */
export function connected(config: Pick<Config, 'providers'>): [ProviderId, Provider][] {
	return (Object.keys(PLUGINS) as ProviderId[]).flatMap((id) => {
		const settings = config.providers?.[id];
		return settings ? [[id, new PLUGINS[id](settings)]] : [];
	});
}
