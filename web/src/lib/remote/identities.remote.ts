import { error } from '@sveltejs/kit';
import { command, query } from '$app/server';
import * as v from 'valibot';
import {
	AGRIGATE_ADDRESS,
	individualNameInput,
	placeInput,
	providerInput,
	sightingIdInput,
	type ProviderPlace
} from '$lib/individuals';
import { agrigatePlaces } from '$lib/server/agrigate';
import { configuration } from '$lib/server/configuration';
import { configurationAction } from '$lib/server/configuration/request';
import { individuals } from '$lib/server/individuals';
import { SightingMissingError } from '$lib/server/individuals-folder';

export const getSighting = query(sightingIdInput, (id) => individuals.sighting(id));

/** Whether individuals are followed, so the Recordings page lists them beside its categories. */
export const getIdentitiesFollowed = query(
	async () => !!(await configuration.read()).config.individuals
);

export const getNamedIdentities = query(async () => (await individuals.overview()).named);

/** How many pictures an export of the named identities holds. */
export const getIdentityExportCount = query(async () =>
	(await individuals.named()).reduce((count, sighting) => count + sighting.crops, 0)
);

/** Names the sighting a live box shows, as naming it on the Identities page does. */
export const nameSighting = command(
	v.object({ sighting: sightingIdInput, name: individualNameInput, confirmed: v.boolean() }),
	async ({ sighting, name, confirmed }) => {
		try {
			await individuals.name([sighting], name, confirmed);
		} catch (failure) {
			if (failure instanceof SightingMissingError) error(400, failure.message);
			throw failure;
		}
	}
);

/** The identity provider as it is set, with its places and where each is marked on a camera. */
export const getIdentityProvider = query(async () => {
	const { app, config } = await configuration.read();
	const agrigate = config.individuals?.providers?.agrigate;
	if (!agrigate) return null;
	const known = await agrigatePlaces(agrigate);
	const places = new Map<string, ProviderPlace>();
	const place = (name: string) =>
		places.get(name) ?? places.set(name, { name, kind: null, areas: {} }).get(name)!;
	if (Array.isArray(known)) for (const { name, kind } of known) place(name).kind = kind;
	for (const camera of app.streams)
		for (const [name, area] of Object.entries(agrigate.places?.[camera.source] ?? {}))
			place(name).areas[camera.id] = area as [number, number][];
	return {
		url: agrigate.url ?? AGRIGATE_ADDRESS,
		token: agrigate.token ?? '',
		problem: Array.isArray(known) ? null : known,
		places: [...places.values()]
	};
});

export const saveIdentityProvider = command(providerInput, (input) =>
	configurationAction(() => configuration.saveIdentityProvider(input))
);

export const savePlace = command(placeInput, (input) =>
	configurationAction(() => configuration.savePlace(input))
);
