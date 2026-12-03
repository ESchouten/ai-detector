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
import { ConfigurationError } from '$lib/configuration';
import { agrigatePlaces } from '$lib/server/agrigate';
import { configuration } from '$lib/server/configuration';
import { identityDetector } from '$lib/server/configuration/followed-presets';
import { readIdentities } from '$lib/server/configuration/presets';
import { identityAvailable } from '$lib/server/configuration/published-presets';
import { configurationAction } from '$lib/server/configuration/request';
import { individuals } from '$lib/server/individuals';
import { SightingMissingError } from '$lib/server/individuals-folder';

export const getSighting = query(sightingIdInput, (id) => individuals.sighting(id));

/** Whether individuals are followed, so the Recordings page lists them beside its categories. */
export const getIdentitiesFollowed = query(
	async () => !!(await configuration.read()).config.individuals
);

/** Whether a model recognises them; without one an individual has only the name it was given. */
export const getIdentitiesRecognised = query(
	async () => !!(await configuration.read()).config.individuals?.model
);

/**
 * The identity presets to choose from, each with whether it brings the detector that follows the
 * individuals, the one that is followed, and the cameras with whether that detector is on them.
 */
export const getIdentityPresets = query(async () => {
	const document = await configuration.read();
	const { app, config } = document;
	const sources = config.detectors[identityDetector(document)]?.detection.source ?? [];
	const state = {
		followed: app.identity?.preset,
		cameras: app.streams.map(({ id, label, source }) => ({
			id,
			label: label ?? 'Camera',
			followed: sources.includes(source)
		}))
	};
	try {
		const presets = (await readIdentities()).map(({ id, name, detector }) => ({
			id,
			name,
			cameras: !!detector
		}));
		return { ...state, presets, warning: '' };
	} catch (cause) {
		// An invalid file must not keep a person from turning identities off.
		if (!(cause instanceof ConfigurationError)) throw cause;
		return { ...state, presets: [], warning: cause.message };
	}
});

/**
 * Turn identities on as the preset with this ID sets them, or off with `null`. `cameras` are the
 * cameras its detector follows individuals on; without them it stays on the ones it has.
 */
export const saveIdentity = command(
	v.object({ id: v.nullable(v.string()), cameras: v.optional(v.array(v.string())) }),
	({ id, cameras }) =>
		configurationAction(async () => {
			const preset = id === null ? null : (await readIdentities()).find((item) => item.id === id);
			if (preset === undefined)
				throw new ConfigurationError('This identity is no longer there. Reload the page.');
			if (preset && !(await identityAvailable(preset, AbortSignal.timeout(10_000))))
				throw new ConfigurationError(
					'The models of this identity cannot be downloaded now. Try again later.'
				);
			await configuration.saveIdentity(preset, cameras);
		})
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
		places.get(name) ??
		places.set(name, { name, kind: null, connected: false, last: null, areas: {} }).get(name)!;
	if (Array.isArray(known)) for (const told of known) Object.assign(place(told.name), told);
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
