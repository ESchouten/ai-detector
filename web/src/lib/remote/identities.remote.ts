import { error } from '@sveltejs/kit';
import { command, query } from '$app/server';
import * as v from 'valibot';
import type { BarnMap } from '$lib/barn-map';
import type { CameraSeen } from '$lib/generated/contract.js';
import {
	AGRIGATE_ADDRESS,
	identityInput,
	individualNameInput,
	nameSightingsInput,
	placeInput,
	providerInput,
	providerPlaces,
	readerCamerasInput,
	sightingIdInput,
	type SeenAcross
} from '$lib/individuals';
import { ConfigurationError, followedCameras, withIds } from '$lib/configuration';
import { agrigatePlaces, findAgrigate } from '$lib/server/agrigate';
import { DATA_DIRECTORY } from '$lib/server/application-paths';
import { configuration } from '$lib/server/configuration';
import { identityDetector, presetFile } from '$lib/server/configuration/followed-presets';
import { presetChoices } from '$lib/server/configuration/preset-files';
import { readIdentities } from '$lib/server/configuration/presets';
import { identityAvailable } from '$lib/server/configuration/published-presets';
import { readerCameras } from '$lib/server/configuration/readers';
import { configurationAction } from '$lib/server/configuration/request';
import { individuals } from '$lib/server/individuals';
import { SightingMissingError } from '$lib/server/individuals-folder';
import { folderSize } from '$lib/server/storage';

export const getSighting = query(sightingIdInput, (id) => individuals.sighting(id));

/**
 * Whether individuals are followed, whether a model recognises them, without which one has only
 * the name it was given, and whether the settings say how providers name at places.
 */
export const getIdentitySettings = query(async () => {
	const { individuals } = await configuration.read();
	return {
		followed: !!individuals,
		recognised: !!individuals?.model,
		places: !!individuals?.places
	};
});

/**
 * The identity presets to choose from, each with its modes and whether it brings the detector
 * that follows the individuals, the one that is followed, and the cameras with those that
 * detector watches.
 */
export const getIdentityPresets = query(async () => {
	const config = await configuration.read();
	const preset = config.individuals?.preset;
	const following = identityDetector(config);
	const state = {
		on: !!preset,
		cameras: withIds(config.cameras),
		watched: following ? config.detectors[following].cameras : {},
		autoUpdate: preset?.auto_update !== false
	};
	try {
		const identities = await readIdentities();
		const presets = presetChoices(identities).map((choice) => ({
			...choice,
			cameras: !!identities.find(({ id }) => id === choice.id)?.detector
		}));
		const known = preset && identities.some(({ id }) => id === presetFile(preset));
		const followed = known ? { id: preset.id, mode: preset.mode ?? '' } : undefined;
		return { ...state, presets, followed, warning: '' };
	} catch (cause) {
		// An invalid file must not keep a person from turning identities off.
		if (!(cause instanceof ConfigurationError)) throw cause;
		return { ...state, presets: [], followed: undefined, warning: cause.message };
	}
});

/** Whether the models can be had now: one that cannot be fetched would stop monitoring. */
async function requireModels(preset: Parameters<typeof identityAvailable>[0]): Promise<void> {
	if (!(await identityAvailable(preset, AbortSignal.timeout(10_000), DATA_DIRECTORY)))
		throw new ConfigurationError(
			'The models of this preset cannot be downloaded now. Try again later.'
		);
}

/**
 * Turn identities on as the preset with this ID sets them in this mode, or off with `null`.
 * `watched` are the cameras its detector follows individuals on; without them it stays on the
 * ones it has. Without `autoUpdate` they do not take the preset's newer settings.
 */
export const saveIdentity = command(identityInput, (input) =>
	configurationAction(async () => {
		const { id, mode } = input;
		if (id === null) return configuration.saveIdentity(null, input);
		const file = presetFile({ id, mode });
		const preset = (await readIdentities()).find((item) => item.id === file);
		if (!preset)
			throw new ConfigurationError('This preset is no longer available. Choose another preset.');
		await requireModels(preset);
		await configuration.saveIdentity(preset, input);
	})
);

export const getIdentityOverview = query(() => individuals.overview());

/** The names given so far, to choose from while typing one. */
export const getIdentityNames = query(() => individuals.nameList());

/** After this long without an update, what the detector wrote last does not say who is there now. */
const STALE_MS = 120_000;

/** Who is on each camera now, where each was last seen, and which names to look at. */
export const getSeenAcross = query(async (): Promise<SeenAcross> => {
	const [config, seen] = await Promise.all([configuration.read(), individuals.seen()]);
	const followed = followedCameras(config);
	const now = (camera: CameraSeen | undefined) =>
		camera && Date.now() - Date.parse(camera.updated) <= STALE_MS ? camera : undefined;
	return {
		threshold: seen.threshold,
		gray: seen.gray,
		cameras: withIds(config.cameras)
			.filter(({ id }) => followed.has(id))
			.map(({ id, name }) => {
				const { names = [], unnamed = 0 } = now(seen.cameras[id]) ?? {};
				return { id, name, names, unnamed };
			}),
		last: Object.fromEntries(
			Object.entries(seen.last).map(([name, last]) => [
				name,
				{ camera: config.cameras[last.camera]?.name ?? 'Camera', seen: last.seen }
			])
		),
		suspects: await individuals.suspects(seen.suspects)
	};
});

/** The floors that two or more cameras share, for the live page to show who is where on them. */
export const getBarnMaps = query(async (): Promise<BarnMap[]> => {
	const [config, maps, found] = await Promise.all([
		configuration.read(),
		individuals.maps(),
		individuals.exits()
	]);
	const places = providerPlaces([], config.cameras, found, {});
	return maps
		.map(({ cameras, ...map }) => ({
			...map,
			cameras: withIds(config.cameras).flatMap(({ id, name }) => {
				const view = cameras[id];
				const exits = places.flatMap(({ name, cameras: on }) =>
					on[id]?.exit ? [{ name, at: on[id].exit }] : []
				);
				return view ? [{ id, name, view, exits }] : [];
			})
		}))
		.filter(({ cameras }) => cameras.length > 1);
});

/** How many pictures an export of the named identities holds. */
export const getIdentityExportCount = query(async () =>
	(await individuals.named()).reduce((count, sighting) => count + sighting.crops, 0)
);

/** Disk space and sighting counts in the individuals folder, or null before it exists. */
export const getIdentityStorage = query(async () => {
	const [bytes, counts] = await Promise.all([
		folderSize(individuals.directory),
		individuals.sightingCounts()
	]);
	return bytes === null ? null : { bytes, ...counts };
});

/** Gives sightings one name, which also renames an individual or merges it with another. */
export const nameSightings = command(nameSightingsInput, async ({ sightings, name, confirmed }) => {
	try {
		await individuals.name(sightings, name, confirmed);
	} catch (failure) {
		if (failure instanceof SightingMissingError) error(400, failure.message);
		throw failure;
	}
});

/** Takes the names off sightings. */
export const unnameSightings = command(v.array(sightingIdInput), (sightings) =>
	individuals.unname(sightings)
);

/** Deletes a named identity with its pictures, or all of them with `null`. */
export const removeIdentity = command(v.nullable(individualNameInput), (name) =>
	individuals.remove(name)
);

/** The identity provider as it is set, with its places and how each goes on the cameras. */
export const getIdentityProvider = query(async () => {
	const { cameras, providers } = await configuration.read();
	const agrigate = providers?.agrigate;
	if (!agrigate) return null;
	const [known, found, tallies] = await Promise.all([
		agrigatePlaces(agrigate),
		individuals.exits(),
		individuals.tallies()
	]);
	const answers = Array.isArray(known);
	return {
		url: agrigate.url ?? AGRIGATE_ADDRESS,
		token: agrigate.token ?? '',
		problem: answers ? null : known,
		places: providerPlaces(answers ? known : [], cameras, found, tallies)
	};
});

/** Agrigate's farm services on this computer and its network, to choose one from. */
export const findIdentityProviders = command(() => findAgrigate());

export const saveIdentityProvider = command(providerInput, (input) =>
	configurationAction(() => configuration.saveIdentityProvider(input))
);

export const savePlace = command(placeInput, (input) =>
	configurationAction(async () => {
		// Starting or restarting automatic finding drops anything the detector kept for that pair.
		if (input.exit === 'auto') await individuals.forgetExit(input.camera, input.place);
		await configuration.savePlace(input);
	})
);

/** The cameras whose pictures the readers read, or null when the identity settings have no reader. */
export const getReaderCameras = query(async () => readerCameras(await configuration.read()));

/** The readers read these cameras and no other, and none turns reading off. */
export const saveReaderCameras = command(readerCamerasInput, (cameras) =>
	configurationAction(async () => {
		const { individuals } = await configuration.read();
		if (cameras.length && individuals) await requireModels({ individuals });
		await configuration.saveReaderCameras(cameras);
	})
);
