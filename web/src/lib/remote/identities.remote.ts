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
import { ConfigurationError, followedSources } from '$lib/configuration';
import { agrigatePlaces, findAgrigate } from '$lib/server/agrigate';
import { DATA_DIRECTORY } from '$lib/server/application-paths';
import { configuration } from '$lib/server/configuration';
import { sourceKey } from '$lib/server/source-key';
import { identityDetector, type Watched } from '$lib/server/configuration/followed-presets';
import { presetChoices, presetFile } from '$lib/server/configuration/preset-files';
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
	const { individuals } = (await configuration.read()).config;
	return {
		followed: !!individuals,
		recognised: !!individuals?.model,
		places: !!individuals?.providers?.departure && !!individuals.providers.finding
	};
});

/**
 * The identity presets to choose from, each with its modes and whether it brings the detector
 * that follows the individuals, the one that is followed, and the cameras with those that
 * detector watches.
 */
export const getIdentityPresets = query(async () => {
	const document = await configuration.read();
	const { app, config } = document;
	const detection = config.detectors[identityDetector(document)]?.detection;
	const state = {
		on: !!app.identity,
		cameras: app.streams.map(({ id, label, source }) => ({ id, source, label: label ?? 'Camera' })),
		source: detection?.source ?? [],
		areas: detection?.areas,
		autoUpdate: app.identity?.autoUpdate !== false
	};
	try {
		const identities = await readIdentities();
		const presets = presetChoices(identities).map((choice) => ({
			...choice,
			cameras: !!identities.find(({ id }) => id === choice.id)?.detector
		}));
		const followed = presets
			.flatMap(({ id, modes = [] }) =>
				['', ...modes.map((mode) => mode.id)].map((mode) => ({ id, mode }))
			)
			.find(({ id, mode }) => presetFile(id, mode) === app.identity?.preset);
		return { ...state, presets, followed, warning: '' };
	} catch (cause) {
		// An invalid file must not keep a person from turning identities off.
		if (!(cause instanceof ConfigurationError)) throw cause;
		return { ...state, presets: [], followed: undefined, warning: cause.message };
	}
});

/**
 * Turn identities on as the preset with this ID sets them in this mode, or off with `null`.
 * `watched` are the cameras its detector follows individuals on; without them it stays on the
 * ones it has. Without `autoUpdate` they do not take the preset's newer settings.
 */
export const saveIdentity = command(identityInput, ({ id, mode, watched, autoUpdate }) =>
	configurationAction(async () => {
		const file = id === null ? null : presetFile(id, mode);
		const preset = file === null ? null : (await readIdentities()).find((item) => item.id === file);
		if (preset === undefined)
			throw new ConfigurationError('This preset is no longer available. Choose another preset.');
		if (preset && !(await identityAvailable(preset, AbortSignal.timeout(10_000), DATA_DIRECTORY)))
			throw new ConfigurationError(
				'The models of this preset cannot be downloaded now. Try again later.'
			);
		await configuration.saveIdentity(preset, watched as Watched | undefined, autoUpdate);
	})
);

export const getIdentityOverview = query(() => individuals.overview());

/** The names given so far, to choose from while typing one. */
export const getIdentityNames = query(() => individuals.nameList());

/** After this long without an update, what the detector wrote last does not say who is there now. */
const STALE_MS = 120_000;

/** Who is on each camera now, where each was last seen, and which names to look at. */
export const getSeenAcross = query(async (): Promise<SeenAcross> => {
	const [{ app, config }, seen] = await Promise.all([configuration.read(), individuals.seen()]);
	const followed = followedSources(config);
	const cameras = app.streams.map(({ id, source, label = 'Camera' }) => ({
		id,
		label,
		followed: followed.includes(source),
		key: sourceKey(source, DATA_DIRECTORY).slice(0, 12)
	}));
	const now = (camera: CameraSeen | undefined) =>
		camera && Date.now() - Date.parse(camera.updated) <= STALE_MS ? camera : undefined;
	return {
		threshold: seen.threshold,
		gray: seen.gray,
		cameras: cameras
			.filter((camera) => camera.followed)
			.map(({ id, label, key }) => {
				const { names = [], unnamed = 0 } = now(seen.cameras[key]) ?? {};
				return { id, label, names, unnamed };
			}),
		last: Object.fromEntries(
			Object.entries(seen.last).map(([name, last]) => [
				name,
				{
					label: cameras.find(({ key }) => key === last.camera)?.label ?? 'Camera',
					seen: last.seen
				}
			])
		),
		suspects: await individuals.suspects(seen.suspects)
	};
});

/** The floors that two or more cameras share, for the live page to show who is where on them. */
export const getBarnMaps = query(async (): Promise<BarnMap[]> => {
	const [{ app, config }, maps, found] = await Promise.all([
		configuration.read(),
		individuals.maps(),
		individuals.exits()
	]);
	const marked = config.individuals?.providers?.agrigate?.exits ?? {};
	const places = providerPlaces([], app.streams, marked, found, {});
	return maps
		.map(({ cameras, ...map }) => ({
			...map,
			cameras: app.streams.flatMap(({ id, source, label = 'Camera' }) => {
				const view = cameras[sourceKey(source, DATA_DIRECTORY)];
				const exits = places.flatMap(({ name, cameras: on }) =>
					on[id]?.exit ? [{ name, at: on[id].exit }] : []
				);
				return view ? [{ id, label, view, exits }] : [];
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
	const { app, config } = await configuration.read();
	const agrigate = config.individuals?.providers?.agrigate;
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
		places: providerPlaces(answers ? known : [], app.streams, agrigate.exits ?? {}, found, tallies)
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
		if (input.exit === 'auto') {
			const { app } = await configuration.read();
			const source = app.streams.find((stream) => stream.id === input.camera)?.source;
			if (source) await individuals.forgetExit(source, input.place);
		}
		await configuration.savePlace(input);
	})
);

/**
 * The cameras whose pictures the readers read, by their IDs, or null when the identity settings
 * have no reader.
 */
export const getReaderCameras = query(async () => {
	const document = await configuration.read();
	const sources = readerCameras(document);
	return (
		sources &&
		document.app.streams.filter(({ source }) => sources.includes(source)).map(({ id }) => id)
	);
});

/**
 * The readers read these cameras and no other, and none turns reading off. Reading is turned on
 * only while the readers' models can be had: a model that cannot be fetched would stop monitoring.
 */
export const saveReaderCameras = command(readerCamerasInput, (cameras) =>
	configurationAction(async () => {
		const { individuals } = (await configuration.read()).config;
		if (
			cameras.length &&
			individuals &&
			!(await identityAvailable({ individuals }, AbortSignal.timeout(10_000), DATA_DIRECTORY))
		)
			throw new ConfigurationError(
				'The models of this preset cannot be downloaded now. Try again later.'
			);
		await configuration.saveReaderCameras(cameras);
	})
);
