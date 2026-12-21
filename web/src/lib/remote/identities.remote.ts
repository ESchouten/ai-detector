import { error } from '@sveltejs/kit';
import { command, query } from '$app/server';
import * as v from 'valibot';
import {
	AGRIGATE_ADDRESS,
	buildProviderPlaces,
	identityInput,
	individualNameInput,
	placeInput,
	providerInput,
	readerCamerasInput,
	sharedCameraLabels,
	renameIdentityInput,
	sightingIdInput,
	type SeenAcross
} from '$lib/individuals';
import { ConfigurationError } from '$lib/configuration';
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
import { IdentityProtectedError, SightingMissingError } from '$lib/server/individuals-folder';
import { folderSize } from '$lib/server/storage';

export const getSighting = query(sightingIdInput, (id) => individuals.sighting(id));

/** Whether individuals are followed, so the Recordings page lists them beside its categories. */
export const getIdentitiesFollowed = query(
	async () => !!(await configuration.read()).config.individuals
);

/** Whether a model recognises them; without one an individual has only the name it was given. */
export const getIdentitiesRecognised = query(
	async () => !!(await configuration.read()).config.individuals?.model
);

/** Whether the active identity settings declare place departure and exit-finding rules. */
export const getIdentityPlaces = query(async () => {
	const providers = (await configuration.read()).config.individuals?.providers;
	return Boolean(providers?.departure && providers.finding);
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

export const getNamedIdentities = query(async () => (await individuals.overview()).named);

/** Sorted distinct names currently assigned, for typing suggestions across naming dialogs. */
export const getIdentityNames = query(() => individuals.nameList());

/** Recognised individuals currently tracked per camera, and where each named individual was last seen. */
export const getSeenAcross = query(async (): Promise<SeenAcross> => {
	const [{ app, config }, snapshot] = await Promise.all([configuration.read(), individuals.seen()]);
	const byKey = new Map<string, { id: string; label: string }>();
	const watched = app.streams
		.map(({ source, id, label }) => {
			const key = sourceKey(source, DATA_DIRECTORY).slice(0, 12);
			const camera = { id, label: label ?? 'Camera' };
			byKey.set(key, camera);
			return { ...camera, key, source };
		})
		.filter(({ source }) =>
			config.detectors.some(
				(rule) =>
					rule.yolo?.tracking &&
					rule.yolo.task === 'segment' &&
					rule.detection.source.includes(source)
			)
		);
	const labels = new Map(watched.map(({ key, label }) => [key, label]));
	const cameras = watched.map(({ id, label, key }) => {
		const entry = snapshot.cameras[key];
		return {
			id,
			label,
			updated: entry?.updated ?? null,
			individuals: entry?.individuals ?? [],
			sharedWith: config.individuals?.providers?.cameras
				? sharedCameraLabels(entry?.overlaps, labels)
				: null,
			unnamed: entry?.unnamed ?? 0
		};
	});
	const last: SeenAcross['last'] = {};
	for (const [name, entry] of Object.entries(snapshot.last)) {
		const cam = byKey.get(entry.camera);
		last[name] = {
			camera: cam?.id ?? entry.camera,
			cameraLabel: cam?.label ?? 'Camera',
			seen: entry.seen,
			sighting: entry.sighting
		};
	}
	const suspects = await individuals.pendingSuspects(snapshot.suspects, snapshot.quarantined);
	return { threshold: snapshot.threshold, gray: snapshot.gray, cameras, last, suspects };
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

/** Names the sighting a live box shows, as naming it on the Identities page does. */
export const nameSighting = command(
	v.object({ sighting: sightingIdInput, name: individualNameInput, confirmed: v.boolean() }),
	async ({ sighting, name, confirmed }) => {
		try {
			return await individuals.name([sighting], name, confirmed);
		} catch (failure) {
			if (failure instanceof SightingMissingError) error(400, failure.message);
			throw failure;
		}
	}
);

/** Takes the assigned name off a single sighting. */
export const unnameSighting = command(sightingIdInput, (sighting) =>
	individuals.unname([sighting])
);

/** Renames a manually named identity, or merges it into an existing one. */
export const renameIdentity = command(renameIdentityInput, async ({ from, to }) => {
	try {
		return await individuals.rename(from, to);
	} catch (failure) {
		if (failure instanceof SightingMissingError || failure instanceof IdentityProtectedError)
			error(400, failure.message);
		throw failure;
	}
});

/** Deletes a named identity with its pictures, or all of them with `null`. */
export const removeIdentity = command(v.nullable(individualNameInput), (name) =>
	individuals.remove(name)
);

/**
 * The identity provider as it is set, with its places and where each is marked or found on a
 * camera.
 */
export const getIdentityProvider = query(async () => {
	const { app, config } = await configuration.read();
	const agrigate = config.individuals?.providers?.agrigate;
	if (!agrigate) return null;
	const [known, foundExits, findingProgress, tallies] = await Promise.all([
		agrigatePlaces(agrigate),
		individuals.foundExits(),
		individuals.findingProgress(),
		individuals.tallies()
	]);
	const places = buildProviderPlaces({
		known: Array.isArray(known) ? known : [],
		streams: app.streams,
		exits: agrigate.exits,
		foundExits,
		findingProgress,
		tallies
	});
	return {
		url: agrigate.url ?? AGRIGATE_ADDRESS,
		token: agrigate.token ?? '',
		problem: Array.isArray(known) ? null : known,
		places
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
