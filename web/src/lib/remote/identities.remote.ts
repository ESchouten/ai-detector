import { error } from '@sveltejs/kit';
import { command, query } from '$app/server';
import * as v from 'valibot';
import {
	AGRIGATE_ADDRESS,
	exitPoint,
	identityInput,
	individualNameInput,
	placeInput,
	providerInput,
	renameIdentityInput,
	sightingIdInput,
	type ProviderPlace,
	type SeenAcross
} from '$lib/individuals';
import { ConfigurationError } from '$lib/configuration';
import { agrigatePlaces } from '$lib/server/agrigate';
import { DATA_DIRECTORY } from '$lib/server/application-paths';
import { configuration } from '$lib/server/configuration';
import { sourceKey } from '$lib/server/source-key';
import { identityDetector, type Watched } from '$lib/server/configuration/followed-presets';
import { presetChoices, presetFile } from '$lib/server/configuration/preset-files';
import { readIdentities } from '$lib/server/configuration/presets';
import { identityAvailable } from '$lib/server/configuration/published-presets';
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
		if (preset && !(await identityAvailable(preset, AbortSignal.timeout(10_000))))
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
	const watched = app.streams.filter((camera) => {
		const label = camera.label ?? 'Camera';
		const key = sourceKey(camera.source, DATA_DIRECTORY).slice(0, 12);
		byKey.set(key, { id: camera.id, label });
		return config.detectors.some(
			(rule) =>
				rule.yolo?.tracking &&
				rule.yolo.task === 'segment' &&
				rule.detection.source.includes(camera.source)
		);
	});
	const cameras = watched.map((camera) => {
		const key = sourceKey(camera.source, DATA_DIRECTORY).slice(0, 12);
		const entry = snapshot.cameras[key];
		return {
			id: camera.id,
			label: camera.label ?? 'Camera',
			updated: entry?.updated ?? null,
			individuals: entry?.individuals ?? [],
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

/** What is marked per camera address and place, by place and camera ID. */
function* marked<Kept>(
	streams: { id: string; source: string }[],
	kept: Record<string, Record<string, Kept>> | undefined
) {
	for (const camera of streams)
		for (const [name, value] of Object.entries(kept?.[camera.source] ?? {}))
			yield [name, camera.id, value] as const;
}

/** Add what the detector found and counted of the places it watches. */
async function addDetectorsWord(
	places: Map<string, ProviderPlace>,
	streams: { id: string; source: string }[]
) {
	// Match the detector: once a place is marked on any camera, unmarked cameras stop finding or
	// using automatic exits; an explicitly ignored camera (`false`) is skipped too.
	const isMarkedAnywhere = (known: ProviderPlace) =>
		Object.keys(known.exits).length > 0 || Object.keys(known.areas).length > 0;
	const [foundExits, finding, tallies] = await Promise.all([
		individuals.foundExits(),
		individuals.findingProgress(),
		individuals.tallies()
	]);
	for (const [name, camera, exit] of marked(streams, foundExits)) {
		const known = places.get(name);
		if (known && !isMarkedAnywhere(known) && !known.ignored[camera]) known.found[camera] = exit;
	}
	for (const [name, camera, windows] of marked(streams, finding)) {
		const known = places.get(name);
		if (known && !isMarkedAnywhere(known) && !known.ignored[camera] && !known.found[camera])
			known.finding[camera] = windows;
	}
	// The detector tells of every place on every camera: show tallies only where the place is active.
	for (const [name, camera, tally] of marked(streams, tallies)) {
		const known = places.get(name);
		if (known && (known.exits[camera] || known.areas[camera] || known.found[camera]))
			known.named[camera] = tally;
	}
}

/**
 * The identity provider as it is set, with its places and where each is marked or found on a
 * camera.
 */
export const getIdentityProvider = query(async () => {
	const { app, config } = await configuration.read();
	const agrigate = config.individuals?.providers?.agrigate;
	if (!agrigate) return null;
	const known = await agrigatePlaces(agrigate);
	const places = new Map<string, ProviderPlace>();
	const place = (name: string) =>
		places.get(name) ??
		places
			.set(name, {
				name,
				kind: null,
				driver: null,
				connected: false,
				last: null,
				areas: {},
				exits: {},
				ignored: {},
				found: {},
				finding: {},
				named: {}
			})
			.get(name)!;
	if (Array.isArray(known)) for (const told of known) Object.assign(place(told.name), told);
	for (const [name, camera, exit] of marked(app.streams, agrigate.exits)) {
		if (exit === false) place(name).ignored[camera] = true;
		else place(name).exits[camera] = exitPoint(exit);
	}
	for (const [name, camera, area] of marked(app.streams, agrigate.places)) {
		if (!place(name).ignored[camera]) place(name).areas[camera] = area;
	}
	await addDetectorsWord(places, app.streams);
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
	configurationAction(async () => {
		// Clearing or turning off a camera also drops what the detector found or counted there.
		if (!input.exit) {
			const { app } = await configuration.read();
			const source = app.streams.find((stream) => stream.id === input.camera)?.source;
			if (source) await individuals.forgetExit(source, input.place);
		}
		await configuration.savePlace(input);
	})
);
