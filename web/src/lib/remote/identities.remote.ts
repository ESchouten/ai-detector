import { error } from '@sveltejs/kit';
import { command, query } from '$app/server';
import type { BarnMap } from '#lib/barn-map.ts';
import type { Known } from '#lib/facts.ts';
import type { CameraSeen } from '#lib/generated/contract.ts';
import {
	identityInput,
	individualInput,
	kindInput,
	nameSightingsInput,
	placeInput,
	providerInput,
	providerPlaces,
	readerCamerasInput,
	removeIdentityInput,
	sightingInput,
	sightingsInput,
	type IndividualKind,
	type SeenAcross
} from '#lib/individuals.ts';
import { ConfigurationError, followedCameras, withIds } from '#lib/configuration.ts';
import { KINDS } from '#lib/kinds/index.ts';
import { DATA_DIRECTORY } from '#lib/server/application-paths.ts';
import { configuration } from '#lib/server/configuration/index.ts';
import { identityDetector, presetFile } from '#lib/server/configuration/followed-presets.ts';
import { presetChoices, readableName } from '#lib/server/configuration/preset-files.ts';
import { readIdentities } from '#lib/server/configuration/presets.ts';
import { identityAvailable } from '#lib/server/configuration/published-presets.ts';
import { readerCameras } from '#lib/server/configuration/readers.ts';
import { configurationAction } from '#lib/server/configuration/request.ts';
import { individuals } from '#lib/server/individuals.ts';
import { SightingMissingError } from '#lib/server/individuals-folder.ts';
import { Agrigate, findAgrigate } from '#lib/server/providers/agrigate.ts';
import { connected } from '#lib/server/providers/index.ts';
import { Unanswered } from '#lib/server/providers/provider.ts';
import { folderSize } from '#lib/server/storage.ts';

export const getSighting = query(sightingInput, ({ kind, id }) =>
	individuals.of(kind).sighting(id)
);

/** The kinds of individuals that are followed, and those of which something is still kept. */
export const getIndividualKinds = query(async (): Promise<IndividualKind[]> => {
	const [config, folders] = await Promise.all([configuration.read(), individuals.all()]);
	const kinds = new Set([...Object.keys(config.individuals), ...folders.map(({ kind }) => kind)]);
	return [...kinds].map((id) => {
		const settings = config.individuals[id];
		return {
			id,
			name: KINDS[id]?.words().title ?? readableName(id),
			followed: !!settings,
			recognised: !!settings?.model,
			places: !!settings?.places && Agrigate.kind === id
		};
	});
});

/**
 * The identity presets to choose from, each with its modes, how it is followed if it is, and
 * whether it brings the detector that follows the individuals.
 */
export const getIdentityPresets = query(async () => {
	const config = await configuration.read();
	const cameras = withIds(config.cameras);
	/** What was chosen with the preset that a kind follows. */
	const chosen = (kind: string) => {
		const preset = config.individuals[kind]?.preset;
		const following = identityDetector(config, kind);
		return (
			preset && {
				id: preset.id,
				mode: preset.mode ?? '',
				autoUpdate: preset.auto_update !== false,
				watched: following ? config.detectors[following].cameras : {}
			}
		);
	};
	try {
		const identities = await readIdentities();
		const presets = presetChoices(identities).map((choice) => {
			const { kind, detector } = identities.find(({ id }) => id === choice.id)!;
			const followed = chosen(kind);
			const known = followed && identities.some(({ id }) => id === presetFile(followed));
			return {
				...choice,
				kind,
				cameras: !!detector,
				followed: known && followed.id === choice.id ? followed : undefined
			};
		});
		return { presets, cameras, warning: '' };
	} catch (cause) {
		if (!(cause instanceof ConfigurationError)) throw cause;
		return { presets: [], cameras, warning: cause.message };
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
 * Follow the kind of individual that the preset with this ID is for, as that sets it in this
 * mode. `watched` are the cameras its detector follows them on; without them it stays on the ones
 * it has. Without `autoUpdate` they do not take the preset's newer settings.
 */
export const saveIdentity = command(identityInput, (input) =>
	configurationAction(async () => {
		const file = presetFile(input);
		const preset = (await readIdentities()).find((item) => item.id === file);
		if (!preset)
			throw new ConfigurationError('This preset is no longer available. Choose another preset.');
		await requireModels(preset);
		await configuration.saveIdentity(preset, input);
	})
);

/** No longer follow a kind of individual. */
export const turnOffIdentity = command(kindInput, (kind) =>
	configurationAction(() => configuration.turnOffIdentity(kind))
);

export const getIdentityOverview = query(kindInput, (kind) => individuals.of(kind).overview());

/** The names given so far, to choose from while typing one. */
export const getIdentityNames = query(kindInput, (kind) => individuals.of(kind).nameList());

/** After this long without an update, what the detector wrote last does not say who is there now. */
const STALE_MS = 120_000;

/** Who is on each camera now, where each was last seen, and which names to look at. */
export const getSeenAcross = query(kindInput, async (kind): Promise<SeenAcross> => {
	const folder = individuals.of(kind);
	const [config, seen] = await Promise.all([configuration.read(), folder.seen()]);
	const followed = followedCameras(config, kind);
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
		suspects: await folder.suspects(seen.suspects)
	};
});

/** The floors that two or more cameras share, for the live page to show who is where on them. */
export const getBarnMaps = query(async (): Promise<BarnMap[]> => {
	const config = await configuration.read();
	const folders = Object.keys(config.individuals).map((kind) => individuals.of(kind));
	const [maps, found] = await Promise.all([
		Promise.all(folders.map((folder) => folder.maps())),
		individuals.of(Agrigate.kind).exits()
	]);
	const places = providerPlaces([], config.cameras, found, {});
	return maps
		.flat()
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
export const getIdentityExportCount = query(async () => {
	const named = await Promise.all((await individuals.all()).map((folder) => folder.named()));
	return named.flat().reduce((count, sighting) => count + sighting.crops, 0);
});

/** Disk space and sighting counts in the individuals folder, or null before it exists. */
export const getIdentityStorage = query(async () => {
	const [bytes, counts] = await Promise.all([
		folderSize(individuals.directory),
		individuals
			.all()
			.then((folders) => Promise.all(folders.map((folder) => folder.sightingCounts())))
	]);
	const total = (of: 'named' | 'other') => counts.reduce((sum, count) => sum + count[of], 0);
	return bytes === null ? null : { bytes, named: total('named'), other: total('other') };
});

/** Gives sightings one name, which also renames an individual or merges it with another. */
export const nameSightings = command(
	nameSightingsInput,
	async ({ kind, sightings, name, confirmed }) => {
		try {
			await individuals.of(kind).name(sightings, name, confirmed);
		} catch (failure) {
			if (failure instanceof SightingMissingError) error(400, failure.message);
			throw failure;
		}
	}
);

/** Takes the names off sightings. */
export const unnameSightings = command(sightingsInput, ({ kind, sightings }) =>
	individuals.of(kind).unname(sightings)
);

/** Deletes a named identity with its pictures, or all of the kind with `null`. */
export const removeIdentity = command(removeIdentityInput, ({ kind, name }) =>
	individuals.of(kind).remove(name)
);

/** What the connected systems know of an individual, by the ID of each fact. */
export const getFacts = query(individualInput, async ({ kind, name }): Promise<Known> => {
	const systems = connected(await configuration.read()).filter(
		([, system]) => system.kind === kind
	);
	const known = await Promise.all(
		systems.map(([, system]) =>
			system.facts(name).catch((failure) => {
				// It does not know this one, or does not answer, which its places show.
				if (failure instanceof Unanswered) return {};
				throw failure;
			})
		)
	);
	return Object.assign({}, ...known);
});

/** The identity provider as it is set, with its places and how each goes on the cameras. */
export const getIdentityProvider = query(async () => {
	const { cameras, providers } = await configuration.read();
	const agrigate = providers?.agrigate;
	if (!agrigate) return null;
	const provider = new Agrigate(agrigate);
	const folder = individuals.of(provider.kind);
	const [answer, found, tallies] = await Promise.all([
		provider.places().catch((failure) => {
			if (failure instanceof Unanswered) return failure.problem;
			throw failure;
		}),
		folder.exits(),
		folder.tallies()
	]);
	const [known, problem] = typeof answer === 'string' ? [[], answer] : [answer, null];
	return {
		url: agrigate.url,
		token: agrigate.token ?? '',
		problem,
		places: providerPlaces(known, cameras, found, tallies)
	};
});

/** Agrigate on this computer and its network, to choose one from. */
export const findIdentityProviders = command(() => findAgrigate());

export const saveIdentityProvider = command(providerInput, (input) =>
	configurationAction(() => configuration.saveIdentityProvider(input))
);

export const savePlace = command(placeInput, (input) =>
	configurationAction(async () => {
		// Starting or restarting automatic finding drops anything the detector kept for that pair.
		if (input.exit === 'auto')
			await individuals.of(Agrigate.kind).forgetExit(input.camera, input.place);
		await configuration.savePlace(input);
	})
);

/** The cameras whose pictures the readers of a kind read, or null when it has no reader. */
export const getReaderCameras = query(kindInput, async (kind) =>
	readerCameras(await configuration.read(), kind)
);

/** The readers of a kind read these cameras and no other, and none turns reading off. */
export const saveReaderCameras = command(readerCamerasInput, (input) =>
	configurationAction(async () => {
		const individuals = (await configuration.read()).individuals[input.kind];
		if (input.cameras.length && individuals) await requireModels({ individuals });
		await configuration.saveReaderCameras(input);
	})
);
