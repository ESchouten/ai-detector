import { createHash } from 'node:crypto';
import { isDeepStrictEqual } from 'node:util';
import * as v from 'valibot';
import {
	ConfigurationError,
	detectorSettings,
	normalizeConfiguration,
	uniqueLabel
} from '../../configuration.ts';
import type {
	AgrigateConfig,
	Configuration,
	DetectorConfig,
	DetectorMeta,
	DetectorPreset,
	IdentityPreset,
	IndividualsConfig,
	TelegramSettings
} from '../../schema.ts';
import { presetFile } from './preset-files.ts';
import { keepCameras, withoutCameras, type SavedReaders } from './readers.ts';

/** Object keys in order, so that two spellings of the same settings are one version. */
function ordered(_key: string, value: unknown): unknown {
	if (value === null || typeof value !== 'object' || Array.isArray(value)) return value;
	const settings = value as Record<string, unknown>;
	return Object.fromEntries(
		Object.keys(settings)
			.sort()
			.map((key) => [key, settings[key]])
	);
}

/**
 * Names the detection settings a preset gives. A detector keeps the version it was given, which
 * tells later whether it still has those settings and whether the preset has moved on.
 */
export function presetVersion(detector: DetectorConfig): string {
	return createHash('sha256')
		.update(JSON.stringify(detectorSettings(detector), ordered))
		.digest('hex');
}

/** A detector with settings of its own follows no preset. */
export function forgetPreset(meta: DetectorMeta): void {
	delete meta.preset;
	delete meta.mode;
	delete meta.presetVersion;
}

/**
 * Names the settings an identity preset gives, with those of the detector it brings. Agrigate is
 * left out: its address, token and places are the installation's own, as a detector's cameras are,
 * and so are the cameras a reader reads.
 */
export function identityVersion(individuals: IndividualsConfig, detector?: DetectorConfig): string {
	const providers = {
		...individuals.providers,
		agrigate: undefined,
		readers: withoutCameras(individuals.providers?.readers)
	};
	const settings = {
		...individuals,
		providers,
		detector: detector && detectorSettings(detector)
	};
	return createHash('sha256').update(JSON.stringify(settings, ordered)).digest('hex');
}

/** Where the detector is that the followed identity preset brought, or -1. */
export function identityDetector({ app }: Configuration): number {
	const label = app.identity?.detector;
	return label === undefined ? -1 : app.detectors.findIndex((meta) => meta.label === label);
}

/** Detectors and identities whose settings were changed outside this application follow no preset. */
export function forgetChangedPresets<T extends Configuration>(document: T): T {
	const { config, app } = document;
	for (const [index, meta] of app.detectors.entries()) {
		if (meta.preset && meta.presetVersion !== presetVersion(config.detectors[index]))
			forgetPreset(meta);
	}
	const followed = config.detectors[identityDetector(document)];
	if (
		app.identity &&
		(!config.individuals ||
			app.identity.presetVersion !== identityVersion(config.individuals, followed))
	)
		delete app.identity;
	return document;
}

type Detection = DetectorConfig['detection'];

/** Takes away the detector the followed identity preset brought, and says what and where it was. */
function takeIdentityDetector(document: Configuration): {
	position: number;
	detection?: Detection;
} {
	const { config, app } = document;
	const index = identityDetector(document);
	if (index < 0) return { position: config.detectors.length };
	const [{ detection }] = config.detectors.splice(index, 1);
	app.detectors.splice(index, 1);
	return { position: index, detection };
}

/** The cameras a detector watches, with the area it watches in each. */
export type Watched = Pick<Detection, 'source' | 'areas'>;

/** A preset's detector on these cameras, with the areas drawn on them. */
function watching(detector: DetectorConfig, watched?: Watched): DetectorConfig {
	const source = watched?.source ?? [];
	if (!source.length) throw new ConfigurationError('Choose at least one camera.');
	const areas = Object.entries(watched?.areas ?? {}).filter(([camera]) => source.includes(camera));
	return {
		...detector,
		detection: {
			...detector.detection,
			source,
			...(areas.length && { areas: Object.fromEntries(areas) })
		}
	};
}

function individualsWithAgrigate(
	individuals: IdentityPreset['individuals'],
	agrigate: AgrigateConfig | undefined
): { individuals: IdentityPreset['individuals']; parked?: AgrigateConfig } {
	const providers = individuals.providers;
	const supportsPlaces = Boolean(providers?.departure && providers.finding);
	if (!providers) return { individuals: { ...individuals }, parked: agrigate };
	return {
		individuals: {
			...individuals,
			providers: { ...providers, ...(agrigate && supportsPlaces && { agrigate }) }
		},
		parked: supportsPlaces ? undefined : agrigate
	};
}

/**
 * Turn identities on as a preset sets them, or off with `null`. A preset that brings a detector
 * puts it on the cameras `watched`, or leaves it on the ones it has, and turning off or choosing
 * a preset without one removes it. Agrigate stays as the installation connected it,
 * also while identities are off or the chosen preset has no place rules, and a reader keeps
 * reading the cameras chosen for it. Without `autoUpdate` the identities keep these settings when
 * the preset gets newer ones; left out, that stays as it was.
 */
export function applyIdentity(
	document: Configuration,
	preset: IdentityPreset | null,
	watched?: Watched,
	autoUpdate = document.app.identity?.autoUpdate !== false
): void {
	const { config, app } = document;
	const before = takeIdentityDetector(document);
	const readers = config.individuals?.providers?.readers;
	const agrigate = config.individuals?.providers?.agrigate ?? app.agrigate;
	delete app.agrigate;
	delete app.identity;
	if (!preset) {
		delete config.individuals;
		if (agrigate) app.agrigate = agrigate;
		return;
	}
	const applied = individualsWithAgrigate(preset.individuals, agrigate);
	config.individuals = applied.individuals;
	keepCameras(config.individuals, readers);
	if (applied.parked) app.agrigate = applied.parked;
	app.identity = {
		preset: preset.id,
		presetVersion: identityVersion(preset.individuals, preset.detector),
		...(!autoUpdate && { autoUpdate: false as const })
	};
	if (!preset.detector) return;
	const label = uniqueLabel(preset.name, new Set(app.detectors.map((meta) => meta.label)));
	const detector = watching(preset.detector, watched ?? before.detection);
	config.detectors.splice(before.position, 0, detector);
	app.detectors.splice(before.position, 0, { label });
	app.identity.detector = label;
}

/**
 * Saved settings whose identities do not fit this version, with the identities as the preset they
 * follow sets them now: a newer version may ask for other identity settings than the one that
 * saved them. The cameras of the identities' detector, those its readers read and Agrigate with
 * its places stay. Nothing when the identities follow none of these presets, or the settings are
 * still not valid then.
 */
export function refitIdentity(
	config: unknown,
	app: unknown,
	presets: IdentityPreset[]
): Configuration | undefined {
	const { individuals, ...rest } = { ...(config as { individuals?: Saved }) };
	try {
		const document = normalizeConfiguration(rest, app);
		const identity = document.app.identity;
		const preset = presets.find(({ id }) => id === identity?.preset);
		if (!identity || !preset) return undefined;
		const agrigate = individuals?.providers?.agrigate;
		if (agrigate) document.app.agrigate = agrigate;
		applyIdentity(document, preset);
		if (document.config.individuals)
			keepCameras(document.config.individuals, individuals?.providers?.readers);
		return normalizeConfiguration(document.config, document.app);
	} catch (error) {
		if (error instanceof ConfigurationError || error instanceof v.ValiError) return undefined;
		throw error;
	}
}

/** Identities as a version saved them that this one may not read. */
type Saved = { providers?: { agrigate?: AgrigateConfig; readers?: SavedReaders } };

/**
 * The preset the identities follow, when it has settings they lack, unless a person switched
 * taking those off.
 */
export function newerIdentity(
	{ app }: Configuration,
	presets: IdentityPreset[]
): IdentityPreset | undefined {
	return presets.find(
		({ id, individuals, detector }) =>
			id === app.identity?.preset &&
			app.identity.autoUpdate !== false &&
			app.identity.presetVersion !== identityVersion(individuals, detector)
	);
}

/**
 * The preset as identities that follow it have it now: what saving keeps when its newer settings
 * are not taken.
 */
export function followedIdentity(document: Configuration, preset: IdentityPreset): IdentityPreset {
	const { config, app } = document;
	if (app.identity?.preset !== preset.id || !config.individuals) return preset;
	const detector = config.detectors[identityDetector(document)];
	return { ...preset, individuals: { ...config.individuals }, detector };
}

function follows(meta: DetectorMeta, preset: DetectorPreset): boolean {
	return meta.preset !== undefined && presetFile(meta.preset, meta.mode) === preset.id;
}

/** What the preset a detector follows sets for its Telegram alerts. */
export function presetTelegram(
	meta: DetectorMeta,
	presets: DetectorPreset[]
): TelegramSettings | undefined {
	return presets.find((preset) => follows(meta, preset))?.telegram;
}

/** The detector with what its preset sets for Telegram alerts in place of their defaults. */
export function withPresetTelegram(
	detector: DetectorConfig,
	telegram?: TelegramSettings
): DetectorConfig {
	const recipients = detector.exporters?.telegram;
	if (!telegram || !recipients) return detector;
	return {
		...detector,
		exporters: {
			...detector.exporters,
			telegram: recipients.map((recipient) => ({ ...recipient, ...telegram }))
		}
	};
}

/** Whether the preset has detection or Telegram settings that the detector lacks. */
function behind(meta: DetectorMeta, detector: DetectorConfig, preset: DetectorPreset): boolean {
	return (
		meta.presetVersion !== presetVersion(preset.detector) ||
		!isDeepStrictEqual(withPresetTelegram(detector, preset.telegram), detector)
	);
}

/** The presets that would change a detector that follows them. */
export function newerPresets(
	{ config, app }: Configuration,
	presets: DetectorPreset[]
): DetectorPreset[] {
	return presets.filter((preset) =>
		app.detectors.some(
			(meta, index) =>
				follows(meta, preset) &&
				meta.autoUpdate !== false &&
				behind(meta, config.detectors[index], preset)
		)
	);
}

/**
 * Give each detector that follows a preset the preset's current detection and Telegram settings,
 * unless the person switched that off for it. Its cameras, recipients, other delivery and
 * verification stay as saved. Returns the names of the detectors that changed.
 */
export function followPresets({ config, app }: Configuration, presets: DetectorPreset[]): string[] {
	const updated: string[] = [];
	for (const [index, meta] of app.detectors.entries()) {
		const preset = presets.find((item) => follows(meta, item));
		const saved = config.detectors[index];
		if (!preset || meta.autoUpdate === false || !behind(meta, saved, preset)) continue;
		config.detectors[index] = withPresetTelegram(
			{
				...preset.detector,
				detection: {
					...preset.detector.detection,
					source: saved.detection.source,
					...(saved.detection.areas && { areas: saved.detection.areas })
				},
				vlm: saved.vlm,
				exporters: saved.exporters
			},
			preset.telegram
		);
		meta.presetVersion = presetVersion(preset.detector);
		updated.push(meta.label);
	}
	return updated;
}
