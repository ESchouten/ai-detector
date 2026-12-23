import { createHash } from 'node:crypto';
import { isDeepStrictEqual } from 'node:util';
import * as v from 'valibot';
import {
	ConfigurationError,
	detectorSettings,
	newId,
	normalizeConfig,
	uniqueName
} from '../../configuration.ts';
import type {
	Config,
	DetectorConfig,
	DetectorPreset,
	IdentityPreset,
	IndividualsConfig,
	Watched
} from '../../schema.ts';

/** A preset as settings name it, in one of its modes or none. */
export interface PresetChoice {
	id: string;
	mode?: string | null;
}

/** The preset file that is chosen: the preset's own, or that of one of its modes. */
export const presetFile = ({ id, mode }: PresetChoice): string => (mode ? `${id}.${mode}` : id);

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

const version = (settings: unknown): string =>
	createHash('sha256').update(JSON.stringify(settings, ordered)).digest('hex');

/**
 * Names the detection settings a preset gives. A detector keeps the version it was given, which
 * tells later whether it still has those settings and whether the preset has moved on.
 */
export const presetVersion = (detector: DetectorConfig): string =>
	version(detectorSettings(detector));

/** Names the settings an identity preset gives, with those of the detector it brings. */
export const identityVersion = (individuals: IndividualsConfig, detector?: DetectorConfig) =>
	version({ ...individuals, preset: undefined, detector: detector && detectorSettings(detector) });

/** The ID of the detector that the followed identity preset brought. */
export function identityDetector({ individuals, detectors }: Config): string | undefined {
	const id = individuals?.preset?.detector;
	return id && Object.hasOwn(detectors, id) ? id : undefined;
}

/** Detectors and identities whose settings were changed outside this application follow no preset. */
export function forgetChangedPresets(config: Config): Config {
	for (const detector of Object.values(config.detectors))
		if (detector.preset && detector.preset.version !== presetVersion(detector))
			delete detector.preset;
	const { individuals } = config;
	const following = identityDetector(config);
	const detector = following ? config.detectors[following] : undefined;
	if (individuals?.preset && individuals.preset.version !== identityVersion(individuals, detector))
		delete individuals.preset;
	return config;
}

/** Turn identities off, with the detector that a preset brought for them. */
export function turnOffIdentity(config: Config): void {
	const following = identityDetector(config);
	if (following) delete config.detectors[following];
	delete config.individuals;
}

/**
 * Turn identities on as a preset sets them. The detector it brings goes to the cameras `watched`,
 * or stays on the ones it has. What belongs to the installation and not to the preset is set
 * elsewhere and stays: the providers, and the places and readers of each camera.
 */
export function applyIdentity(
	config: Config,
	{ name, individuals, detector }: IdentityPreset,
	followed: PresetChoice & { auto_update?: boolean },
	watched?: Watched
): void {
	const id = identityDetector(config);
	const cameras = watched ?? (id ? config.detectors[id].cameras : {});
	if (id) delete config.detectors[id];
	const following = detector ? (id ?? newId('detector', config.detectors)) : undefined;
	config.individuals = {
		...individuals,
		preset: {
			id: followed.id,
			mode: followed.mode || null,
			version: identityVersion(individuals, detector),
			auto_update: followed.auto_update ?? true,
			detector: following
		}
	};
	if (!detector || !following) return;
	if (!Object.keys(cameras).length) throw new ConfigurationError('Choose at least one camera.');
	const taken = Object.values(config.detectors).map((other) => other.name);
	config.detectors[following] = { ...detector, name: uniqueName(name, taken), cameras };
}

const savedPreset = v.object({
	id: v.string(),
	mode: v.nullish(v.string()),
	auto_update: v.optional(v.boolean()),
	detector: v.nullish(v.string())
});

/**
 * Settings that cannot be read, with the identities as the preset they follow sets them now: a
 * newer version may ask for other identity settings than the one that saved them. Nothing when
 * the identities follow none of these presets, or the settings are still not valid then.
 */
export function refitIdentity(saved: unknown, presets: IdentityPreset[]): Config | undefined {
	const { individuals, ...rest } = { ...(saved as { individuals?: { preset?: unknown } }) };
	const followed = v.safeParse(savedPreset, individuals?.preset);
	const preset = followed.success && presets.find(({ id }) => id === presetFile(followed.output));
	if (!preset) return undefined;
	try {
		const config = normalizeConfig({
			...rest,
			individuals: { ...preset.individuals, preset: { ...followed.output, version: 'unknown' } }
		});
		applyIdentity(config, preset, followed.output);
		return config;
	} catch (error) {
		if (error instanceof ConfigurationError) return undefined;
		throw error;
	}
}

/**
 * The preset the identities follow, when it has settings they lack, unless a person switched
 * taking those off.
 */
export function newerIdentity(
	{ individuals }: Config,
	presets: IdentityPreset[]
): IdentityPreset | undefined {
	const followed = individuals?.preset;
	if (!followed || followed.auto_update === false) return undefined;
	return presets.find(
		(preset) =>
			preset.id === presetFile(followed) &&
			followed.version !== identityVersion(preset.individuals, preset.detector)
	);
}

/**
 * The preset as identities that follow it have it now: what saving keeps when its newer settings
 * are not taken.
 */
export function presetAsFollowed(config: Config, preset: IdentityPreset): IdentityPreset {
	const { preset: followed, ...individuals } = config.individuals ?? {};
	if (!followed || presetFile(followed) !== preset.id) return preset;
	const following = identityDetector(config);
	return {
		...preset,
		individuals: individuals as IndividualsConfig,
		detector: following ? config.detectors[following] : undefined
	};
}

const followedPreset = ({ preset }: DetectorConfig, presets: DetectorPreset[]) =>
	preset ? presets.find(({ id }) => id === presetFile(preset)) : undefined;

/** The detector with what its preset sets for Telegram alerts in place of their defaults. */
export function withPresetTelegram(
	detector: DetectorConfig,
	presets: DetectorPreset[]
): DetectorConfig {
	const { exporters } = detector;
	const settings = followedPreset(detector, presets)?.telegram;
	if (!settings) return detector;
	const telegram = exporters.telegram.map((alert) => ({ ...alert, ...settings }));
	return { ...detector, exporters: { ...exporters, telegram } };
}

/**
 * The detector with the current detection and Telegram settings of the preset it follows, unless
 * a person switched that off for it. Its name, cameras, recipients, other delivery and AI check
 * stay as saved. The same detector when it has these settings already.
 */
function updated(detector: DetectorConfig, presets: DetectorPreset[]): DetectorConfig {
	const preset = followedPreset(detector, presets);
	if (!detector.preset || !preset || detector.preset.auto_update === false) return detector;
	const { name, cameras, vlm, exporters } = detector;
	const next = withPresetTelegram(
		{
			...preset.detector,
			name,
			cameras,
			vlm,
			exporters,
			preset: { ...detector.preset, version: presetVersion(preset.detector) }
		},
		presets
	);
	return isDeepStrictEqual(next, detector) ? detector : next;
}

/** The presets that would change a detector that follows them. */
export function newerPresets({ detectors }: Config, presets: DetectorPreset[]): DetectorPreset[] {
	return presets.filter((preset) =>
		Object.values(detectors).some((detector) => updated(detector, [preset]) !== detector)
	);
}

/** Bring each detector that follows a preset up to date with it; gives the names of the changed. */
export function followPresets({ detectors }: Config, presets: DetectorPreset[]): string[] {
	const changed = Object.entries(detectors).filter(([id, detector]) => {
		detectors[id] = updated(detector, presets);
		return detectors[id] !== detector;
	});
	return changed.map(([, { name }]) => name);
}
