import { createHash } from 'node:crypto';
import { isDeepStrictEqual } from 'node:util';
import * as v from 'valibot';
import { detectorSettings, newId, normalizeConfig, uniqueName } from '../../configuration.ts';
import type {
	Config,
	DetectorConfig,
	DetectorPreset,
	IdentityPreset,
	IndividualsConfig,
	Watched
} from '../../schema.ts';
import { classesOff, detectorClasses, without } from '../../detector-editor.ts';
import { wordsFor } from '../../kinds.ts';
import { UserError } from '../../user-error.ts';
import { knownKinds } from '../kinds.ts';
import { asGiven, originals, withChanges, withoutNames } from './layers.ts';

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

type DetectionSettings = ReturnType<typeof detectorSettings>;

/**
 * Names the detection settings a preset gives. A detector keeps the version it was given, which
 * tells later what was changed since and whether the preset has moved on.
 */
export const presetVersion = (detector: DetectorConfig): string =>
	version(detectorSettings(detector));

/** The detection settings as the preset gave them, without what was changed since. */
const givenSettings = (detector: DetectorConfig) =>
	asGiven({ ...detectorSettings(detector) }, detector.preset?.original ?? {}) as DetectionSettings;

/** Follows a preset that gave these settings, of which the detector now has its `own`. */
function following(
	{ original: _, ...preset }: NonNullable<DetectorConfig['preset']>,
	given: DetectionSettings,
	own: DetectionSettings
): DetectorConfig['preset'] {
	const original = originals({ ...given }, { ...own });
	return {
		...preset,
		version: version(given),
		...(Object.keys(original).length && { original })
	};
}

/** The detector that a preset gives, which follows it as it was chosen. */
export const fromPreset = (
	{ detector }: DetectorPreset,
	{ id, mode }: PresetChoice
): DetectorConfig => ({
	...detector,
	preset: { id, mode: mode || null, version: presetVersion(detector) }
});

/** Names the settings an identity preset gives, with those of the detector it brings. */
export const identityVersion = (individuals: IndividualsConfig, detector?: DetectorConfig) =>
	version({ ...individuals, preset: undefined, detector: detector && detectorSettings(detector) });

/** The ID of the detector that the preset brought which a kind of individual follows. */
export function identityDetector(
	{ individuals, detectors }: Config,
	kind: string
): string | undefined {
	const id = individuals[kind]?.preset?.detector;
	return id && Object.hasOwn(detectors, id) ? id : undefined;
}

/** The kind of individual that a preset brought this detector for, if one did. */
export const followedKind = (config: Config, detector: string): string | undefined =>
	Object.keys(config.individuals).find((kind) => identityDetector(config, kind) === detector);

/**
 * Notes what was changed of the settings that a preset gave a detector, which it keeps when the
 * preset moves on. What that gave is in the detector itself or, when it was changed since, in the
 * settings `before`. A detector for which neither knows it follows no preset any more, and nor do
 * a detector that got a model of its own and identities of which any setting was changed.
 */
export function noteChanges(config: Config, before?: Config | null): Config {
	for (const [id, detector] of Object.entries(config.detectors)) {
		const { preset } = detector;
		if (!preset) continue;
		const own = detectorSettings(detector);
		const given = [detector, before?.detectors[id]]
			.map((known) => known && givenSettings(known))
			.find((settings) => settings && version(settings) === preset.version);
		if (given && given.yolo?.model === own.yolo?.model)
			detector.preset = following(preset, given, own);
		else delete detector.preset;
	}
	for (const [kind, individuals] of Object.entries(config.individuals)) {
		const following = identityDetector(config, kind);
		const detector = following ? config.detectors[following] : undefined;
		if (individuals.preset && individuals.preset.version !== identityVersion(individuals, detector))
			delete individuals.preset;
	}
	return config;
}

/** No longer follow a kind of individual, also not with the detector that a preset brought for it. */
export function turnOffIdentity(config: Config, kind: string): void {
	const following = identityDetector(config, kind);
	if (following) delete config.detectors[following];
	delete config.individuals[kind];
}

/**
 * Follow the kind of individual a preset is for as it sets that. The detector it brings goes to
 * the cameras `watched`, or stays on the ones it has. What belongs to the installation and not to
 * the preset is set elsewhere and stays: the providers, and the places and readers of each camera.
 */
export function applyIdentity(
	config: Config,
	{ id: file, name, kind, individuals, detector }: IdentityPreset,
	followed: PresetChoice & { auto_update?: boolean },
	watched?: Watched
): void {
	const id = identityDetector(config, kind);
	const cameras = watched ?? (id ? config.detectors[id].cameras : {});
	if (id) delete config.detectors[id];
	const following = detector ? (id ?? newId('detector', config.detectors)) : undefined;
	config.individuals[kind] = {
		...individuals,
		preset: {
			id: followed.id,
			mode: file === followed.id ? null : (followed.mode ?? null),
			version: identityVersion(individuals, detector),
			auto_update: followed.auto_update ?? true,
			detector: following
		}
	};
	if (!detector || !following) return;
	if (!Object.keys(cameras).length) throw new UserError('Choose at least one camera.');
	const taken = Object.values(config.detectors).map((other) => other.name);
	// It is called what a person chose, such as Recognise cows, if the kind has words for that.
	const kinds = knownKinds();
	const chosen = kinds[kind] ? wordsFor(kinds, kind).turnOn : name;
	config.detectors[following] = { ...detector, name: uniqueName(chosen, taken), cameras };
}

/** The preset that a kind follows: in the mode that was chosen, or itself when that mode is gone. */
function followedIdentity(kind: string, followed: PresetChoice, presets: IdentityPreset[]) {
	const named = (file: string) =>
		presets.find((preset) => preset.kind === kind && preset.id === file);
	return named(presetFile(followed)) ?? named(followed.id);
}

const savedPreset = v.object({
	id: v.string(),
	mode: v.nullish(v.string()),
	auto_update: v.optional(v.boolean()),
	detector: v.nullish(v.string())
});

const savedKinds = v.record(v.string(), v.looseObject({ preset: v.optional(v.unknown()) }));

/**
 * Settings that cannot be read, with each kind of individual as the preset it follows sets that
 * now: a newer version may ask for other identity settings than the one that saved them. Nothing
 * when none follows one of these presets, or the settings are still not valid then.
 */
export function refitIdentity(saved: unknown, presets: IdentityPreset[]): Config | undefined {
	const { individuals, ...rest } = { ...(saved as { individuals?: unknown }) };
	const kinds = v.safeParse(savedKinds, individuals);
	if (!kinds.success) return undefined;
	const refitted = Object.entries(kinds.output).flatMap(([kind, { preset }]) => {
		const followed = v.safeParse(savedPreset, preset);
		if (!followed.success) return [];
		const own = followedIdentity(kind, followed.output, presets);
		return own ? [{ preset: own, followed: followed.output }] : [];
	});
	if (!refitted.length) return undefined;
	try {
		const config = normalizeConfig({
			...rest,
			individuals: {
				...kinds.output,
				...Object.fromEntries(
					refitted.map(({ preset, followed }) => [
						preset.kind,
						{ ...preset.individuals, preset: { ...followed, version: 'unknown' } }
					])
				)
			}
		});
		for (const { preset, followed } of refitted) applyIdentity(config, preset, followed);
		return config;
	} catch (error) {
		if (error instanceof UserError) return undefined;
		throw error;
	}
}

/**
 * The presets that a kind of individual follows and that have settings it lacks, unless a person
 * switched taking those off.
 */
export function newerIdentities(
	{ individuals }: Config,
	presets: IdentityPreset[]
): IdentityPreset[] {
	return presets.filter((preset) => {
		const followed = individuals[preset.kind]?.preset;
		return (
			followed &&
			followed.auto_update !== false &&
			preset === followedIdentity(preset.kind, followed, presets) &&
			followed.version !== identityVersion(preset.individuals, preset.detector)
		);
	});
}

/**
 * The preset as identities that follow it have it now: what saving keeps when its newer settings
 * are not taken.
 */
export function presetAsFollowed(config: Config, preset: IdentityPreset): IdentityPreset {
	const saved = config.individuals[preset.kind];
	if (!saved?.preset || presetFile(saved.preset) !== preset.id) return preset;
	const { preset: _, ...individuals } = saved;
	const following = identityDetector(config, preset.kind);
	return {
		...preset,
		individuals,
		detector: following ? config.detectors[following] : undefined
	};
}

const followedPreset = ({ preset }: DetectorConfig, presets: DetectorPreset[]) =>
	preset ? presets.find(({ id }) => id === presetFile(preset)) : undefined;

/**
 * The detector with what its preset sets for Telegram alerts in place of their defaults, and with
 * what was changed of that in an alert. One with nothing but a recipient is new and takes it all.
 */
export function withPresetTelegram(
	detector: DetectorConfig,
	presets: DetectorPreset[]
): DetectorConfig {
	const { preset, exporters } = detector;
	const followed = followedPreset(detector, presets);
	if (!preset || !followed || !exporters.telegram.length) return detector;
	const { telegram: given, ...following } = preset;
	const { telegram: newer } = followed;
	if (!given && !newer) return detector;
	const telegram = exporters.telegram.map(({ recipient, ...own }) => ({
		recipient,
		...(given && Object.keys(own).length
			? (withChanges(newer ?? {}, given, own) as typeof own)
			: { ...own, ...newer })
	}));
	return {
		...detector,
		preset: { ...following, ...(newer && { telegram: { ...newer } }) },
		exporters: { ...exporters, telegram }
	};
}

/** The classes that settings name, of the detector's own model and of one that looks in its boxes. */
const namedClasses = ({ yolo }: DetectionSettings): string[] =>
	[yolo?.confidence, yolo?.contains?.confidence].flatMap((confidence) =>
		typeof confidence === 'object' ? Object.keys(confidence) : []
	);

/**
 * The preset's detection settings with what was changed in the detector of those it was given. A
 * class that the preset no longer names goes with all that was set for it: the detector does not
 * start with a class that its model does not have.
 */
function withOwnChanges(
	newer: DetectionSettings,
	given: DetectionSettings,
	own: DetectionSettings
): DetectionSettings {
	const named = namedClasses(newer);
	const gone = namedClasses(given).filter((name) => !named.includes(name));
	return withoutNames(withChanges(newer, given, own), gone) as DetectionSettings;
}

/**
 * The detector with the current detection and Telegram settings of the preset it follows, unless
 * a person switched that off for it. Its name, cameras, recipients, other delivery, AI check, the
 * classes that are off and the settings of the preset that were changed stay as saved; a class that
 * is new to it comes with its own question, and nothing is asked any more when the preset asks
 * nothing.
 * The same detector when it has these settings already.
 */
function updated(detector: DetectorConfig, presets: DetectorPreset[]): DetectorConfig {
	const preset = followedPreset(detector, presets)?.detector;
	if (!detector.preset || !preset || detector.preset.auto_update === false) return detector;
	const { name, cameras, vlm, exporters } = detector;
	const given = givenSettings(detector);
	const newer = detectorSettings(preset);
	const settings = withOwnChanges(newer, given, detectorSettings(detector));
	const known = [...detectorClasses(given), ...detectorClasses(detector)];
	const added = detectorClasses(newer).filter((name) => !known.includes(name));
	const questions = preset.vlm.filter(({ classes }) =>
		classes?.some((name) => added.includes(name))
	);
	const classes = [settings, preset].map(detectorClasses).find(({ length }) => length);
	const off = classes ? classesOff(detector, preset, known, classes) : detector.classes_off;
	const next = withPresetTelegram(
		without(
			{
				...settings,
				...(preset.kind && { kind: preset.kind }),
				name,
				cameras,
				vlm: preset.vlm.length
					? [
							...vlm,
							...questions.map((question) => ({ ...question, connection: vlm[0]?.connection }))
						]
					: [],
				exporters,
				preset: following(detector.preset, newer, settings)
			},
			off ?? []
		),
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
