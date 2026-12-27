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
import { detectorClasses, lookingAs } from '../../detector-editor.ts';
import { wordsFor } from '../../kinds.ts';
import { UserError } from '../../user-error.ts';
import { knownKinds } from '../kinds.ts';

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

/** Detectors and identities whose settings were changed outside this application follow no preset. */
export function forgetChangedPresets(config: Config): Config {
	for (const detector of Object.values(config.detectors))
		if (detector.preset && detector.preset.version !== presetVersion(detector))
			delete detector.preset;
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
	{ name, kind, individuals, detector }: IdentityPreset,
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
			mode: followed.mode || null,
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
		const own = presets.find(
			(preset) => preset.kind === kind && preset.id === presetFile(followed.output)
		);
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
			preset.id === presetFile(followed) &&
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
 * The questions of a detector as they were saved, with those of its preset for classes that are new
 * to it. The preset's own question about every class, saved before it had a larger cut-out, gets
 * that and the preset's questions about classes that it was about until then.
 */
function questions(detector: DetectorConfig, preset: DetectorConfig) {
	const { vlm } = detector;
	const known = detectorClasses(detector);
	const own = vlm.flatMap(({ classes }) => classes ?? []);
	const about = (concerns: (name: string) => boolean) =>
		preset.vlm.filter(({ classes }) => classes?.some(concerns));
	const { prompt, crop_padding } = preset.vlm.find(({ classes }) => !classes?.length) ?? {};
	const former = vlm.filter(
		(asked) => crop_padding && asked.crop_padding === undefined && asked.prompt === prompt
	);
	const apart = about((name) => known.includes(name) && !own.includes(name));
	const added = about((name) => !known.includes(name));
	return [
		...vlm.map((asked) => (former.includes(asked) ? { ...asked, crop_padding } : asked)),
		...former.flatMap(({ connection, strategy }) =>
			apart.map((question) => ({ ...question, strategy, connection }))
		),
		...added.map((question) => ({ ...question, connection: vlm[0]?.connection }))
	];
}

/**
 * The detector with the current detection and Telegram settings of the preset it follows, unless
 * a person switched that off for it. Its name, cameras, recipients, other delivery, AI check and
 * the classes that are off stay as saved; a class that is new to it comes with its own question.
 * The same detector when it has these settings already.
 */
function updated(detector: DetectorConfig, presets: DetectorPreset[]): DetectorConfig {
	const preset = followedPreset(detector, presets);
	if (!detector.preset || !preset || detector.preset.auto_update === false) return detector;
	const { name, cameras, exporters } = detector;
	const next = withPresetTelegram(
		{
			...lookingAs(detector, preset.detector),
			name,
			cameras,
			vlm: questions(detector, preset.detector),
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
