import { readdir, readFile } from 'node:fs/promises';
import path from 'node:path';
import * as v from 'valibot';
import { normalizeConfig, normalizeDetector } from '../../configuration.ts';
import type { DetectorPreset, IdentityPreset, PresetInfo } from '../../schema.ts';
import { UserError } from '../../user-error.ts';
import { aboutPreset, type KindPreset } from '../kinds.ts';

/** A file name as people read it: `cow-catcher` is Cow Catcher, `low-power` is Low Power. */
export function readableName(id: string): string {
	return id
		.split(/[-_.\s]+/)
		.map((word) => word.charAt(0).toUpperCase() + word.slice(1))
		.join(' ');
}

/** A file `<preset>.<mode>` beside its preset is one of that preset's modes. */
function presetMode(id: string, ids: Set<string>): { preset: string; mode: string } | undefined {
	const { name, ext } = path.parse(id);
	return ext && ids.has(name) ? { preset: name, mode: ext.slice(1) } : undefined;
}

/** A preset's modes are chosen with the preset, not beside it. */
export function presetChoices(presets: Pick<DetectorPreset, 'id' | 'name'>[]): PresetInfo[] {
	const ids = new Set(presets.map(({ id }) => id));
	const modes = presets.flatMap(({ id }) => presetMode(id, ids) ?? []);
	return presets
		.filter(({ id }) => !presetMode(id, ids))
		.map(({ id, name }) => {
			const own = modes
				.filter(({ preset }) => preset === id)
				.map(({ mode }) => ({ id: mode, name: readableName(mode) }));
			return { id, name, ...(own.length > 0 && { modes: own }) };
		});
}

/** Invalid templates must not prevent editing a detector's saved settings. */
export async function readPresetChoices(read: () => Promise<DetectorPreset[]>): Promise<{
	presets: PresetInfo[];
	warning?: string;
}> {
	try {
		return { presets: presetChoices(await read()) };
	} catch (cause) {
		if (!(cause instanceof UserError)) throw cause;
		return { presets: [], warning: cause.message };
	}
}

const presetShape = v.looseObject({
	vlm: v.optional(v.union([v.array(v.looseObject({})), v.looseObject({})]), []),
	exporters: v.optional(v.looseObject({ telegram: v.optional(v.looseObject({})) }), {})
});

/**
 * A preset is a detector without what each installation chooses for itself: its name, its
 * cameras, whom it alerts and which AI it asks.
 */
function presetSettings(input: unknown): Pick<DetectorPreset, 'detector' | 'telegram'> {
	const parsed = v.safeParse(presetShape, input);
	if (!parsed.success || Array.isArray(input))
		throw new UserError('A preset must contain a detector configuration.');
	const { vlm, exporters, ...settings } = parsed.output;
	const { telegram, ...others } = exporters;
	if (telegram && 'recipient' in telegram)
		throw new UserError('Telegram settings in a preset leave out the recipient.');
	// The camera and the recipient are only for this check of the settings.
	const detector = normalizeDetector({
		...settings,
		cameras: { camera: {} },
		// Up to version 1.0 a question without a connection said so with an empty key.
		vlm: [vlm]
			.flat()
			.map(({ key, ...question }) => (key == null ? question : { key, ...question })),
		exporters: telegram ? { ...others, telegram: { ...telegram, recipient: 'recipient' } } : others
	});
	detector.cameras = {};
	detector.exporters.telegram = [];
	return { detector, ...(telegram && { telegram }) };
}

/**
 * What an identity preset sets: `individuals` of the settings for one kind, and under `detector`
 * the detector that follows them, as a detector preset holds one.
 */
function identitySettings(input: unknown): Omit<IdentityPreset, 'id' | 'name'> {
	const { individuals: settings, detector, ...other } = (input ?? {}) as Record<string, unknown>;
	if (settings == null || Object.keys(other).length)
		throw new UserError(
			'An identity preset holds "individuals" and, when it brings one, "detector".'
		);
	const kinds = Object.entries(
		normalizeConfig({ cameras: {}, detectors: {}, individuals: settings }).individuals
	);
	if (kinds.length !== 1) throw new UserError('An identity preset is for one kind of individual.');
	const [[kind, individuals]] = kinds;
	if (detector === undefined) return { kind, individuals };
	const brought = presetSettings(detector).detector;
	if (!brought.yolo?.tracking || brought.yolo.task !== 'segment')
		throw new UserError(
			'The detector of an identity preset follows and outlines: "tracking": true and "task": "segment".'
		);
	return { kind, individuals, detector: { ...brought, kind } };
}

const words = v.object({
	one: v.string(),
	many: v.string(),
	tasks: v.record(v.string(), v.string())
});
const kindShape = v.object({
	presets: v.record(v.string(), v.array(v.string())),
	words: v.objectWithRest({ en: words }, words)
});

function kindSettings(input: unknown): Omit<KindPreset, 'id' | 'name'> {
	const { success, output, issues } = v.safeParse(kindShape, input);
	if (success) return output;
	const fields = new Set(issues.map((issue) => v.getDotPath(issue) ?? '(root)'));
	throw new UserError(/* @wc-ignore */ `${[...fields].join(', ')} is missing or invalid.`);
}

/** A preset named after its file, with what `settings` reads from the file. */
function fromFile<T>(file: string, input: unknown, settings: (input: unknown) => T) {
	const id = path.basename(file, '.json');
	try {
		return { id, name: readableName(id), ...settings(input) };
	} catch (cause) {
		if (!(cause instanceof UserError)) throw cause;
		throw new UserError(`Invalid preset "${file}": ${cause.message}`, { cause });
	}
}

/**
 * A preset that does not say which kind of individual it is about, or what its alerts tell of one,
 * gets that from the kind: the published presets are also read by version 1.0, which refuses what
 * it does not know.
 */
export function presetFromFile(file: string, input: unknown): DetectorPreset {
	const { detector, ...preset } = fromFile(file, input, presetSettings);
	return { ...preset, detector: { ...aboutPreset(preset.id), ...detector } };
}
export const identityFromFile = (file: string, input: unknown): IdentityPreset =>
	fromFile(file, input, identitySettings);
/** What the application knows of the kind that the file is named after. */
export const kindFromFile = (file: string, input: unknown): KindPreset =>
	fromFile(file, input, kindSettings);

type Settings = Record<string, unknown>;

const isSettings = (value: unknown): value is Settings =>
	typeof value === 'object' && value !== null && !Array.isArray(value);

/** The settings with others laid over them, which need to hold only what they change. */
const laidOver = (settings: Settings, over: Settings): Settings => ({
	...settings,
	...Object.fromEntries(
		Object.entries(over).map(([key, value]) => {
			const own = settings[key];
			return [key, isSettings(own) && isSettings(value) ? laidOver(own, value) : value];
		})
	)
});

/** The files of one folder in order, the file of a mode laid over that of its preset. */
export function completePresets(files: Settings): [file: string, input: unknown][] {
	return Object.entries(files)
		.sort(([a], [b]) => a.localeCompare(b, 'en'))
		.map(([file, input]) => {
			const preset = files[file.replace(/\.[^./\\]+\.json$/, '.json')];
			return [file, isSettings(preset) && isSettings(input) ? laidOver(preset, input) : input];
		});
}

async function readPresetFile(file: string): Promise<unknown> {
	let contents: string;
	try {
		contents = await readFile(file, 'utf8');
	} catch (cause) {
		throw new UserError(`Could not read preset file "${file}".`, { cause });
	}
	try {
		return JSON.parse(contents);
	} catch (cause) {
		if (!(cause instanceof SyntaxError)) throw cause;
		throw new UserError(`Preset file "${file}" is not valid JSON.`, { cause });
	}
}

/** The presets in the files of a folder, by file name. */
export function presetsFromFiles<T = DetectorPreset>(
	files: Record<string, unknown>,
	read = presetFromFile as (file: string, input: unknown) => T
): T[] {
	return completePresets(files).map(([file, input]) => read(file, input));
}

/** The presets in a folder: detector presets, or identity presets with `identityFromFile`. */
export async function loadPresets<T = DetectorPreset>(
	directory: string,
	read = presetFromFile as (file: string, input: unknown) => T
): Promise<T[]> {
	let entries;
	try {
		entries = await readdir(directory, { withFileTypes: true });
	} catch (cause) {
		throw new UserError(`Could not read preset folder "${directory}".`, { cause });
	}
	const files = entries
		.filter((entry) => entry.isFile() && entry.name.endsWith('.json'))
		.map((entry) => path.join(directory, entry.name));
	const inputs = await Promise.all(files.map(readPresetFile));
	return presetsFromFiles(Object.fromEntries(files.map((file, i) => [file, inputs[i]])), read);
}
