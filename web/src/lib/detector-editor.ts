import { askThrough } from './ai-check.ts';
import { uniqueName } from './configuration.ts';
import type { DetectorConfig, PresetInfo, Watched } from './schema.ts';

/** Corners as fractions of the picture's width and height. */
export type Area = [number, number][];

/** The cameras with this one watched in this area; fewer than three corners watch it whole. */
export function withArea(watched: Watched, camera: string, area: Area): Watched {
	const part = area.length >= 3 ? { area: area as Watched[string]['area'] } : {};
	return { ...watched, [camera]: part };
}

/**
 * The classes that start events of a detector, as far as its settings name them: a model has them
 * all without a confidence per class, and then there is nothing here to choose from.
 */
export function detectorClasses({ yolo }: Pick<DetectorConfig, 'yolo'>): string[] {
	const { confidence, tracking } = yolo ?? {};
	if (typeof confidence !== 'object') return [];
	const followed = (name: string) => (typeof tracking === 'object' ? tracking[name] : tracking);
	return Object.keys(confidence).filter((name) => !followed(name));
}

/** The detector that looks for all of its classes but these. */
export function without(detector: DetectorConfig, classes: string[]): DetectorConfig {
	const { classes_off: _, ...looking } = detector;
	return classes.length ? { ...looking, classes_off: classes } : looking;
}

const isOff = ({ classes_off }: DetectorConfig, name: string) => !!classes_off?.includes(name);

/** The detector that looks for this one of its classes, or no longer does. */
export function lookingFor(detector: DetectorConfig, name: string, on: boolean): DetectorConfig {
	const classes = detectorClasses(detector);
	return without(
		detector,
		classes.filter((other) => (other === name ? !on : isOff(detector, other)))
	);
}

/**
 * Which of these `classes` of a preset are off for a detector that gets its settings: those that
 * were off among the ones it `knew`, and of the others those that the preset has off.
 */
export function classesOff(
	detector: DetectorConfig,
	preset: DetectorConfig,
	knew = detectorClasses(detector),
	classes = detectorClasses(preset)
): string[] {
	const off = classes.filter((name) => isOff(knew.includes(name) ? detector : preset, name));
	return off.length < classes.length ? off : (preset.classes_off ?? []);
}

/** Whether any setting that its preset gave was changed since, for detection or in an alert. */
export function changedSince({ preset, exporters }: DetectorConfig): boolean {
	const given = Object.entries(preset?.telegram ?? {});
	return (
		!!preset?.original ||
		exporters.telegram.some(({ recipient: _, ...alert }) => {
			const own: Record<string, unknown> = alert;
			// An alert with only a recipient is new: it gets what the preset gives when it is saved.
			return Object.keys(own).length > 0 && given.some(([key, value]) => own[key] !== value);
		})
	);
}

/** A detector before a preset is chosen for it. It records what it sees. */
export function newDetector(): DetectorConfig {
	return {
		name: '',
		cameras: {},
		detection: {},
		vlm: [],
		exporters: { disk: [{}], telegram: [], webhook: [], alarm: false }
	};
}

/** What a preset is chosen for: the detector being edited, and what there is beside it. */
export interface PresetChange {
	detector: DetectorConfig;
	/** Whether it is new, so that the preset also says what it records. */
	added: boolean;
	presets: PresetInfo[];
	/** The names of the other detectors. */
	names: string[];
	/** The AI connection to ask the preset's question through, when none is in use. */
	suggested?: string;
}

/**
 * The detector after choosing a preset or one of its modes. It has the preset's settings and
 * question and, unless a person typed another, its name; its cameras, its alerts and the classes
 * that were switched on or off stay.
 */
export function choosePreset(
	preset: DetectorConfig,
	{ detector, added, presets, names, suggested }: PresetChange
): DetectorConfig {
	const nameOf = ({ preset }: DetectorConfig) => {
		const name = presets.find(({ id }) => id === preset?.id)?.name;
		return name && uniqueName(name, names);
	};
	const { exporters } = detector;
	const chosen: DetectorConfig = {
		...without(preset, classesOff(detector, preset)),
		name:
			detector.name && detector.name !== nameOf(detector)
				? detector.name
				: (nameOf(preset) ?? detector.name),
		preset: preset.preset && {
			...preset.preset,
			auto_update: detector.preset?.auto_update ?? true
		},
		cameras: detector.cameras,
		exporters: {
			...(added ? preset.exporters : exporters),
			telegram: exporters.telegram,
			alarm: exporters.alarm
		}
	};
	const connection = detector.vlm[0]?.connection ?? suggested;
	return connection ? askThrough(chosen, connection) : chosen;
}
