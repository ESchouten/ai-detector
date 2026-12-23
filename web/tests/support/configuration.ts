import { readFileSync } from 'node:fs';
import path from 'node:path';
import type { TestContext } from 'node:test';
import { fileURLToPath } from 'node:url';
import { presetVersion } from '../../src/lib/server/configuration/followed-presets.ts';
import { loadPresets } from '../../src/lib/server/configuration/preset-files.ts';
import { ConfigurationStore } from '../../src/lib/server/configuration/store.ts';
import { normalizeConfig } from '../../src/lib/configuration.ts';
import type * as Input from '../../src/lib/generated/config.ts';
import type { Camera, DetectorConfig } from '../../src/lib/schema.ts';
import { temporaryDirectory } from './files.ts';

type StoreArguments = ConstructorParameters<typeof ConfigurationStore>;
type Runtime = NonNullable<StoreArguments[1]>;

const cowPreset = JSON.parse(
	readFileSync(new URL('../../../config/identity/cow.json', import.meta.url), 'utf8')
);

/** What a preset states for a reader, here of the four digits on an ear tag. */
export const readerRules = {
	size: 1600,
	pattern: '(\\d{4})\\d?',
	interval: 2,
	height_min: 24,
	reach: 2,
	finder_confidence: 0.1,
	confidence: 0.9,
	reads_min: 2,
	kept_max: 16
};

/** The Cow preset's `individuals` with a test's own settings, without its model and reader. */
export function cowIndividuals(changes: Partial<Input.IndividualsConfig> = {}) {
	const { model, readers, ...individuals } = structuredClone(cowPreset.individuals.cow);
	return { ...individuals, ...changes } as Input.IndividualsConfig;
}

/** Settings as they are read from a file that holds these. */
export const settings = (parts: Partial<Input.Config> = {}) =>
	normalizeConfig({ cameras: {}, detectors: {}, ...parts });

/** A detector as settings hold it, with what a test sets of it. */
export const detectorOn = (
	cameras: string[],
	changes: Partial<DetectorConfig> = {}
): DetectorConfig => ({
	name: 'Detector',
	detection: {},
	vlm: [],
	exporters: { disk: [], telegram: [], webhook: [], alarm: false },
	...changes,
	cameras: Object.fromEntries(cameras.map((id) => [id, {}]))
});

export function readTestPresets() {
	return loadPresets(fileURLToPath(new URL('../../../config/detector/', import.meta.url)));
}

/** A store over settings files in a folder of its own, which is removed after the test. */
export async function settingsStore(
	t: TestContext,
	runtime?: StoreArguments[1],
	language?: StoreArguments[2]
) {
	const directory = await temporaryDirectory(t, 'detector-settings-');
	const files = {
		config: path.join(directory, 'config.json'),
		app: path.join(directory, 'app.json')
	};
	return { directory, files, store: new ConfigurationStore(files, runtime, language) };
}

/** A detector runtime that notes each step the store asks of it; tests replace what they check. */
export function fakeRuntime(steps: Partial<Runtime> = {}) {
	const calls: string[] = [];
	const runtime: Runtime = {
		validate: async () => void calls.push('validate'),
		apply: async () => void calls.push('apply'),
		stop: async () => void calls.push('stop'),
		// Names are taken over at every save, with or without the other steps.
		rename: () => undefined,
		fail: () => void calls.push('fail'),
		...steps
	};
	return { calls, runtime };
}

/** Saves a camera and a detector of its name on it that follows this preset; gives their IDs. */
export async function addMonitoredCamera(
	store: ConfigurationStore,
	input: Pick<Camera, 'name' | 'source' | 'onvif'>,
	presetId: string
) {
	const camera = await store.saveCamera(input);
	const [id, mode] = presetId.split('.');
	const preset = (await readTestPresets()).find((preset) => preset.id === presetId)!.detector;
	const detector = await store.saveDetector({
		detector: {
			...preset,
			name: input.name,
			cameras: { [camera]: {} },
			preset: { id, mode, version: presetVersion(preset) }
		}
	});
	return { camera, detector };
}
