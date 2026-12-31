import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
	choosePreset,
	detectorClasses,
	lookingFor,
	newDetector,
	withArea,
	type Area,
	type PresetChange
} from '../src/lib/detector-editor.ts';
import type { DetectorConfig } from '../src/lib/schema.ts';
import { detectorOn } from './support/configuration.ts';

/** A detector as a preset gives it. */
const preset = (id: string, changes: Partial<DetectorConfig> = {}) =>
	detectorOn([], {
		detection: { interval: 2 },
		yolo: { model: `${id}.pt` },
		vlm: [{ prompt: `Is it ${id}?`, strategy: 'VIDEO' }],
		exporters: { disk: [{ directory: id }], telegram: [], webhook: [], alarm: false },
		preset: { id, version: 'version' },
		...changes
	});
const visitors = preset('visitors');
const change = (detector: DetectorConfig, options: Partial<PresetChange> = {}): PresetChange => ({
	detector,
	added: true,
	presets: [
		{ id: 'visitors', name: 'Visitors' },
		{ id: 'deliveries', name: 'Deliveries' }
	],
	names: ['Visitors'],
	...options
});

test('a preset fills in a new detector and keeps the cameras and alerts that were chosen', () => {
	const detector = {
		...newDetector(),
		cameras: { gate: {}, yard: {} },
		exporters: {
			...newDetector().exporters,
			telegram: [{ recipient: 'recipient-1' }],
			alarm: true
		}
	};
	const before = structuredClone(detector);
	const chosen = choosePreset(visitors, change(detector));
	assert.deepEqual(chosen, {
		...visitors,
		name: 'Visitors (2)',
		preset: { id: 'visitors', version: 'version', auto_update: true },
		cameras: detector.cameras,
		exporters: { ...detector.exporters, disk: [{ directory: 'visitors' }] }
	});
	assert.deepEqual(detector, before);
});

test('another preset or mode renames a name that a preset gave, never one that was typed', () => {
	const first = choosePreset(visitors, change(newDetector()));
	const again = choosePreset(preset('deliveries'), change(first));
	assert.equal(again.name, 'Deliveries');
	const seldom = preset('deliveries', {
		detection: { interval: 10 },
		preset: { id: 'deliveries', mode: 'low-power', version: 'version' }
	});
	const lowPower = choosePreset(seldom, change(again));
	assert.equal(lowPower.name, 'Deliveries');
	assert.equal(lowPower.detection.interval, 10);
	assert.equal(lowPower.preset?.mode, 'low-power');
	const typed = choosePreset(visitors, change({ ...first, name: 'North gate' }));
	assert.equal(typed.name, 'North gate');
	// A preset that is not in the list, such as a local one that is gone, gives no name.
	assert.equal(choosePreset(preset('gone'), change(newDetector())).name, '');
});

test('a saved detector keeps its delivery and its choice of updates with another preset', () => {
	const saved = {
		...visitors,
		name: 'Gate',
		cameras: { gate: {} },
		preset: { ...visitors.preset!, auto_update: false },
		exporters: {
			disk: [{ directory: 'custom' }],
			telegram: [{ recipient: 'recipient-1', include_video: false }],
			webhook: [{ url: 'https://example.test' }],
			alarm: false
		}
	};
	const chosen = choosePreset(preset('deliveries'), change(saved, { added: false }));
	assert.deepEqual(chosen.exporters, saved.exporters);
	assert.equal(chosen.yolo?.model, 'deliveries.pt');
	assert.equal(chosen.preset?.auto_update, false);
});

test('the question of a preset goes to the connection in use, or to the one suggested', () => {
	const connection = (detector: DetectorConfig, suggested?: string) =>
		choosePreset(preset('deliveries'), change(detector, { suggested })).vlm[0].connection;
	assert.equal(connection(newDetector()), undefined);
	assert.equal(connection(newDetector(), 'connection-1'), 'connection-1');
	const asking = { ...visitors, vlm: [{ prompt: 'Old?', connection: 'connection-2' }] };
	assert.equal(connection(asking), 'connection-2');
	assert.equal(connection(asking, 'connection-1'), 'connection-2');
	const silent = choosePreset(preset('silent', { vlm: [] }), change(asking));
	assert.deepEqual(silent.vlm, []);
});

/** A preset whose model has these classes, with those that are off to begin with. */
const signs = (classes: string[], classes_off?: string[]) =>
	preset('calving', {
		yolo: {
			model: 'calving.pt',
			confidence: Object.fromEntries(classes.map((name) => [name, 0.5]))
		},
		...(classes_off && { classes_off })
	});

test('a detector has the classes that its settings name and that start its events', () => {
	assert.deepEqual(detectorClasses(signs(['legs', 'calf'])), ['legs', 'calf']);
	const yolo = { model: 'cows.pt', confidence: { cow: 0.3, calf: 0.5 } };
	const classes = (changes: object) =>
		detectorClasses(preset('cows', { yolo: { ...yolo, ...changes } }));
	assert.deepEqual(classes({ tracking: { cow: true } }), ['calf']);
	assert.deepEqual(classes({ tracking: true }), []);
	assert.deepEqual(classes({ confidence: 0.5 }), []);
	assert.deepEqual(detectorClasses(newDetector()), []);
});

test('what a person switched off or on stays with a newer preset, and a new class begins as that has it', () => {
	const chosen = (detector: DetectorConfig, newer: DetectorConfig) =>
		choosePreset(newer, change(detector)).classes_off;
	const first = choosePreset(signs(['tail', 'legs', 'calf'], ['tail']), change(newDetector()));
	assert.deepEqual(first.classes_off, ['tail']);
	const own = lookingFor(lookingFor(first, 'calf', false), 'tail', true);
	assert.deepEqual(own.classes_off, ['calf']);
	const newer = signs(['tail', 'legs', 'head', 'calf'], ['tail', 'head']);
	assert.deepEqual(chosen(own, newer), ['head', 'calf']);
	const all = lookingFor(own, 'calf', true);
	assert.ok(!('classes_off' in all));
	assert.deepEqual(chosen(all, newer), ['head']);
	// A detector that would look for nothing any more begins again as the preset has it.
	assert.deepEqual(chosen(own, signs(['calf', 'tail'], ['tail'])), ['calf']);
	assert.equal(chosen(own, signs(['calf'])), undefined);
});

test('a camera is watched within three corners or more, and whole with fewer', () => {
	const area: Area = [
		[0, 0],
		[1, 0],
		[1, 1]
	];
	const watched = withArea({ gate: {}, yard: {} }, 'gate', area);
	assert.deepEqual(watched, { gate: { area }, yard: {} });
	assert.deepEqual(withArea(watched, 'gate', area.slice(1)), { gate: {}, yard: {} });
});
