import assert from 'node:assert/strict';
import { readFile, stat, writeFile } from 'node:fs/promises';
import { test } from 'node:test';
import { changedSince, choosePreset } from '../src/lib/detector-editor.ts';
import type { DetectorConfig } from '../src/lib/schema.ts';
import {
	fromPreset,
	newerPresets,
	presetVersion
} from '../src/lib/server/configuration/followed-presets.ts';
import { ConfigurationStore } from '../src/lib/server/configuration/store.ts';
import { writeJson } from '../src/lib/server/json-file.ts';
import {
	addMonitoredCamera,
	detectorOn,
	readTestPresets,
	settingsStore
} from './support/configuration.ts';

const barn = { name: 'Barn', source: 'rtsp://camera.local/first' };
const pen = { name: 'Calving pen', source: 'rtsp://camera.local/second' };

const saved = async (store: ConfigurationStore, id = 'detector-1') =>
	(await store.read()).detectors[id];
const newer = async (store: ConfigurationStore, presets: Parameters<typeof newerPresets>[1]) =>
	newerPresets(await store.read(), presets).map(({ id }) => id);

/** Saves a detector with these changes. */
async function change(store: ConfigurationStore, changes: Partial<DetectorConfig>) {
	const detector = { ...(await saved(store)), ...changes };
	await store.saveDetector({ id: 'detector-1', detector });
	return saved(store);
}

/** Changes a detector as the Advanced page does. */
async function edit(store: ConfigurationStore, change: (detector: DetectorConfig) => void) {
	const opened = await store.read();
	const config = structuredClone(opened);
	change(config.detectors['detector-1']);
	await store.replace(config, opened);
	return saved(store);
}

/** The bundled presets after a release that brought a newer Cow Catcher model. */
async function presetsWithNewModel() {
	const presets = await readTestPresets();
	const preset = presets.find(({ id }) => id === 'cow-catcher')!.detector;
	preset.yolo = {
		...preset.yolo,
		model: 'https://models.example.test/cowcatcherV18.pt',
		imgsz: 800
	};
	return { presets, preset };
}

test('a detector that follows a preset takes its new model and keeps what the person chose', async (t) => {
	const { files, store } = await settingsStore(t);
	const { camera } = await addMonitoredCamera(store, barn, 'cow-catcher');
	const other = await addMonitoredCamera(store, pen, 'calving-catcher');
	await store.saveRecipient({
		recipient: { name: 'Phone', token: 'fixture-token', chat: '123' },
		received: true
	});
	await store.saveConnection({ connection: { model: 'gemini/gemini-3.5-flash', key: 'key' } });
	const area: DetectorConfig['cameras'][string]['area'] = [
		[0, 0],
		[0.5, 0],
		[0.5, 1]
	];
	const before = await change(store, {
		cameras: { [camera]: {}, [other.camera]: { area } },
		exporters: {
			disk: [],
			webhook: [],
			alarm: false,
			telegram: [{ recipient: 'recipient-1', alert_every: 2 }]
		},
		vlm: [{ prompt: 'Is a cow mounting?', strategy: 'VIDEO', connection: 'connection-1' }]
	});
	const calving = await saved(store, other.detector);
	const { presets, preset } = await presetsWithNewModel();
	assert.deepEqual(await newer(store, presets), ['cow-catcher']);

	assert.deepEqual(await store.followPresets(presets), ['Barn']);
	assert.deepEqual(await newer(store, presets), []);
	assert.deepEqual(await saved(store), {
		...before,
		yolo: preset.yolo,
		preset: { ...before.preset, version: presetVersion(preset) }
	});
	assert.deepEqual(await saved(store, other.detector), calving);

	// The next start finds nothing to do and does not replace the file.
	const { ino } = await stat(files.config);
	assert.deepEqual(await new ConfigurationStore(files).followPresets(presets), []);
	assert.equal((await stat(files.config)).ino, ino);
});

test('a class that a preset gets begins as the preset has it, with its own question', async (t) => {
	const { store } = await settingsStore(t);
	await store.saveConnection({ connection: { model: 'gemini/gemini-3.5-flash', key: 'key' } });
	const general = { prompt: 'Is she calving?' };
	const tail = { classes: ['tail_up'], prompt: 'Is her tail raised?' };
	const presets = await readTestPresets();
	const calving = presets.find(({ id }) => id === 'calving-catcher')!.detector;
	calving.vlm = [general, tail];
	// As it was before it could look for a raised tail.
	const { classes_off: _, ...before } = structuredClone(calving);
	delete (before.yolo!.confidence as Record<string, number>).tail_up;
	const asked = { ...general, prompt: 'Own question?', connection: 'connection-1' };
	const barnCamera = await store.saveCamera(barn);
	await store.saveDetector({
		detector: {
			...before,
			name: 'Calving',
			cameras: { [barnCamera]: {} },
			classes_off: ['calf'],
			vlm: [asked],
			preset: { id: 'calving-catcher', version: presetVersion(before) }
		}
	});

	assert.deepEqual(await store.followPresets(presets), ['Calving']);
	const followed = await saved(store);
	assert.deepEqual(followed.yolo, calving.yolo);
	assert.deepEqual(followed.classes_off, ['tail_up', 'calf']);
	assert.deepEqual(followed.vlm, [asked, { ...tail, connection: 'connection-1' }]);

	// What a person then switches on, or no longer asks, is not brought back.
	const { classes_off: __, ...looking } = await change(store, { vlm: [asked] });
	await store.saveDetector({ id: 'detector-1', detector: looking });
	assert.deepEqual(await store.followPresets(presets), []);
	assert.deepEqual(await saved(store), looking);
});

test('AI is no longer asked when the preset has no question any more', async (t) => {
	const { store } = await settingsStore(t);
	await store.saveConnection({ connection: { model: 'gemini/gemini-3.5-flash', key: 'key' } });
	await addMonitoredCamera(store, pen, 'calving-catcher');
	const { preset } = await saved(store);
	const vlm = [{ prompt: 'Is she calving?', connection: 'connection-1' }];
	const presets = await readTestPresets();
	await change(store, { vlm, preset: { ...preset!, auto_update: false } });
	assert.deepEqual(await store.followPresets(presets), []);

	await change(store, { vlm, preset });
	assert.deepEqual(await store.followPresets(presets), ['Calving pen']);
	assert.deepEqual((await saved(store)).vlm, []);
	assert.deepEqual(await store.followPresets(presets), []);
});

test('a detector in one of its preset’s modes follows that mode', async (t) => {
	const { store } = await settingsStore(t);
	await addMonitoredCamera(store, pen, 'calving-catcher.low-power');
	const presets = await readTestPresets();
	// The preset itself looks more often, and that is not something to take.
	assert.deepEqual(await newer(store, presets), []);
	const lowPower = presets.find(({ id }) => id === 'calving-catcher.low-power')!.detector;
	lowPower.yolo = { ...lowPower.yolo!, model: 'https://models.example.test/calvingV9.pt' };
	assert.deepEqual(await newer(store, presets), ['calving-catcher.low-power']);
	assert.deepEqual(await store.followPresets(presets), ['Calving pen']);
	const followed = await saved(store);
	assert.equal(followed.yolo?.model, lowPower.yolo.model);
	assert.equal(followed.detection.interval, 5);
	assert.deepEqual(followed.preset, {
		id: 'calving-catcher',
		mode: 'low-power',
		version: presetVersion(lowPower)
	});
});

test('a preset’s Telegram settings replace the defaults in the alerts of detectors that follow it', async (t) => {
	const { store } = await settingsStore(t);
	const presets = await readTestPresets();
	const calving = presets.find(({ id }) => id === 'calving-catcher')!;
	calving.telegram = { include_video: false, include_image: true };
	const { camera } = await addMonitoredCamera(store, pen, 'calving-catcher');
	await store.saveDetector({ detector: detectorOn([camera], { name: 'Own' }) }, presets);
	await store.saveRecipient(
		{
			recipient: { name: 'Group', token: 'group-token', chat: '456' },
			detectors: ['detector-1', 'detector-2'],
			received: true
		},
		presets
	);
	const alerts = async (id: string) => (await saved(store, id)).exporters.telegram;
	assert.deepEqual(await alerts('detector-1'), [
		{ recipient: 'recipient-1', include_video: false, include_image: true }
	]);
	assert.deepEqual(await alerts('detector-2'), [{ recipient: 'recipient-1' }]);

	// Changed Telegram settings alone are followed, and what the preset no longer sets goes.
	calving.telegram = { include_video: true, alert_every: 3 };
	assert.deepEqual(await newer(store, presets), ['calving-catcher']);
	assert.deepEqual(await store.followPresets(presets), ['Calving pen']);
	assert.deepEqual(await alerts('detector-1'), [
		{ recipient: 'recipient-1', include_video: true, alert_every: 3 }
	]);
	assert.deepEqual(await alerts('detector-2'), [{ recipient: 'recipient-1' }]);
	assert.deepEqual(await newer(store, presets), []);
});

test('a Telegram setting that was changed stays, and all others follow the preset', async (t) => {
	const { store } = await settingsStore(t);
	const presets = await readTestPresets();
	const calving = presets.find(({ id }) => id === 'calving-catcher')!;
	calving.telegram = { include_video: false, include_plot: true };
	await addMonitoredCamera(store, pen, 'calving-catcher');
	const alertTo = (name: string, chat: string) =>
		store.saveRecipient(
			{ recipient: { name, token: 'token', chat }, detectors: ['detector-1'], received: true },
			presets
		);
	await alertTo('Group', '456');
	const chosen = await saved(store);
	assert.deepEqual(chosen.preset?.telegram, calving.telegram);
	assert.equal(changedSince(chosen), false);

	const group = { recipient: 'recipient-1', include_video: true, include_plot: true, timeout: 60 };
	const changed = await edit(store, ({ exporters }) => {
		exporters.telegram = [group];
	});
	assert.equal(changedSince(changed), true);
	assert.deepEqual(await store.followPresets(presets), []);
	await store.saveDetector({ id: 'detector-1', detector: { ...changed, name: 'Pen' } }, presets);
	assert.deepEqual((await saved(store)).exporters.telegram, [group]);

	// Who is alerted from now on gets what the preset gives.
	await alertTo('Phone', '123');
	calving.telegram = { include_video: false, include_plot: false, alert_every: 2 };
	assert.deepEqual(await store.followPresets(presets), ['Pen']);
	const followed = await saved(store);
	assert.deepEqual(followed.exporters.telegram, [
		{ ...group, include_plot: false, alert_every: 2 },
		{ recipient: 'recipient-2', ...calving.telegram }
	]);
	assert.deepEqual(await newer(store, presets), []);

	// Choosing the preset again undoes the change and leaves what the preset does not set.
	const again = choosePreset(fromPreset(calving, { id: calving.id }), {
		detector: followed,
		added: false,
		presets: [],
		names: []
	});
	assert.equal(changedSince(again), false);
	await store.saveDetector({ id: 'detector-1', detector: again }, presets);
	const [first] = (await saved(store)).exporters.telegram;
	assert.deepEqual(first, { ...group, ...calving.telegram });
});

test('alerts from before the Telegram settings of a preset were noted take them once', async (t) => {
	const { store } = await settingsStore(t);
	const presets = await readTestPresets();
	const calving = presets.find(({ id }) => id === 'calving-catcher')!;
	calving.telegram = { include_video: false };
	await addMonitoredCamera(store, pen, 'calving-catcher');
	await store.saveRecipient({
		recipient: { name: 'Group', token: 'token', chat: '456' },
		detectors: ['detector-1'],
		received: true
	});
	const alert = { recipient: 'recipient-1', alert_every: 2 };
	const before = await edit(store, ({ exporters }) => {
		exporters.telegram = [{ ...alert, include_video: true }];
	});
	assert.equal(before.preset?.telegram, undefined);
	assert.deepEqual(await store.followPresets(presets), ['Calving pen']);
	const { preset, exporters } = await saved(store);
	assert.deepEqual(exporters.telegram, [{ ...alert, include_video: false }]);
	assert.deepEqual(preset, { ...before.preset, telegram: { include_video: false } });
	assert.deepEqual(await store.followPresets(presets), []);
});

test('a detector whose automatic updates are switched off keeps its model until they are on again', async (t) => {
	const { store } = await settingsStore(t);
	await addMonitoredCamera(store, barn, 'cow-catcher');
	const { yolo, preset: followed } = await saved(store);
	await change(store, { preset: { ...followed!, auto_update: false } });
	const { presets, preset } = await presetsWithNewModel();
	assert.deepEqual(await newer(store, presets), []);
	assert.deepEqual(await store.followPresets(presets), []);
	assert.deepEqual((await saved(store)).yolo, yolo);

	await change(store, { preset: followed });
	assert.deepEqual(await store.followPresets(presets), ['Barn']);
	assert.deepEqual((await saved(store)).yolo, preset.yolo);
});

test('a name, other cameras or other delivery keep the preset; a model of its own ends it', async (t) => {
	const { store } = await settingsStore(t);
	const { camera } = await addMonitoredCamera(store, barn, 'cow-catcher');
	const { preset, yolo, exporters } = await saved(store);
	const other = await store.saveCamera(pen);
	const chosen = await change(store, {
		name: 'Entrance',
		cameras: { [camera]: {}, [other]: {} },
		exporters: { ...exporters, disk: [{ directory: 'entrance', strategy: 'ALL' }] }
	});
	assert.deepEqual(chosen.preset, preset);
	const own = { ...yolo!, model: 'https://models.example.test/own.pt' };
	const { preset: ended, ...rest } = chosen;
	assert.deepEqual(await change(store, { yolo: own }), { ...rest, yolo: own });
	const { presets } = await presetsWithNewModel();
	assert.deepEqual(await store.followPresets(presets), []);
	// A preset that is gone leaves its detectors as they are.
	await change(store, { yolo, preset });
	assert.deepEqual(await store.followPresets(presets.filter(({ id }) => id !== preset!.id)), []);
});

test('a detection setting that was changed stays, and all others follow the preset', async (t) => {
	const { files, store } = await settingsStore(t);
	await addMonitoredCamera(store, barn, 'cow-catcher');
	const { yolo, preset: chosen } = await saved(store);
	const changed = await edit(store, ({ yolo, detection }) => {
		yolo!.confidence = 0.8;
		yolo!.cooldown = 60;
		delete yolo!.time_max;
		detection.interval = 0.5;
	});
	assert.deepEqual(changed.preset, {
		...chosen,
		original: {
			yolo: { confidence: 0.88, cooldown: null, time_max: 50 },
			detection: { interval: 0.2 }
		}
	});

	const { presets, preset } = await presetsWithNewModel();
	Object.assign(preset.yolo!, { confidence: 0.6, timeout: 9 });
	assert.deepEqual(await store.followPresets(presets), ['Barn']);
	const { time_max, ...others } = preset.yolo!;
	const followed = await saved(new ConfigurationStore(files));
	assert.deepEqual(followed.yolo, { ...others, confidence: 0.8, cooldown: 60 });
	assert.deepEqual(followed.detection, { interval: 0.5 });
	assert.deepEqual(followed.preset, {
		...chosen,
		version: presetVersion(preset),
		original: { yolo: { confidence: 0.6, cooldown: null, time_max }, detection: { interval: 0.2 } }
	});
	assert.deepEqual(await newer(store, presets), []);

	// What is given back its value follows the preset again.
	const restored = await edit(store, (detector) => {
		detector.yolo = structuredClone(preset.yolo);
		detector.detection = { interval: 0.2 };
	});
	assert.deepEqual(restored.preset, { ...chosen, version: presetVersion(preset) });
	preset.yolo!.confidence = 0.7;
	await store.followPresets(presets);
	assert.deepEqual((await saved(store)).yolo, preset.yolo);
	assert.notDeepEqual(preset.yolo, yolo);
});

test('a setting that was changed in config.json itself stays as well', async (t) => {
	const { files, store } = await settingsStore(t);
	await addMonitoredCamera(store, barn, 'cow-catcher');
	const write = async (setting: object) => {
		const config = JSON.parse(await readFile(files.config, 'utf8'));
		Object.assign(config.detectors['detector-1'].yolo, setting);
		await writeJson(files.config, config);
	};
	await write({ confidence: 0.7 });
	assert.deepEqual((await saved(store)).preset?.original, { yolo: { confidence: 0.88 } });
	// Again, by a person who had closed the application.
	await write({ timeout: 20 });
	const reopened = new ConfigurationStore(files);
	const { presets, preset } = await presetsWithNewModel();
	assert.deepEqual(await reopened.followPresets(presets), ['Barn']);
	const { yolo } = await saved(reopened);
	assert.deepEqual(yolo, { ...preset.yolo, confidence: 0.7, timeout: 20 });

	// Without settings that tell what the preset gave, nothing can say what was changed.
	await write({ timeout: 25, time_max: 40 });
	await writeFile(`${files.config}.last-valid`, 'damaged');
	const { preset: followed, ...own } = await saved(new ConfigurationStore(files));
	assert.equal(followed, undefined);
	assert.deepEqual(own.yolo, { ...yolo, timeout: 25, time_max: 40 });
});

test('a class that a preset loses goes with what was changed for it', async (t) => {
	const { store } = await settingsStore(t);
	await addMonitoredCamera(store, pen, 'calving-catcher');
	const { yolo } = await saved(store);
	const confidence = yolo!.confidence as Record<string, number>;
	await change(store, {
		yolo: {
			...yolo!,
			confidence: { ...confidence, legs: 0.5, head: 0.5 },
			cooldown: { ...(yolo!.cooldown as object), legs: 60 },
			include_trailing_time: 2
		},
		classes_off: ['calf']
	});
	const presets = await readTestPresets();
	const calving = presets.find(({ id }) => id === 'calving-catcher')!.detector;
	const renamed = JSON.parse(JSON.stringify(calving.yolo).replaceAll('"legs"', '"feet"'));
	calving.yolo = { ...renamed, model: 'https://models.example.test/calvingV12.pt' };
	assert.deepEqual(await store.followPresets(presets), ['Calving pen']);
	const followed = await saved(store);
	assert.deepEqual(followed.yolo, {
		...calving.yolo,
		confidence: { ...renamed.confidence, head: 0.5 },
		include_trailing_time: 2
	});
	assert.deepEqual(followed.classes_off, ['calf']);
	assert.deepEqual(await store.followPresets(presets), []);
});

test('classes stay on and off as they were when one confidence for all or a choice of classes was set', async (t) => {
	const { store } = await settingsStore(t);
	await addMonitoredCamera(store, pen, 'calving-catcher');
	await addMonitoredCamera(store, barn, 'general');
	const calving = await saved(store);
	await change(store, { yolo: { ...calving.yolo!, confidence: 0.5 }, classes_off: ['calf'] });
	const general = await saved(store, 'detector-2');
	const cows = { ...general.yolo!, confidence: { cow: 0.4, person: 0.6 } };
	await store.saveDetector({
		id: 'detector-2',
		detector: { ...general, yolo: cows, classes_off: ['person'] }
	});
	const presets = await readTestPresets();
	for (const { detector } of presets) detector.yolo!.imgsz = 960;
	assert.deepEqual(await store.followPresets(presets), ['Calving pen', 'Barn']);
	const followed = [await saved(store), await saved(store, 'detector-2')];
	assert.deepEqual(
		followed.map(({ yolo, classes_off }) => [yolo?.imgsz, yolo?.confidence, classes_off]),
		[
			[960, 0.5, ['calf']],
			[960, cows.confidence, ['person']]
		]
	);
	assert.deepEqual(await store.followPresets(presets), []);
});

test('the version of a preset does not depend on how the settings are written down', () => {
	// Settings hold this value from earlier releases. Computing it differently would make every
	// detector stop following its preset at the next update.
	const version = '708de73ca71ea031e1d8231926fd04f8ee4e690b8ff75f85f944227793b982bd';
	const detection = { interval: 1 };
	for (const detector of [
		detectorOn([], { yolo: { model: 'yolo11n.pt', confidence: 0.5 }, detection }),
		detectorOn(['barn'], {
			name: 'Another',
			vlm: [{ prompt: 'Is it there?', strategy: 'VIDEO' }],
			yolo: { confidence: 0.5, model: 'yolo11n.pt' },
			detection
		})
	])
		assert.equal(presetVersion(detector), version);
});

test('the preset sets the local check of events, and the question stays the installation’s', async (t) => {
	const { store } = await settingsStore(t);
	await addMonitoredCamera(store, barn, 'cow-catcher');
	const { vlm } = await change(store, { vlm: [{ prompt: 'Check the clip' }] });
	const presets = await readTestPresets();
	const rule = presets.find(({ id }) => id === 'cow-catcher')!.detector;
	rule.dino = { model: 'judge.onnx', mode: 'filter' };
	assert.deepEqual(await store.followPresets(presets), ['Barn']);
	const followed = await saved(store);
	assert.equal(followed.dino?.mode, 'filter');
	assert.deepEqual(followed.vlm, vlm);
	delete rule.dino;
	assert.deepEqual(await store.followPresets(presets), ['Barn']);
	assert.equal((await saved(store)).dino, undefined);
});
