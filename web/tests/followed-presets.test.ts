import assert from 'node:assert/strict';
import { readFile, stat } from 'node:fs/promises';
import { test } from 'node:test';
import type { DetectorConfig } from '../src/lib/schema.ts';
import { newerPresets, presetVersion } from '../src/lib/server/configuration/followed-presets.ts';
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
	const presets = await readTestPresets();
	const calving = presets.find(({ id }) => id === 'calving-catcher')!.detector;
	const tail = calving.vlm.find(({ classes }) => classes?.includes('tail_up'));
	// As it was before it could look for a raised tail.
	const { classes_off: _, ...before } = structuredClone(calving);
	delete (before.yolo!.confidence as Record<string, number>).tail_up;
	const asked = { prompt: 'Own question?', connection: 'connection-1' };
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

test('the question that Calving Catcher asked about every sign makes way for one about each', async (t) => {
	const { store } = await settingsStore(t);
	for (const name of ['Gemini', 'Own computer'])
		await store.saveConnection({
			connection: { name, model: 'gemini/gemini-3.5-flash', key: 'key' }
		});
	const { preset } = await addMonitoredCamera(store, pen, 'calving-catcher').then(() =>
		saved(store)
	);
	const presets = await readTestPresets();
	const [waterbag, coming, calf, tail] = presets.find(({ id }) => id === 'calving-catcher')!
		.detector.vlm;
	const former = {
		prompt:
			'Does the footage show visible signs of a cow giving birth: a water bag, calf legs, head or body emerging, or a newly born calf beside the cow? Set detected to true only when such a sign is visible.',
		strategy: 'IMAGE' as const
	};
	const [first, second] = [{ connection: 'connection-1' }, { connection: 'connection-2' }];
	const image = { strategy: 'IMAGE' };
	await change(store, { preset, vlm: [{ ...former, ...first }, { ...former, ...second }, tail] });

	assert.deepEqual(await store.followPresets(presets), ['Calving pen']);
	assert.deepEqual((await saved(store)).vlm, [
		...[waterbag, coming, calf].map((question) => ({ ...question, ...image, ...first })),
		...[waterbag, coming, calf].map((question) => ({ ...question, ...image, ...second })),
		tail
	]);
	assert.deepEqual(await store.followPresets(presets), []);

	// A preset without such questions, as one of an installation's own, leaves it.
	const { vlm } = await change(store, { preset, vlm: [former] });
	const plain = presets.map((other) => ({
		...other,
		detector: { ...other.detector, vlm: [former] }
	}));
	assert.deepEqual(await store.followPresets(plain), []);
	assert.deepEqual((await saved(store)).vlm, vlm);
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

	// Changed Telegram settings alone are followed, over what the preset set before.
	calving.telegram = { include_video: true, alert_every: 3 };
	assert.deepEqual(await newer(store, presets), ['calving-catcher']);
	assert.deepEqual(await store.followPresets(presets), ['Calving pen']);
	assert.deepEqual(await alerts('detector-1'), [
		{ recipient: 'recipient-1', include_video: true, include_image: true, alert_every: 3 }
	]);
	assert.deepEqual(await alerts('detector-2'), [{ recipient: 'recipient-1' }]);
	assert.deepEqual(await newer(store, presets), []);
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

test('a name, other cameras or other delivery keep the preset; other detection settings end it', async (t) => {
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
	const tuned = await change(store, { yolo: { ...yolo!, confidence: 0.7 } });
	const { preset: ended, ...rest } = chosen;
	assert.deepEqual(tuned, { ...rest, yolo: { ...yolo, confidence: 0.7 } });
	const { presets } = await presetsWithNewModel();
	assert.deepEqual(await store.followPresets(presets), []);
	// A preset that is gone leaves its detectors as they are.
	await change(store, { yolo, preset });
	assert.deepEqual(await store.followPresets(presets.filter(({ id }) => id !== preset!.id)), []);
});

test('settings tuned in config.json itself stop following a preset', async (t) => {
	const { files, store } = await settingsStore(t);
	await addMonitoredCamera(store, barn, 'cow-catcher');
	const config = JSON.parse(await readFile(files.config, 'utf8'));
	config.detectors['detector-1'].yolo.confidence = 0.7;
	await writeJson(files.config, config);
	const { presets } = await presetsWithNewModel();
	assert.equal((await saved(store)).preset, undefined);
	assert.deepEqual(await store.followPresets(presets), []);
	assert.equal((await saved(store)).yolo?.confidence, 0.7);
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
