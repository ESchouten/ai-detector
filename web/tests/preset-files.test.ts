import assert from 'node:assert/strict';
import { mkdir, readFile, rm, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { test, type TestContext } from 'node:test';
import {
	identityFromFile,
	loadPresets,
	presetsFromFiles,
	readPresetChoices
} from '../src/lib/server/configuration/preset-files.ts';
import { presetFile } from '../src/lib/server/configuration/followed-presets.ts';
import { cowIndividuals, readerRules, readTestPresets } from './support/configuration.ts';
import { temporaryDirectory } from './support/files.ts';
import './support/kinds.ts';
import { UserError } from '../src/lib/user-error.ts';

const fixture = (t: TestContext) => temporaryDirectory(t, 'detector-presets-');

test('preset files supply sorted IDs and readable names without a separate registration file', async (t) => {
	const directory = await fixture(t);
	for (const name of ['yard_monitoring', 'cow-catcher', 'calving-catcher'])
		await writeFile(
			path.join(directory, `${name}.json`),
			JSON.stringify({ yolo: { model: 'custom.pt' } })
		);
	await writeFile(path.join(directory, 'README.md'), 'Instructions');
	await mkdir(path.join(directory, 'nested.json'));
	await writeFile(path.join(directory, 'nested.json', 'ignored.json'), '{}');
	assert.deepEqual(await readPresetChoices(() => loadPresets(directory)), {
		presets: [
			{ id: 'calving-catcher', name: 'Calving Catcher' },
			{ id: 'cow-catcher', name: 'Cow Catcher' },
			{ id: 'yard_monitoring', name: 'Yard Monitoring' }
		]
	});
});

test('a preset’s modes are chosen with it and named like presets, and a mode file alone is a preset', async (t) => {
	const directory = await fixture(t);
	for (const name of [
		'calving-catcher',
		'calving-catcher.low-power',
		'calving-catcher.night_watch',
		'yard.low-power'
	])
		await writeFile(
			path.join(directory, `${name}.json`),
			JSON.stringify({ yolo: { model: 'custom.pt' } })
		);
	assert.deepEqual(await readPresetChoices(() => loadPresets(directory)), {
		presets: [
			{
				id: 'calving-catcher',
				name: 'Calving Catcher',
				modes: [
					{ id: 'low-power', name: 'Low Power' },
					{ id: 'night_watch', name: 'Night Watch' }
				]
			},
			{ id: 'yard.low-power', name: 'Yard Low Power' }
		]
	});
	assert.equal(presetFile({ id: 'calving-catcher' }), 'calving-catcher');
	assert.equal(
		presetFile({ id: 'calving-catcher', mode: 'low-power' }),
		'calving-catcher.low-power'
	);
});

test('bundled preset files preserve their models, options and recording destinations', async () => {
	const directory = fileURLToPath(new URL('../../config/detector/', import.meta.url));
	const presets = await loadPresets(directory);
	assert.deepEqual(
		presets.map(({ id }) => id),
		[
			'calving-catcher',
			'calving-catcher.low-power',
			'cow-catcher.high-power',
			'cow-catcher',
			'cow-catcher.two-cows',
			'general'
		]
	);
	for (const preset of presets) {
		const raw = JSON.parse(await readFile(path.join(directory, `${preset.id}.json`), 'utf8'));
		if (preset.id.includes('.')) {
			// A mode's file holds only what the mode changes. Version 1.0 skips it for a `yolo` without
			// a model; without any `yolo` it would take the file for a preset that recognises nothing.
			assert.ok(raw.yolo && !raw.yolo.model);
			continue;
		}
		assert.deepEqual(preset.detector.yolo, raw.yolo);
		// No bundled preset checks events locally until a trained model is measured.
		assert.equal(preset.detector.dino, undefined);
		if (preset.id !== 'general') {
			// Its question waits for an AI connection.
			assert.deepEqual(preset.detector.vlm, [raw.vlm ?? []].flat());
		}
		assert.deepEqual(preset.detector.exporters.disk, [raw.exporters.disk]);
		assert.deepEqual(preset.telegram, raw.exporters.telegram);
		assert.deepEqual(preset.detector.detection, raw.detection ?? {});
		// Version 1.0 reads these files too and would refuse one that says so itself.
		assert.equal(raw.kind, undefined);
		assert.equal(preset.detector.kind, preset.id === 'general' ? undefined : 'cow');
	}
});

test('a mode is its preset with what the mode’s file changes', async () => {
	const presets = await readTestPresets();
	const calving = presets.find(({ id }) => id === 'calving-catcher')!;
	const lowPower = presets.find(({ id }) => id === 'calving-catcher.low-power')!;
	const { tail_up, ...signs } = calving.detector.yolo?.frames_min as Record<string, number>;
	assert.deepEqual([calving.detector.detection.interval, signs.calf], [1, 10]);
	assert.deepEqual(lowPower, {
		...calving,
		id: 'calving-catcher.low-power',
		name: 'Calving Catcher Low Power',
		detector: {
			...calving.detector,
			detection: { ...calving.detector.detection, interval: 5 },
			yolo: {
				...calving.detector.yolo,
				frames_min: { tail_up, waterbag: 5, legs: 5, head: 5, body: 5, calf: 5 }
			}
		}
	});
	const mounting = presets.find(({ id }) => id === 'cow-catcher')!;
	const highPower = presets.find(({ id }) => id === 'cow-catcher.high-power')!;
	assert.deepEqual(
		[mounting.detector.detection.interval, mounting.detector.yolo?.frames_min],
		[0.2, 3]
	);
	assert.deepEqual(highPower, {
		...mounting,
		id: 'cow-catcher.high-power',
		name: 'Cow Catcher High Power',
		detector: {
			...mounting.detector,
			detection: { ...mounting.detector.detection, interval: 0 }
		}
	});
	const twoCows = presets.find(({ id }) => id === 'cow-catcher.two-cows')!;
	const { confidence, contains, ...rest } = twoCows.detector.yolo!;
	assert.deepEqual({ ...rest, confidence: 0.88 }, mounting.detector.yolo);
	assert.equal(confidence, 0.7);
	assert.deepEqual([contains?.confidence, contains?.count_min], [{ cow: 0.3 }, 2]);
});

test('a preset’s Telegram object sets part of its alerts, never the recipient', async (t) => {
	const directory = await fixture(t);
	const file = path.join(directory, 'calving.json');
	const preset = (telegram: unknown) =>
		writeFile(
			file,
			JSON.stringify({ yolo: { model: 'custom.pt' }, exporters: { disk: {}, telegram } })
		);
	await preset({ include_video: false, alert_every: 3 });
	const [loaded] = await loadPresets(directory);
	assert.deepEqual(loaded.telegram, { include_video: false, alert_every: 3 });
	assert.deepEqual(loaded.detector.exporters, {
		disk: [{}],
		telegram: [],
		webhook: [],
		alarm: false
	});
	for (const telegram of [
		{ recipient: 'recipient-1' },
		{ token: 'fixture-token' },
		{ alert_every: 0 },
		{ unexpected: true },
		[{ include_video: false }]
	]) {
		await preset(telegram);
		await assert.rejects(
			loadPresets(directory),
			(cause) => cause instanceof UserError && cause.message.includes(file)
		);
	}
});

test('adding, editing and removing local files changes the choices on the next read', async (t) => {
	const directory = await fixture(t);
	const file = path.join(directory, 'workshop-safety.json');
	const detector = {
		detection: { interval: 2 },
		yolo: { model: 'custom-safety.onnx', confidence: { helmet: 0.73 }, cooldown: { helmet: 60 } },
		exporters: { disk: { directory: 'safety' }, webhook: { url: 'https://example.test/events' } }
	};
	await writeFile(file, JSON.stringify(detector));
	const original = await loadPresets(directory);
	assert.equal(original[0].name, 'Workshop Safety');
	assert.deepEqual(original[0].detector.yolo, detector.yolo);
	assert.deepEqual(original[0].detector.detection, { interval: 2 });
	assert.deepEqual(original[0].detector.exporters.webhook, [detector.exporters.webhook]);
	await writeFile(file, JSON.stringify({ detection: { interval: 5 }, yolo: null }));
	await writeFile(
		path.join(directory, 'entry.json'),
		JSON.stringify({ yolo: { model: 'entry.pt' } })
	);
	const updated = await loadPresets(directory);
	assert.deepEqual(
		updated.map(({ id }) => id),
		['entry', 'workshop-safety']
	);
	assert.equal(updated[1].detector.yolo, null);
	assert.equal(updated[1].detector.detection.interval, 5);
	assert.deepEqual(original[0].detector.yolo, detector.yolo);
	await rm(file);
	assert.deepEqual(
		(await loadPresets(directory)).map(({ id }) => id),
		['entry']
	);
});

test('bundled presets are named after their files, in file order, and leave the files as they were', () => {
	const bundled = {
		'config/detector/yard-watch.json': { yolo: { model: 'yard.pt' } },
		'config/detector/entry.json': { yolo: { model: 'entry.pt' } }
	};
	const before = structuredClone(bundled);
	assert.deepEqual(
		presetsFromFiles(bundled).map(({ id, name }) => ({ id, name })),
		[
			{ id: 'entry', name: 'Entry' },
			{ id: 'yard-watch', name: 'Yard Watch' }
		]
	);
	assert.deepEqual(bundled, before);
});

test('the bundled identities bring a detector that follows and outlines cows, and Low Power looks less often', async () => {
	const directory = fileURLToPath(new URL('../../config/identity/', import.meta.url));
	const [cow, lowPower, ...others] = await loadPresets(directory, identityFromFile);
	assert.deepEqual([cow.id, cow.name, others], ['cow', 'Cow', []]);
	assert.equal(cow.detector!.detection.interval, 0.1);
	assert.deepEqual(lowPower, {
		...cow,
		id: 'cow.low-power',
		name: 'Cow Low Power',
		detector: { ...cow.detector!, detection: { ...cow.detector!.detection, interval: 0.4 } }
	});
	assert.deepEqual(cow.individuals.labels, Object.keys(cow.detector!.yolo!.confidence!));
	assert.equal(cow.detector!.yolo!.task, 'segment');
	assert.equal(cow.detector!.yolo!.tracking, true);
	// Their reader reads the cameras that a person switches it on for.
	assert.deepEqual(Object.keys(cow.individuals.readers ?? {}), ['ear-tag']);
});

test('an identity preset is named after its file and says what individuals are recognised with, without Agrigate', async (t) => {
	const directory = await fixture(t);
	const tag = { finder: 'words.pt', reader: 'reader.onnx', ...readerRules };
	const cow = cowIndividuals({ model: 'herd.onnx', readers: { 'ear-tag': tag } });
	const file = { individuals: { cow } };
	await writeFile(path.join(directory, 'dairy-cow.json'), JSON.stringify(file));
	const presets = [{ id: 'dairy-cow', name: 'Dairy Cow', kind: 'cow', individuals: cow }];
	assert.deepEqual(await loadPresets(directory, identityFromFile), presets);
	assert.deepEqual(
		presetsFromFiles({ 'config/identity/dairy-cow.json': file }, identityFromFile),
		presets
	);
	// Without a model, individuals are followed and named, and not recognised.
	const unrecognised = { individuals: { cow: cowIndividuals() } };
	assert.deepEqual(identityFromFile('cow.json', unrecognised).individuals, cowIndividuals());
	// One can bring the detector that follows them, as a detector preset holds one.
	const follows = { yolo: { model: 'yolo26m-seg.pt', task: 'segment', tracking: true } };
	const brought = identityFromFile('cow.json', { ...unrecognised, detector: follows });
	assert.deepEqual(brought.individuals, cowIndividuals());
	assert.deepEqual(brought.detector?.cameras, {});
	assert.equal(brought.detector?.yolo?.model, 'yolo26m-seg.pt');
	for (const [invalid, message] of [
		// It states its numbers itself: which pictures are kept, and when a place's name is taken.
		[{ individuals: { cow: { labels: 'cow' } } }, /Invalid preset "dairy-cow.json"/],
		[{ individuals: { cow: { ...cow, pictures: undefined } } }, /Invalid preset "dairy-cow.json"/],
		// Its settings are under `individuals`, and nothing else is beside them and `detector`.
		[cow, /holds "individuals"/],
		[{ ...file, yolo: { model: 'custom.pt' } }, /holds "individuals"/],
		// Agrigate's address and token are each installation's own.
		[
			{ individuals: { cow: { ...cow, providers: { agrigate: {} } } } },
			/unsupported property "providers"/
		],
		// The kind it is for is its settings' name, and there is one.
		[{ individuals: {} }, /for one kind/],
		[{ individuals: { cow, goat: { ...cow, labels: ['goat'] } } }, /for one kind/],
		[{ ...unrecognised, detector: { yolo: { model: 'yolo26m.pt' } } }, /follows and outlines/]
	] as const)
		assert.throws(() => identityFromFile('dairy-cow.json', invalid), message);
});

test('a missing preset folder, or a file in its place, is a configuration error', async (t) => {
	const directory = await fixture(t);
	const file = path.join(directory, 'file.json');
	await writeFile(file, '{}');
	for (const folder of [path.join(directory, 'presets'), file])
		await assert.rejects(loadPresets(folder), /Could not read preset folder/);
});

test('invalid preset files identify the problem file and never fall back to another model', async (t) => {
	const directory = await fixture(t);
	const file = path.join(directory, 'workshop.json');
	for (const contents of [
		'{ incomplete',
		'null',
		'[]',
		'{"detection":[]}',
		'{"yolo":{"model":""}}',
		'{"yolo":{"model":"custom.pt","confidence":2}}',
		'{"unexpected":true}'
	]) {
		await writeFile(file, contents);
		const read = () => loadPresets(directory);
		const choices = await readPresetChoices(read);
		assert.deepEqual(choices.presets, []);
		assert.ok(choices.warning?.includes(file));
		await assert.rejects(
			read(),
			(cause) => cause instanceof UserError && cause.message === choices.warning
		);
	}
});

test('preset choices do not hide unexpected defects', async () => {
	const defect = new TypeError('Unexpected preset loader defect');
	await assert.rejects(
		readPresetChoices(async () => {
			throw defect;
		}),
		(cause) => cause === defect
	);
});
