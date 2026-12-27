import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import { askThrough, checked, GEMINI_MODELS, withoutCheck } from '../src/lib/ai-check.ts';
import { ConfigurationStore } from '../src/lib/server/configuration/store.ts';
import type { DetectorConfig } from '../src/lib/schema.ts';
import {
	addMonitoredCamera,
	detectorOn,
	fakeRuntime,
	settingsStore
} from './support/configuration.ts';

const connection = {
	name: 'Shared AI',
	model: 'openai/vision',
	key: 'test-only',
	url: 'https://example.test/v1',
	headers: { 'X-Tenant': 'test' }
};
const camera = { name: 'Barn', source: 'rtsp://camera.test/live' };
const asked = async (store: ConfigurationStore) =>
	Object.values((await store.read()).detectors).map(({ vlm }) =>
		vlm.map((question) => question.connection)
	);

test('a check is turned on and off without losing its questions', () => {
	const detector = detectorOn(['barn'], {
		vlm: [
			{ prompt: 'Primary question', strategy: 'VIDEO' },
			{ prompt: 'Backup question', connection: 'connection-2' }
		]
	});
	assert.equal(checked(detector), true);
	const off = withoutCheck(detector);
	assert.equal(checked(off), false);
	assert.deepEqual(
		off.vlm.map(({ prompt }) => prompt),
		['Primary question', 'Backup question']
	);
	const on = askThrough(off, 'connection-1');
	assert.equal(checked(on), true);
	assert.deepEqual(on.vlm, [{ ...off.vlm[0], connection: 'connection-1' }, off.vlm[1]]);
	// Without a question there is nothing to ask.
	const silent: DetectorConfig = detectorOn(['barn']);
	assert.deepEqual(askThrough(silent, 'connection-1'), silent);
});

test('a class with a question of its own is asked about too', () => {
	const tail = { classes: ['tail'], prompt: 'Is the tail raised?' };
	const detector = detectorOn(['barn'], { vlm: [{ prompt: 'Is it a calving?' }, tail, tail] });
	assert.deepEqual(
		askThrough(detector, 'connection-1').vlm.map((question) => question.connection),
		['connection-1', 'connection-1', undefined]
	);
});

test('the first connection starts asking the questions of presets; a later one leaves them', async (t) => {
	const { store } = await settingsStore(t);
	const { camera: barn } = await addMonitoredCamera(store, camera, 'cow-catcher');
	await store.saveDetector({ detector: detectorOn([barn], { name: 'Without a question' }) });
	assert.deepEqual(await asked(store), [[undefined], []]);
	const [before] = Object.values((await store.read()).detectors);
	const gemini = { name: 'Google Gemini', model: [...GEMINI_MODELS], key: 'test-key' };
	assert.equal(await store.saveConnection({ connection: gemini }), 'connection-1');
	const saved = await store.read();
	assert.deepEqual(saved.ai_connections, { 'connection-1': gemini });
	assert.deepEqual(saved.detectors['detector-1'], askThrough(before, 'connection-1'));

	const off = withoutCheck(saved.detectors['detector-1']);
	await store.saveDetector({ id: 'detector-1', detector: off });
	assert.equal(await store.saveConnection({ connection }), 'connection-2');
	assert.deepEqual(await asked(store), [[undefined], []]);
});

test('a connection is told once: changing it reaches all its detectors, and in use it stays', async (t) => {
	const { files, store } = await settingsStore(t);
	const barn = await store.saveCamera(camera);
	const id = await store.saveConnection({ connection });
	for (const name of ['First', 'Second'])
		await store.saveDetector({
			detector: detectorOn([barn], {
				name,
				vlm: [{ prompt: `Question for ${name}`, strategy: 'IMAGE', connection: id }]
			})
		});
	const before = await store.read();
	const changed = { ...connection, name: 'Renamed AI', model: 'openai/new', key: null };
	await store.saveConnection({ id, connection: changed });
	const after = await store.read();
	assert.deepEqual(after.ai_connections, { [id]: changed });
	assert.deepEqual(after.detectors, before.detectors);

	const contents = await readFile(files.config, 'utf8');
	for (const [change, message] of [
		[() => store.deleteConnection(id), /in use/],
		[() => store.deleteConnection('connection-9'), /no longer exists/],
		[() => store.saveConnection({ id: 'connection-9', connection }), /no longer exists/],
		[() => store.saveConnection({ connection: changed }), /already exists/]
	] as const)
		await assert.rejects(change(), message);
	assert.equal(await readFile(files.config, 'utf8'), contents);

	for (const [name, detector] of Object.entries(after.detectors))
		await store.saveDetector({ id: name, detector: withoutCheck(detector) });
	await store.deleteConnection(id);
	assert.deepEqual((await store.read()).ai_connections, {});
});

test('a connection needs a model, or several to try in order', async (t) => {
	const { store } = await settingsStore(t);
	for (const model of ['', '   ', [], ['valid', '']])
		await assert.rejects(store.saveConnection({ connection: { ...connection, model } }), /\/model/);
	await store.saveConnection({ connection: { ...connection, model: GEMINI_MODELS } });
});

test('a connection goes along with newer models of Google, unless a person chose others', async (t) => {
	const { calls, runtime } = fakeRuntime();
	const { store } = await settingsStore(t, runtime);
	const former = ['3.8-flash', '3.7-flash', '3.6-flash', '3.5-flash', '3.5-flash-lite'].map(
		(name) => `gemini/gemini-${name}`
	);
	const google = { name: 'Google Gemini', key: 'test-key' };
	const own = { name: 'Own choice', key: 'test-key', model: former };
	const id = await store.saveConnection({
		connection: { ...google, model: [...former, 'gemini/gemini-3.1-flash-lite'] }
	});
	await store.saveConnection({ connection: own });
	await addMonitoredCamera(store, camera, 'cow-catcher');
	const [detector] = Object.values((await store.read()).detectors);
	await store.saveDetector({ id: 'detector-1', detector: askThrough(detector, id) });
	calls.length = 0;
	assert.equal(await store.renewModels(), true);
	assert.deepEqual((await store.read()).ai_connections, {
		[id]: { ...google, model: GEMINI_MODELS },
		'connection-2': own
	});
	// The detector reads its settings when it starts.
	assert.deepEqual(calls, ['validate', 'apply']);
	assert.equal(await store.renewModels(), false);
	assert.deepEqual(calls, ['validate', 'apply']);
});
