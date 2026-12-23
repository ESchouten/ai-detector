import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import { normalizeConfig } from '../src/lib/configuration.ts';
import { cameraId } from '../src/lib/server/configuration/cameras.ts';
import { fromVersion10, isVersion10 } from '../src/lib/server/configuration/version-1-0.ts';
import { installationNotes } from '../src/lib/server/installation-notes.ts';
import { writeJson } from '../src/lib/server/json-file.ts';
import { settingsStore } from './support/configuration.ts';
import './support/kinds.ts';

const fixture = async (name: 'config' | 'app') =>
	JSON.parse(await readFile(new URL(`fixtures/version-1-0/${name}.json`, import.meta.url), 'utf8'));
const convert = (config: unknown, app?: unknown) => normalizeConfig(fromVersion10({ config, app }));

const barn = '36a0d244bb96';
const yard = '11558b6e242e';
const office = '5feceb66ffc8';

test('the settings of version 1.0 become one file in which everything is told once', async () => {
	const saved = { config: await fixture('config'), app: await fixture('app') };
	const before = structuredClone(saved);
	assert.equal(isVersion10(saved), true);
	const config = normalizeConfig(fromVersion10(saved));
	assert.deepEqual(saved, before);

	// A camera keeps the name that recordings gave it, and what was found out about it.
	assert.deepEqual(config.cameras, {
		[barn]: {
			name: 'Barn',
			source: 'rtsp://farmer:secret@192.168.1.50:554/stream1',
			onvif: { address: 'http://192.168.1.50/onvif/device_service', profile: 'main' },
			device: { mac: 'aa:bb:cc:dd:ee:01', serial: '4X1' }
		},
		[yard]: { name: 'Yard', source: 'rtsp://farmer:secret@192.168.1.77:554/stream1' },
		[office]: { name: 'Office', source: '0' }
	});
	assert.deepEqual(config.recipients, {
		'recipient-1': { name: 'Farmer', token: 'telegram-token', chat: '412' }
	});
	assert.deepEqual(config.ai_connections, {
		'connection-1': {
			name: 'Verifier',
			model: ['openai/vision'],
			key: 'verifier-key',
			url: null,
			headers: {}
		}
	});
	assert.deepEqual(config.alarm, { topic: 'farm-alarm' });
	assert.equal(config.language, 'nl');
	assert.deepEqual(config.health, saved.config.health);

	const { 'detector-1': mounts, 'detector-2': calvings } = config.detectors;
	assert.equal(mounts.name, 'Cow Catcher');
	assert.deepEqual(mounts.preset, {
		id: 'cow-catcher',
		version: saved.app.detectors[0].presetVersion,
		auto_update: true
	});
	assert.deepEqual(mounts.cameras, {
		[barn]: {},
		[yard]: { area: saved.config.detectors[0].detection.areas[config.cameras[yard].source] }
	});
	assert.deepEqual(mounts.yolo, saved.config.detectors[0].yolo);
	assert.deepEqual([mounts.kind, calvings.kind], ['cow', 'cow']);
	assert.deepEqual(mounts.vlm, [
		{
			prompt: 'Is one cow mounting another cow in this image or video?',
			strategy: 'VIDEO',
			connection: 'connection-1'
		}
	]);
	assert.deepEqual(mounts.exporters, {
		disk: [{ directory: 'mounts' }],
		telegram: [{ recipient: 'recipient-1' }],
		webhook: [],
		alarm: false
	});
	assert.equal(calvings.name, 'Calving');
	assert.deepEqual(calvings.detection, { interval: 1 });
	// The question waits for an AI connection, and the alarm is no longer a webhook.
	assert.equal(calvings.vlm[0].connection, undefined);
	assert.deepEqual([calvings.exporters.webhook, calvings.exporters.alarm], [[], true]);
});

test('settings are converted when they are first read, and the files as they were are kept', async (t) => {
	const { files, store } = await settingsStore(t);
	const [config, app] = [await fixture('config'), await fixture('app')];
	const since = '2026-10-16T12:00:00.000Z';
	const devices = [{ id: 'phone', name: 'Phone', hash: 'hash', created: 1, expires: 2 }];
	const notes = { monitoring: true, port: 8080, devices };
	const old = { ...app, ...notes, outages: { [app.streams[0].id]: since } };
	await writeJson(files.config, config);
	await writeJson(files.app, old);

	const read = await store.read();
	assert.deepEqual(read, convert(config, app));
	const json = async (file: string) => JSON.parse(await readFile(file, 'utf8'));
	assert.deepEqual(await json(files.config), read);
	assert.equal(isVersion10({ config: read, app: undefined }), false);
	// What this computer noted stays; an outage now names the camera as the settings do.
	assert.deepEqual(await json(files.app), { ...notes, outages: { [barn]: since } });
	assert.deepEqual(await installationNotes(files.app), { ...notes, outages: { [barn]: since } });
	assert.deepEqual(await json(`${files.config}.version-1.0`), config);
	assert.deepEqual(await json(`${files.app}.version-1.0`), old);
	assert.deepEqual(await store.read(), read);
});

test('a detector goes on following its preset, and one with its own settings does not', async (t) => {
	const { files, store } = await settingsStore(t);
	const [config, app] = [await fixture('config'), await fixture('app')];
	config.detectors[0].yolo.confidence = 0.7;
	Object.assign(app.detectors[1], { mode: 'low-power', autoUpdate: false });
	await writeJson(files.config, config);
	await writeJson(files.app, app);
	const { detectors } = await store.read();
	assert.equal(detectors['detector-1'].preset, undefined);
	assert.deepEqual(detectors['detector-2'].preset, {
		id: 'calving-catcher',
		mode: 'low-power',
		version: app.detectors[1].presetVersion,
		auto_update: false
	});
});

test('settings of the first versions are read without names, lists or the second file', () => {
	const source = ' rtsp://camera.test/live ';
	const telegram = [
		{ token: 'one', chat: '1', alert_every: 3 },
		{ token: 'two', chat: '2', quiet: { start: '22:00', end: '06:00' } }
	];
	const config = convert({
		detectors: [
			{ detection: { source }, yolo: { model: 'yolo11n.pt', strategy: 'LATEST' }, vlm: null },
			{ detection: { source: source.trim() }, yolo: null, exporters: { disk: {}, telegram } }
		]
	});
	const camera = cameraId(source.trim());
	assert.deepEqual(config.cameras, { [camera]: { name: 'Camera 1', source: source.trim() } });
	const { 'detector-1': first, 'detector-2': second } = config.detectors;
	assert.deepEqual([first.name, second.name], ['Detector 1', 'Detector 2']);
	assert.deepEqual(first.yolo, { model: 'yolo11n.pt' });
	assert.deepEqual(second.exporters, {
		disk: [{}],
		telegram: [{ recipient: 'recipient-1', alert_every: 3 }, { recipient: 'recipient-2' }],
		webhook: [],
		alarm: false
	});
	assert.deepEqual(
		Object.values(config.recipients).map(({ name, quiet }) => [name, quiet]),
		[
			['Telegram 1', undefined],
			['Telegram 2', { start: '22:00', end: '06:00' }]
		]
	);
});

test('an AI model is asked where version 1.0 asked it', () => {
	const asked = (model: string | string[], url?: string) => {
		const config = convert({ detectors: [] }, { llms: [{ label: 'AI', model, url, key: 'key' }] });
		const { model: models, url: address } = config.ai_connections['connection-1'];
		return [models, address];
	};
	const gemini = ['gemini/gemini-3.8-flash', 'gemini/gemini-3.7-flash'];
	assert.deepEqual(asked(gemini), [gemini, null]);
	assert.deepEqual(asked('gpt-5-mini'), [['openai/gpt-5-mini'], null]);
	assert.deepEqual(asked('openai/vision', 'http://nas:8000/v1'), [
		['openai/vision'],
		'http://nas:8000/v1'
	]);
	for (const url of ['http://nas:11434', 'http://nas:11434/', 'http://nas:11434/v1'])
		assert.deepEqual(asked('ollama_chat/llava', url), [['ollama/llava'], 'http://nas:11434/v1']);
});

test('a camera that was named after its address gets a name without the login in it', () => {
	const address = 'rtsp://farmer:secret@192.168.1.20:554/stream';
	const { cameras } = convert(
		{ detectors: [] },
		{ streams: [{ label: address, source: address }] }
	);
	assert.deepEqual(cameras, { [cameraId(address)]: { name: 'Camera 1', source: address } });
});

test('settings that cannot be converted name the file and the place, never what is there', () => {
	for (const [files, message] of [
		[
			{ config: { detectors: [{ detection: { source: 5 } }] }, app: {} },
			/Check config\.json: detectors\.0\.detection\.source/
		],
		[{ config: { detectors: [] }, app: { streams: 'secret' } }, /Check app\.json: streams/],
		[
			{ config: { detectors: [] }, app: { telegrams: [{ token: 'secret' }] } },
			/app\.json: telegrams\.0\.chat/
		]
	] as const)
		assert.throws(
			() => fromVersion10(files),
			(error: Error) => {
				assert.match(error.message, message);
				assert.doesNotMatch(error.message, /secret/);
				return true;
			}
		);
});
