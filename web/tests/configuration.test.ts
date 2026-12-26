import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { mkdir, readdir, readFile, rm, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { test, type TestContext } from 'node:test';
import * as v from 'valibot';
import { normalizeConfig } from '../src/lib/configuration.ts';
import { DEFAULT_SCHEMA_URL } from '../src/lib/schema.ts';
import { ConfigurationStore } from '../src/lib/server/configuration/store.ts';
import { writeJson } from '../src/lib/server/json-file.ts';
import { ManagedDetector } from '../src/lib/server/managed-detector.ts';
import {
	addMonitoredCamera,
	detectorOn,
	fakeRuntime,
	settings,
	settingsStore
} from './support/configuration.ts';
import { temporaryDirectory } from './support/files.ts';
import { waitFor } from './support/timers.ts';
import { UserError, wordsOf } from '../src/lib/user-error.ts';

const barn = { name: 'Barn', source: 'rtsp://camera.local/first' };
const yard = { name: 'Yard', source: 'rtsp://camera.local/second' };
const saved = {
	cameras: { barn, yard },
	detectors: { 'detector-1': { name: 'Activity', cameras: { barn: {} } } }
};

async function fixture(t: TestContext, config: unknown = saved, runtime = fakeRuntime()) {
	const opened = await settingsStore(t, runtime.runtime);
	await writeJson(opened.files.config, config);
	return { ...opened, calls: runtime.calls };
}

test('settings are read in one form, whatever the file leaves out or writes as one value', () => {
	const config = settings({
		onnx: { provider: 'CPUExecutionProvider' },
		cameras: { barn: { source: ` ${barn.source} ` } },
		recipients: { phone: { token: ' token ', chat: 'chat' } },
		detectors: {
			activity: {
				cameras: { barn: {} },
				detection: { interval: 3 },
				yolo: null,
				vlm: null,
				exporters: {
					disk: { strategy: 'ALL' },
					telegram: { recipient: 'phone', include_video: false }
				}
			}
		}
	});
	assert.deepEqual(config, {
		onnx: { provider: 'CPUExecutionProvider' },
		cameras: { barn: { name: 'Camera 1', source: barn.source } },
		recipients: { phone: { name: 'Telegram 1', token: ' token ', chat: 'chat' } },
		individuals: {},
		ai_connections: {},
		detectors: {
			activity: {
				name: 'Detector 1',
				cameras: { barn: {} },
				detection: { interval: 3 },
				yolo: null,
				vlm: [],
				exporters: {
					disk: [{ strategy: 'ALL' }],
					telegram: [{ recipient: 'phone', include_video: false }],
					webhook: [],
					alarm: false
				}
			}
		}
	});
	assert.deepEqual(normalizeConfig(config), config);
});

test('settings are refused with the place of each fault, and without quoting what is there', () => {
	const detector = saved.detectors['detector-1'];
	const withDetector = (changes: object) => ({
		...saved,
		detectors: { activity: { ...detector, ...changes } }
	});
	for (const [input, message] of [
		[{ ...saved, unknown: true }, /unsupported property "unknown"/],
		[withDetector({ detection: { interval: -1 } }), /activity\/detection\/interval/],
		[withDetector({ cameras: {} }), /activity\/cameras/],
		[withDetector({ cameras: { office: {} } }), /not set up: office/],
		[withDetector({ yolo: { model: 'model.pt', confidence: 2 } }), /yolo\/confidence/],
		[withDetector({ exporters: { unexpected: {} } }), /unsupported property "unexpected"/],
		[withDetector({ exporters: { telegram: { recipient: 'phone' } } }), /not set up: phone/],
		[withDetector({ exporters: { alarm: true } }), /not set up: alarm/],
		[withDetector({ vlm: { prompt: 'Is it?', connection: 'ai' } }), /not set up: ai/],
		[{ ...saved, cameras: { barn, twin: { ...yard, source: barn.source } } }, /same address/],
		[
			withDetector({ yolo: { model: 'model.pt', task: 'private-task' }, key: 'private-key' }),
			/yolo\/task must be one of "detect", "segment"/
		]
	] as const)
		assert.throws(
			() => normalizeConfig(input),
			(error: unknown) => {
				assert.ok(error instanceof UserError);
				assert.match(error.message, message);
				assert.doesNotMatch(error.message, /private-(task|key)|camera\.local/);
				return true;
			}
		);
});

test('settings that cannot be read name their file, are left as they are and can be recovered', async (t) => {
	const { directory, files, store } = await fixture(t);
	const original = await store.read();
	for (const damaged of ['{broken', 'null', JSON.stringify({ ...saved, unknown: true })]) {
		await writeFile(files.config, damaged);
		await assert.rejects(store.read(), (error: Error) => {
			assert.ok(error instanceof UserError);
			assert.ok(damaged === 'null' || error.message.includes(files.config), error.message);
			return true;
		});
		assert.equal(await readFile(files.config, 'utf8'), damaged);
		assert.equal(await store.recoveryAvailable(), true);
		await store.recover();
		assert.deepEqual(await store.read(), original);
	}
	const aside = (await readdir(directory)).filter((name) => name.endsWith('.invalid'));
	const contents = await Promise.all(
		aside.map((name) => readFile(path.join(directory, name), 'utf8'))
	);
	assert.ok(contents.includes('{broken'));
});

test('a settings file that is gone is not a new installation when there were settings before', async (t) => {
	const { files, store } = await fixture(t);
	const original = await store.read();
	const snapshot = await readFile(`${files.config}.last-valid`, 'utf8');
	await rm(files.config);
	const reopened = new ConfigurationStore(files);
	await assert.rejects(reopened.read(), /settings file is missing/);
	assert.equal(await readFile(`${files.config}.last-valid`, 'utf8'), snapshot);
	await reopened.recover();
	assert.deepEqual(await reopened.read(), original);

	const empty = await settingsStore(t);
	const none = { $schema: DEFAULT_SCHEMA_URL, ...settings() };
	assert.deepEqual(await empty.store.read(), none);
	assert.equal(await empty.store.recoveryAvailable(), false);
	await empty.store.saveCamera(barn);
	const written = JSON.parse(await readFile(empty.files.config, 'utf8'));
	assert.deepEqual(Object.values(written.cameras), [barn]);
	assert.deepEqual({ ...written, cameras: {} }, none);
});

test('an error written for the person is told as it is, and a defect is not', () => {
	assert.equal(wordsOf(new UserError('Add a camera first.')), 'Add a camera first.');
	assert.throws(
		() => v.parse(v.pipe(v.string(), v.minLength(1, 'Enter a name.')), ''),
		(failure) => wordsOf(failure) === 'Enter a name.'
	);
	assert.equal(wordsOf(new Error('Unexpected implementation defect')), undefined);
});

test('changes run one at a time from reading to saving, and a refused one does not stop the next', async (t) => {
	const gate = Promise.withResolvers<void>();
	const validating = Promise.withResolvers<void>();
	const applied: string[][] = [];
	const { runtime } = fakeRuntime({
		async validate() {
			validating.resolve();
			await gate.promise;
		},
		async apply() {
			const { detectors } = JSON.parse(readFileSync(files.config, 'utf8'));
			applied.push(Object.keys(detectors));
		}
	});
	const { files } = await fixture(t, { ...saved, detectors: {} });
	const store = new ConfigurationStore(files, runtime);
	const first = store.saveDetector({ detector: detectorOn(['barn'], { name: 'First' }) });
	await validating.promise;
	const refused = store.saveDetector({ detector: detectorOn([], { name: 'No camera' }) });
	const second = store.saveDetector({ detector: detectorOn(['yard'], { name: 'Second' }) });
	gate.resolve();
	await assert.rejects(refused, UserError);
	assert.deepEqual(await Promise.all([first, second]), ['detector-1', 'detector-2']);
	assert.deepEqual(applied, [['detector-1'], ['detector-1', 'detector-2']]);
});

test('settings are read and changed while the detector is still busy with earlier ones', async (t) => {
	const busy = Promise.withResolvers<void>();
	const runtime = fakeRuntime({ apply: () => busy.promise });
	const { store } = await fixture(t, saved, runtime);
	await store.saveDetector({ detector: detectorOn(['yard'], { name: 'Second' }) });
	await store.saveDetector({ detector: detectorOn(['yard'], { name: 'Third' }) });
	const { detectors } = await store.read();
	assert.deepEqual(Object.keys(detectors), ['detector-1', 'detector-2', 'detector-3']);
	busy.resolve();
});

test('the detector checks settings before they are written', async (t) => {
	const runtime = fakeRuntime({
		async validate() {
			throw new Error('Model is unavailable');
		}
	});
	const { files, store, calls } = await fixture(t, saved, runtime);
	const before = await readFile(files.config, 'utf8');
	await assert.rejects(
		store.saveDetector({ id: 'detector-1', detector: detectorOn(['yard']) }),
		/Model is unavailable/
	);
	assert.equal(await readFile(files.config, 'utf8'), before);
	// Neither applied nor stopped.
	assert.deepEqual(calls, []);
});

test('saved settings stay saved when the detector cannot apply them, which its status tells', async (t) => {
	const failure = new Error('Detector could not restart');
	const reported: unknown[] = [];
	const { runtime } = fakeRuntime({
		async apply() {
			throw failure;
		},
		fail: (error) => void reported.push(error)
	});
	const { store } = await settingsStore(t, runtime);
	const { camera, detector } = await addMonitoredCamera(store, barn, 'general');
	assert.deepEqual(reported, [failure]);
	assert.deepEqual((await store.read()).detectors[detector].cameras, { [camera]: {} });
});

test('a detector that cannot be stopped shows so, and the empty setup is saved', async (t) => {
	const { files } = await fixture(t);
	// The launcher keeps its resume flag in its own app.json. An occupied path there reproduces
	// an actual filesystem rejection in stop(), without launching a child process or depending on
	// platform-specific permission behavior.
	const launcherData = await temporaryDirectory(t, 'detector-launcher-');
	await mkdir(path.join(launcherData, 'app.json'));
	const runtime = new ManagedDetector({ executable: 'unused', dataDirectory: launcherData });
	const store = new ConfigurationStore(files, runtime);
	try {
		await store.deleteDetector('detector-1');
		assert.deepEqual((await store.read()).detectors, {});
		await waitFor(() => runtime.status().phase === 'failed');
		assert.equal(runtime.status().readiness, 'failed');
		assert.match(runtime.status().message, /EISDIR|directory/);
	} finally {
		// Drain logging without rewriting the deliberately blocked settings path.
		await runtime.stop(false);
	}
});

test('the detector is restarted only for what it uses, and gets new names without that', async (t) => {
	const names: string[] = [];
	const runtime = fakeRuntime({
		rename: ({ cameras, detectors }) =>
			void names.push(`${cameras.barn.name}, ${detectors['detector-1']?.name}`)
	});
	const phone = { name: 'Phone', token: 'token', chat: 'chat' };
	const { store, calls } = await fixture(
		t,
		{
			...saved,
			recipients: { 'recipient-1': phone },
			detectors: {
				'detector-1': {
					...saved.detectors['detector-1'],
					exporters: { telegram: { recipient: 'recipient-1' } }
				}
			}
		},
		runtime
	);
	const received = true;
	await store.saveCamera({ id: 'barn', ...barn, name: 'Main barn' });
	await store.saveCamera({ name: 'Office', source: '0' });
	await store.removeCamera('yard');
	await store.saveRecipient({ id: 'recipient-1', recipient: { ...phone, name: 'Farm' }, received });
	await store.saveRecipient({ recipient: { ...phone, name: 'Spare', chat: 'other' }, received });
	const { 'detector-1': detector } = (await store.read()).detectors;
	await store.saveDetector({ id: 'detector-1', detector: { ...detector, name: 'Resting' } });
	await store.saveLanguage('nl');
	assert.deepEqual(calls, []);
	assert.deepEqual([...new Set(names)], ['Main barn, Activity', 'Main barn, Resting']);

	await store.saveCamera({ id: 'barn', name: 'Main barn', source: 'rtsp://camera.local/new' });
	await store.saveRecipient({
		id: 'recipient-1',
		recipient: { ...phone, name: 'Farm', token: 'new' },
		received
	});
	assert.deepEqual(calls, ['validate', 'apply', 'validate', 'apply']);
	await store.deleteDetector('detector-1');
	assert.deepEqual(calls.slice(4), ['stop']);
});

test('a detector that is gone, unnamed by mistake or a double is not saved over another', async (t) => {
	const { files, store } = await fixture(t);
	await store.saveDetector({ detector: detectorOn(['yard'], { name: 'Second' }) });
	const before = await readFile(files.config, 'utf8');
	const activity = detectorOn(['yard'], { name: 'Activity' });
	for (const [change, message] of [
		[() => store.deleteDetector('detector-9'), /no longer exists/],
		[() => store.saveDetector({ id: 'detector-9', detector: activity }), /no longer exists/],
		[() => store.saveDetector({ id: 'detector-2', detector: activity }), /already exists/],
		[() => store.saveDetector({ detector: { ...activity, name: ' ' } }), /name/]
	] as const)
		await assert.rejects(change(), message);
	assert.equal(await readFile(files.config, 'utf8'), before);
	// The first number that is free, so what recordings are named after is not given to another.
	await store.deleteDetector('detector-1');
	assert.deepEqual(Object.keys((await store.read()).detectors), ['detector-2']);
});
