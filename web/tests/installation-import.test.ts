import assert from 'node:assert/strict';
import { test, type TestContext } from 'node:test';
import {
	mkdir,
	readdir,
	readFile,
	realpath,
	rm,
	stat,
	symlink,
	utimes,
	writeFile
} from 'node:fs/promises';
import path from 'node:path';
import { InstallationImport } from '../src/lib/server/installation-import/service.ts';
import { cameraId } from '../src/lib/server/configuration/cameras.ts';
import { ConfigurationStore, isEmptySetup } from '../src/lib/server/configuration/store.ts';
import { DetectionArchive, archivePath } from '../src/lib/server/archive.ts';
import { availableSpace, exists } from '../src/lib/server/installation-import/files.ts';
import { writeJson } from '../src/lib/server/json-file.ts';
import { installationNotes, updateDevices } from '../src/lib/server/installation-notes.ts';
import type { Config } from '../src/lib/schema.ts';
import { fakeRuntime, settings } from './support/configuration.ts';
import { recordingMetadata, temporaryDirectory } from './support/files.ts';
import { waitFor } from './support/timers.ts';

const camera = 'rtsp://farmer:private-password@camera.example.test/live';
const event = path.join('detections', 'mounting', 'approved', '2025-01-02T12-00-00');
const metadata = recordingMetadata('2025-01-02T12-00-00');

/** An installation of version 1.0 in one folder, and an empty new one in another. */
async function fixture(t: TestContext) {
	const directory = await realpath(await temporaryDirectory(t, 'installation-import-'));
	const source = path.join(directory, 'previous');
	const destination = path.join(directory, 'new');
	await mkdir(path.join(source, event), { recursive: true });
	await mkdir(destination);
	const config = {
		detectors: [
			{
				detection: { source: camera, interval: 3 },
				yolo: {
					model: 'custom.pt',
					strategy: 'LATEST',
					frames_min: 6,
					confidence: { mounting: 0.8 }
				},
				exporters: {
					disk: { directory: 'mounting' },
					telegram: { token: 'private-token', chat: '1234', include_video: false, alert_every: 3 },
					webhook: { url: 'https://example.test/alerts' }
				}
			}
		]
	};
	const app = {
		streams: [{ label: 'Barn', source: camera }],
		detectors: [{ label: 'Cow catcher' }],
		telegrams: [{ label: 'My phone', token: 'private-token', chat: '1234' }]
	};
	await writeJson(path.join(source, 'config.json'), config);
	await writeJson(path.join(source, 'app.json'), app);
	await writeFile(path.join(source, 'custom.pt'), 'original model');
	await writeJson(path.join(source, event, 'metadata.json'), metadata);
	await writeFile(path.join(source, event, 'best.jpg'), 'original picture');
	await writeFile(path.join(source, event, 'video.mp4'), 'original recording');
	const { calls, runtime } = fakeRuntime();
	const files = {
		config: path.join(destination, 'config.json'),
		app: path.join(destination, 'app.json')
	};
	const store = new ConfigurationStore(files, runtime);
	const importer = new InstallationImport(destination, store);
	return { source, destination, files, config, app, calls, store, importer };
}

/** Starts the import and waits until it has finished or failed. */
async function run(importer: InstallationImport, id: string, keepRecordings = false) {
	await importer.start(id, keepRecordings);
	await waitFor(async () => (await importer.getStatus()).phase !== 'copying');
	return importer.getStatus();
}

async function finish(importer: InstallationImport, id: string, keepRecordings = false) {
	const status = await run(importer, id, keepRecordings);
	assert.equal(status.phase, 'complete', status.message);
	return status;
}

test('import does not overwrite an AI connection saved before adding cameras', async (t) => {
	const { source, store, importer } = await fixture(t);
	const connection = await store.saveConnection({
		connection: { name: 'My AI', model: ['openai/vision'], key: 'test-only' }
	});
	await assert.rejects(importer.inspect(source), /already has a setup/);
	await assert.rejects(
		store.initialize(settings(), async () => assert.fail('Existing settings must not be replaced')),
		/already has a setup/
	);
	assert.equal((await store.read()).ai_connections[connection].name, 'My AI');
});

test('imports the settings and recordings of version 1.0 without starting monitoring', async (t) => {
	const { source, destination, files, config, app, importer, store, calls } = await fixture(t);
	const device = {
		id: 'current',
		name: 'Tablet',
		hash: 'current-hash',
		created: 1,
		expires: 9999999999999
	};
	await updateDevices(files.app, () => [device]);
	// What the old installation noted about its own computer is not taken over.
	await writeJson(path.join(source, 'app.json'), {
		...app,
		monitoring: true,
		devices: [{ ...device, id: 'previous', hash: 'old-hash' }]
	});
	const originals = () =>
		Promise.all(['config.json', 'app.json'].map((file) => readFile(path.join(source, file))));
	const before = await originals();
	const summary = await importer.inspect(source);
	assert.deepEqual([summary.cameras, summary.detectors, summary.recordings], [1, 1, 1]);
	assert.deepEqual(summary.notes, []);
	assert.doesNotMatch(JSON.stringify(await importer.getStatus()), /private-password|private-token/);
	assert.equal(await exists(files.config), false);
	assert.deepEqual(calls, []);
	await finish(importer, summary.id);

	const saved = await store.read();
	assert.deepEqual(saved.cameras, { [cameraId(camera)]: { name: 'Barn', source: camera } });
	assert.deepEqual(saved.recipients, {
		'recipient-1': { name: 'My phone', token: 'private-token', chat: '1234' }
	});
	const { strategy, ...yolo } = config.detectors[0].yolo;
	assert.equal(strategy, 'LATEST');
	assert.deepEqual(saved.detectors, {
		'detector-1': {
			name: 'Cow catcher',
			cameras: { [cameraId(camera)]: {} },
			detection: { interval: 3 },
			yolo,
			vlm: [],
			exporters: {
				disk: [{ directory: 'mounting' }],
				telegram: [{ recipient: 'recipient-1', include_video: false, alert_every: 3 }],
				webhook: [{ url: 'https://example.test/alerts' }],
				alarm: false
			}
		}
	});
	assert.equal(await readFile(path.join(destination, yolo.model), 'utf8'), 'original model');
	assert.deepEqual(calls, ['validate']);
	const archive = new DetectionArchive(path.join(destination, 'detections'));
	const page = await archive.page({ offset: 0, limit: 10 });
	assert.equal(page.items[0].timestamp, metadata.timestamp);
	assert.equal(page.items[0].type, 'mounting');
	for (const root of [source, destination])
		assert.equal(await readFile(path.join(root, event, 'video.mp4'), 'utf8'), 'original recording');
	assert.deepEqual(await originals(), before);
	assert.equal(await exists(path.join(destination, '.installation-import')), false);
	assert.deepEqual(await installationNotes(files.app), { devices: [device] });
});

test('imports settings of the present form as they are', async (t) => {
	const { source, importer, store } = await fixture(t);
	const present = settings({
		language: 'nl',
		cameras: { barn: { name: 'Barn', source: camera } },
		detectors: { mounts: { name: 'Mounts', cameras: { barn: {} }, yolo: { model: 'custom.pt' } } }
	});
	await writeJson(path.join(source, 'config.json'), present);
	await writeJson(path.join(source, 'app.json'), { monitoring: true });
	const summary = await importer.inspect(source);
	await finish(importer, summary.id);
	assert.deepEqual(await store.read(), present);
});

test('the files that settings name are copied to the same place, with the tensors of a model', async (t) => {
	const { source, destination, importer, store } = await fixture(t);
	await mkdir(path.join(source, 'models'));
	await writeFile(path.join(source, 'models', 'custom.onnx'), 'onnx');
	await writeFile(path.join(source, 'models', 'custom.onnx.data'), 'tensors');
	await writeFile(path.join(source, 'barn.mp4'), 'camera clip');
	const elsewhere = path.join(path.dirname(source), 'shared.pt');
	await writeFile(elsewhere, 'shared model');
	await writeJson(path.join(source, 'config.json'), {
		detectors: [
			{ detection: { source: ['barn.mp4', camera] }, yolo: { model: 'models/custom.onnx' } },
			{ detection: { source: 'barn.mp4' }, yolo: { model: '../shared.pt' } }
		]
	});
	await writeJson(path.join(source, 'app.json'), {
		streams: [
			{ source: 'barn.mp4', label: 'Recorded barn' },
			{ source: '0', label: 'USB camera' }
		]
	});
	const summary = await importer.inspect(source);
	assert.equal(summary.cameras, 3);
	await finish(importer, summary.id);
	const { cameras, detectors } = await store.read();
	assert.deepEqual(cameras[cameraId('barn.mp4')], { name: 'Recorded barn', source: 'barn.mp4' });
	assert.deepEqual(cameras[cameraId('0')], { name: 'USB camera', source: '0' });
	assert.deepEqual(
		Object.values(detectors).map(({ yolo }) => yolo!.model),
		[path.join('models', 'custom.onnx'), elsewhere]
	);
	for (const [file, contents] of [
		['models/custom.onnx.data', 'tensors'],
		['barn.mp4', 'camera clip']
	])
		assert.equal(await readFile(path.join(destination, file), 'utf8'), contents);
});

test('without app.json, or with nothing in it, the settings come from config.json', async (t) => {
	const empty = { streams: [], detectors: [], telegrams: [], llms: [], devices: [] };
	const nulls = { language: null, streams: null, detectors: null, telegrams: null, llms: null };
	for (const app of [undefined, null, nulls, empty]) {
		await t.test(JSON.stringify(app) ?? 'no file', async (t) => {
			const { source, importer, store } = await fixture(t);
			await rm(path.join(source, 'app.json'));
			if (app !== undefined) await writeJson(path.join(source, 'app.json'), app);
			const summary = await importer.inspect(source);
			await finish(importer, summary.id);
			const saved = await store.read();
			assert.equal(saved.cameras[cameraId(camera)].source, camera);
			assert.equal(saved.detectors['detector-1'].name, 'Detector 1');
			assert.equal(saved.recipients['recipient-1'].token, 'private-token');
			assert.deepEqual(saved.ai_connections, {});
		});
	}
});

test('imports an empty setup and its recordings without starting or validating detection', async (t) => {
	const { source, destination, files, importer, store, calls } = await fixture(t);
	await writeJson(path.join(source, 'config.json'), { detectors: [] });
	await rm(path.join(source, 'app.json'));
	const summary = await importer.inspect(source);
	assert.deepEqual([summary.cameras, summary.detectors, summary.recordings], [0, 0, 1]);
	assert.deepEqual(summary.notes, []);
	await finish(importer, summary.id);
	assert.ok(isEmptySetup(await store.read()));
	assert.deepEqual(calls, []);
	assert.equal(
		await readFile(path.join(destination, event, 'video.mp4'), 'utf8'),
		'original recording'
	);
	assert.deepEqual(await installationNotes(files.app), {});
});

test('settings that are invalid or name a missing file block the import and change nothing', async (t) => {
	const { source, destination, config, app, importer, calls } = await fixture(t);
	const [detector] = config.detectors;
	const cases: [string, object, object, RegExp][] = [
		[
			'a chat that is missing',
			config,
			{ ...app, telegrams: [{ label: 'Phone', token: 'private-token' }] },
			/app\.json: telegrams\.0\.chat/
		],
		[
			'a camera without an address',
			config,
			{ ...app, streams: [{ label: 'Barn', source: '' }] },
			/source/
		],
		[
			'a detector without a camera',
			{ detectors: [{ ...detector, detection: { source: [] } }] },
			app,
			/cameras/
		],
		['an unknown setting', { ...config, unknown_setting: true }, app, /"unknown_setting"/],
		[
			'a model that is missing',
			{ detectors: [{ ...detector, yolo: { model: 'models/missing.pt' } }] },
			app,
			/model.*missing/
		]
	];
	for (const [name, config, app, message] of cases) {
		await t.test(name, async () => {
			await writeJson(path.join(source, 'config.json'), config);
			await writeJson(path.join(source, 'app.json'), app);
			await assert.rejects(importer.inspect(source), (error: Error) => {
				assert.match(error.message, message);
				assert.doesNotMatch(error.message, /private-/);
				return true;
			});
			assert.deepEqual(await readdir(destination), []);
			assert.deepEqual(calls, []);
		});
	}
	await rm(path.join(source, 'config.json'));
	await rm(path.join(source, 'app.json'));
	await assert.rejects(importer.inspect(source), /folder containing config\.json/);
});

test('bare models without local weights stay under Ultralytics download management with a notice', async (t) => {
	const { source, config, importer, store } = await fixture(t);
	config.detectors[0].yolo.model = 'yolo11n.pt';
	await writeJson(path.join(source, 'config.json'), config);
	await rm(path.join(source, 'app.json'));
	const summary = await importer.inspect(source);
	assert.ok(summary.notes.some((note) => note.includes('Ultralytics')));
	await finish(importer, summary.id);
	assert.equal((await store.read()).detectors['detector-1'].yolo!.model, 'yolo11n.pt');
});

test('keeping recordings uses the existing archive and its normal media boundaries', async (t) => {
	const { source, destination, importer } = await fixture(t);
	const summary = await importer.inspect(source);
	const status = await finish(importer, summary.id, true);
	assert.equal(status.totalBytes, summary.bytes - summary.recordingBytes);
	const root = path.join(destination, 'detections');
	assert.equal((await new DetectionArchive(root).page({ offset: 0, limit: 10 })).items.length, 1);
	const video = await archivePath(root, 'mounting', 'approved', metadata.timestamp, 'video.mp4');
	assert.equal(await readFile(video, 'utf8'), 'original recording');
	await writeFile(path.join(destination, event, 'clean.jpg'), 'new picture');
	assert.equal(await readFile(path.join(source, event, 'clean.jpg'), 'utf8'), 'new picture');
});

test('source changes are caught before publishing and the user can select the folder again', async (t) => {
	const { source, destination, config, importer } = await fixture(t);
	const summary = await importer.inspect(source);
	config.detectors[0].detection.interval = 10;
	await writeJson(path.join(source, 'config.json'), config);
	const status = await run(importer, summary.id);
	assert.equal(status.phase, 'failed');
	assert.match(status.message!, /old installation changed/);
	assert.equal(status.canRestart, true);
	assert.equal(await exists(path.join(destination, 'config.json')), false);
	const next = await importer.inspect(source);
	await finish(importer, next.id);
});

test('an interrupted copy resumes across application restarts without copying completed files again', async (t) => {
	const { source, destination, importer, store } = await fixture(t);
	const summary = await importer.inspect(source);
	const video = path.join(source, event, 'video.mp4');
	const original = await stat(video);
	await rm(video);
	assert.equal((await run(importer, summary.id)).phase, 'failed');
	const before = await stat(path.join(destination, '.installation-import', 'files', 'custom.pt'));
	await writeFile(video, 'original recording');
	await utimes(video, original.atime, original.mtime);
	// Store the filesystem's timestamp precision, as it can differ after utimes on Windows.
	const manifest = path.join(destination, '.installation-import', 'job.json');
	const job = JSON.parse(await readFile(manifest, 'utf8'));
	job.files.find(({ source }: { source: string }) => source === video).modified = (
		await stat(video)
	).mtimeMs;
	await writeJson(manifest, job);
	const resumed = new InstallationImport(destination, store);
	assert.equal((await resumed.getStatus()).phase, 'ready');
	await finish(resumed, summary.id);
	assert.equal((await stat(path.join(destination, 'custom.pt'))).ino, before.ino);
});

test('a damaged record of an unfinished import is discarded and a new import can start', async (t) => {
	const { source, destination, importer, store } = await fixture(t);
	await importer.inspect(source);
	const staging = path.join(destination, '.installation-import');
	await writeFile(path.join(staging, 'job.json'), '{broken');
	const restarted = new InstallationImport(destination, store);
	assert.equal((await restarted.getStatus()).phase, 'idle');
	assert.equal(await exists(staging), false);
	assert.equal(await readFile(path.join(source, event, 'video.mp4'), 'utf8'), 'original recording');
	const summary = await restarted.inspect(source);
	await finish(restarted, summary.id);
	assert.equal(Object.keys((await store.read()).cameras).length, 1);
});

test('publication interrupted before settings commit resumes without losing the imported archive', async (t) => {
	const { source, destination, importer, store } = await fixture(t);
	const summary = await importer.inspect(source);
	const interruption = t.mock.method(
		store,
		'initialize',
		async (_config: Config, publish: () => Promise<void>) => {
			await publish();
			throw new Error('simulated interruption');
		}
	);
	assert.equal((await run(importer, summary.id)).phase, 'failed');
	assert.equal((await importer.getStatus()).canRestart, false);
	assert.equal(await exists(path.join(destination, event, 'video.mp4')), true);
	assert.equal(await exists(path.join(destination, 'config.json')), false);
	interruption.mock.restore();
	await finish(new InstallationImport(destination, store), summary.id);
	assert.equal((await store.read()).cameras[cameraId(camera)].name, 'Barn');
});

test('an already committed import is recognized after a restart and does not restart the detector', async (t) => {
	const { source, destination, importer, store, calls } = await fixture(t);
	const summary = await importer.inspect(source);
	const initialize = store.initialize.bind(store);
	const interruption = t.mock.method(
		store,
		'initialize',
		async (...args: Parameters<typeof store.initialize>) => {
			await initialize(...args);
			throw new Error('simulated interruption after commit');
		}
	);
	await run(importer, summary.id);
	interruption.mock.restore();
	await finish(new InstallationImport(destination, store), summary.id);
	assert.deepEqual(calls, ['validate']);
});

test('existing destination recordings and setups are never replaced, including changes during import', async (t) => {
	const { source, destination, importer, store } = await fixture(t);
	await mkdir(path.join(destination, 'detections'));
	await assert.rejects(importer.inspect(source), /will not overwrite/);
	await rm(path.join(destination, 'detections'), { recursive: true });
	const summary = await importer.inspect(source);
	const added = await store.saveCamera({ name: 'New camera', source: '0' });
	assert.match((await run(importer, summary.id)).message!, /already has a setup/);
	assert.deepEqual(Object.keys((await store.read()).cameras), [added]);
	assert.equal(await exists(path.join(destination, 'detections')), false);
	await assert.rejects(importer.inspect(source), /already has a setup/);
});

test('paths cannot import into themselves or traverse linked recording folders', async (t) => {
	const { source, destination, importer } = await fixture(t);
	await assert.rejects(importer.inspect(destination), /outside/);
	await assert.rejects(importer.inspect(path.dirname(destination)), /outside/);
	await assert.rejects(importer.inspect(path.join(source, 'config.json')), /folder containing/);
	await symlink(
		destination,
		path.join(source, 'detections', 'linked'),
		process.platform === 'win32' ? 'junction' : 'dir'
	);
	await assert.rejects(importer.inspect(source), /symbolic link/);
});

test('insufficient space is reported before copying', async (t) => {
	const { destination } = await fixture(t);
	await assert.rejects(
		availableSpace(destination, Number.MAX_SAFE_INTEGER),
		/not enough free space/
	);
});

test('cancelling removes private staging, preserves the source, and leaves setup available', async (t) => {
	const { source, destination, importer, store } = await fixture(t);
	const summary = await importer.inspect(source);
	await rm(path.join(source, 'custom.pt'));
	assert.equal((await run(importer, summary.id)).phase, 'failed');
	await importer.cancel();
	assert.equal((await importer.getStatus()).phase, 'idle');
	assert.equal(await exists(path.join(destination, '.installation-import')), false);
	assert.equal(await readFile(path.join(source, event, 'video.mp4'), 'utf8'), 'original recording');
	assert.ok(isEmptySetup(await store.read()));
});
