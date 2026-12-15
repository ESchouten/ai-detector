import assert from 'node:assert/strict';
import { test } from 'node:test';
import { mkdtemp, mkdir, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { diagnosticFiles } from '../src/lib/server/diagnostics.ts';
import { writeJson } from '../src/lib/server/json-file.ts';
import { DetectionArchive } from '../src/lib/server/archive.ts';
import { webLog } from '../src/lib/server/web-log.ts';
import { temporaryDirectory } from './support/files.ts';

test('support bundles include rotated, TensorRT and Windows ML logs while redacting saved credentials and excluding recordings', async (t) => {
	const directory = await temporaryDirectory(t, 'detector-diagnostics-');
	await writeJson(path.join(directory, 'config.json'), {
		detectors: [
			{
				source: 'rtsp://farmer:camera-secret@192.168.1.2/feed',
				areas: { 'rtsp://farmer:camera-secret@192.168.1.2/feed': [[0, 0]] },
				vlm: {
					key: 'vision-secret',
					url: 'https://vision.example/v1',
					headers: { Authorization: 'Bearer header-secret' }
				},
				exporters: { webhook: [{ url: 'https://ntfy.sh/alarm-secret' }] }
			}
		],
		health: { url: 'https://ping.example/health-secret' }
	});
	await writeJson(path.join(directory, 'app.json'), {
		telegrams: [{ label: '1234567890', token: 'telegram-secret', chat: '1234567890' }],
		devices: [{ name: 'Private phone', hash: 'device-access-hash' }],
		phoneAlarm: { topic: 'alarm-secret' }
	});
	await mkdir(path.join(directory, 'logs'));
	await writeFile(
		path.join(directory, 'logs', 'detector.log.1'),
		'vision-secret telegram-secret Bearer header-secret rtsp://farmer:camera-secret@192.168.1.2/feed chat 1234567890 https://ping.example/health-secret https://ntfy.sh/alarm-secret'
	);
	const build = path.join(directory, 'models', 'prepared', 'tensorrt', 'a'.repeat(64));
	await mkdir(build, { recursive: true });
	await writeFile(path.join(build, 'build.log'), 'Exporting model\nCompilation timeout\n');
	const compiled = path.join(directory, 'models', 'prepared', 'compiled', 'b'.repeat(64));
	await mkdir(compiled, { recursive: true });
	await writeFile(path.join(compiled, 'build.log'), 'Compiling for the NPU\n');
	await writeFile(path.join(directory, 'logs', 'secret.json'), '{"private": true}');
	const files = [];
	for await (const file of diagnosticFiles(directory, {
		phase: 'running',
		message: 'No answer from https://ping.example/health-secret for 1234567890'
	}))
		files.push(file);
	assert.ok(files.some((file) => file.name === 'logs/detector.log.1'));
	assert.ok(
		files.some(
			(file) =>
				file.name.endsWith('/build.log') &&
				'content' in file &&
				file.content.includes('Compilation timeout')
		)
	);
	assert.ok(
		files.some(
			(file) =>
				file.name === `windows-ml/${'b'.repeat(64)}/build.log` &&
				'content' in file &&
				file.content.includes('Compiling for the NPU')
		)
	);
	const text = JSON.stringify(files);
	for (const secret of [
		'vision-secret',
		'telegram-secret',
		'header-secret',
		'camera-secret',
		'1234567890',
		'health-secret',
		'alarm-secret',
		'device-access-hash',
		'Private phone',
		'secret.json'
	])
		assert.ok(!text.includes(secret), secret);
	assert.ok(text.includes('192.168.1.2'));
	assert.ok(text.includes('https://vision.example/v1'));
});

test('the system details stay valid JSON when a camera is named by its own address', async (t) => {
	const directory = await temporaryDirectory(t, 'detector-diagnostics-');
	const files = [];
	for await (const file of diagnosticFiles(directory, {
		cameras: [{ label: 'rtsp://farmer:camera-secret@192.168.1.2/stream_sub', state: 'online' }]
	}))
		files.push(file);
	const system = files.find((file) => file.name === 'system.json');
	assert.ok(system && 'content' in system);
	assert.deepEqual(JSON.parse(system.content).runtime.cameras, [
		{ label: 'rtsp://***:***@192.168.1.2/stream_sub', state: 'online' }
	]);
});

test('archive warnings and web failure details survive restart and reach the support bundle', async (t) => {
	const directory = await mkdtemp(path.join(tmpdir(), 'detector-web-log-'));
	t.after(async () => {
		await webLog.flush();
		await rm(directory, { recursive: true, force: true });
	});
	await webLog.initialize(directory, '1.2.3');
	const archive = new DetectionArchive(path.join(directory, 'detections'));
	const damaged = path.join(archive.directory, 'activity', 'approved', '2026-01-01T12-00-00');
	await mkdir(damaged, { recursive: true });
	await writeFile(path.join(damaged, 'metadata.json'), '{"key":"private-validation-key",broken');
	assert.equal((await archive.page({ offset: 0, limit: 10 })).items.length, 0);
	webLog.error(
		'Could not restore the saved settings',
		Object.assign(new Error('private-validation-key'), { code: 'EACCES' })
	);
	await webLog.flush();
	await webLog.initialize(directory, '1.2.3');
	await webLog.flush();
	const files = [];
	for await (const file of diagnosticFiles(directory, {})) files.push(file);
	const log = files.find((file) => file.name === 'logs/web.log');
	assert.ok(log && 'content' in log);
	assert.match(log.content, /Could not read recording activity\/approved/);
	assert.match(log.content, /SyntaxError/);
	assert.match(log.content, /Could not restore the saved settings[\s\S]*EACCES/);
	assert.ok(!log.content.includes('private-validation-key'));
	assert.match(log.content, /Web application 1\.2\.3 started/);
	const system = files.find((file) => file.name === 'system.json');
	assert.ok(system && 'content' in system);
	assert.equal(JSON.parse(system.content).version, 'DEV');
});

test('support bundles include individual exit, place, Agrigate and passage diagnostics while redacting URLs and excluding sightings', async (t) => {
	const directory = await temporaryDirectory(t, 'detector-diagnostics-individuals-');
	await writeJson(path.join(directory, 'config.json'), {
		individuals: {
			providers: {
				agrigate: {
					url: 'http://farm:agrigate-pass@127.0.0.1:8099',
					token: 'agrigate-token-secret'
				}
			}
		}
	});
	const individuals = path.join(directory, 'individuals');
	await mkdir(path.join(individuals, 'sightings', 'a'.repeat(32)), { recursive: true });
	await writeJson(path.join(individuals, 'exits.json'), {
		version: 1,
		exits: {
			'rtsp://farmer:camera-secret@192.168.1.2/feed': {
				'Robot 1': { exit: [0.48, 0.42], windows: 12, hits: [0, 12] }
			}
		}
	});
	await writeJson(path.join(individuals, 'places.json'), {
		version: 1,
		places: {
			'rtsp://farmer:camera-secret@192.168.1.2/feed': {
				'Robot 1': { left: 10, named: 8 }
			}
		}
	});
	await writeFile(
		path.join(individuals, 'agrigate.jsonl'),
		`${JSON.stringify({
			seq: 1,
			time: 1796463951257,
			received: 1796463951300,
			kind: 'visitEnded',
			place: { id: 'gate-1', name: 'Selection Gate', kind: 'selectionGate' },
			animal: { number: '73', name: '' }
		})}\n`
	);
	await writeFile(
		path.join(individuals, 'agrigate.jsonl.1'),
		`${JSON.stringify({ seq: 0, note: 'agrigate-token-secret' })}\n`
	);
	await writeFile(
		path.join(individuals, 'passages.jsonl'),
		`${JSON.stringify({ v: 1, event: 'passage', truth: '73', status: 'recognised' })}\n`
	);
	// Must never be exported in diagnostics bundles.
	await writeJson(path.join(individuals, 'names.json'), { version: 1, names: { private: '73' } });
	await writeFile(path.join(individuals, 'sightings', 'a'.repeat(32), 'crop-1.jpg'), 'jpeg-bytes');

	const files = [];
	for await (const file of diagnosticFiles(directory, {})) files.push(file);
	const byName = new Map(files.map((file) => [file.name, 'content' in file ? file.content : '']));

	assert.ok(byName.has('individuals/exits.json'));
	assert.ok(byName.has('individuals/places.json'));
	assert.ok(byName.has('individuals/agrigate.jsonl'));
	assert.ok(byName.has('individuals/agrigate.jsonl.1'));
	assert.ok(byName.has('individuals/passages.jsonl'));
	assert.ok(!byName.has('individuals/passages.jsonl.1'));
	assert.ok(!byName.has('individuals/names.json'));
	assert.ok(!files.some((file) => file.name.includes('sightings') || file.name.includes('crop-1')));

	// Redacted exits.json and places.json remain valid JSON with stripped camera credentials.
	const exits = JSON.parse(byName.get('individuals/exits.json')!);
	assert.deepEqual(Object.keys(exits.exits), ['rtsp://***:***@192.168.1.2/feed']);
	const places = JSON.parse(byName.get('individuals/places.json')!);
	assert.deepEqual(Object.keys(places.places), ['rtsp://***:***@192.168.1.2/feed']);

	// Redacted agrigate.jsonl remains valid JSONL with secrets stripped.
	const agLine = JSON.parse(byName.get('individuals/agrigate.jsonl')!.trim());
	assert.equal(agLine.kind, 'visitEnded');
	assert.equal(agLine.place.kind, 'selectionGate');
	const agRot = JSON.parse(byName.get('individuals/agrigate.jsonl.1')!.trim());
	assert.equal(agRot.note, '***');

	const bundleText = JSON.stringify(files);
	for (const secret of ['camera-secret', 'agrigate-token-secret', 'agrigate-pass', 'jpeg-bytes'])
		assert.ok(!bundleText.includes(secret), secret);
});

test('corrupt individual JSON files are reported without failing the diagnostics bundle', async (t) => {
	const directory = await temporaryDirectory(t, 'detector-diagnostics-corrupt-');
	const individuals = path.join(directory, 'individuals');
	await mkdir(individuals, { recursive: true });
	await writeFile(path.join(individuals, 'exits.json'), '{broken');

	const files = [];
	for await (const file of diagnosticFiles(directory, {})) files.push(file);
	const exits = files.find((file) => file.name === 'individuals/exits.json');
	assert.ok(exits && 'content' in exits);
	assert.deepEqual(JSON.parse(exits.content), { unreadable: 'SyntaxError' });
});
