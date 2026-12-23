import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import { unzipSync } from 'fflate';
import * as v from 'valibot';
import { heartbeatInput } from '../src/lib/configuration.ts';
import {
	installationNotes,
	noteOutages,
	setMonitoringEnabled,
	updateDevices
} from '../src/lib/server/installation-notes.ts';
import { writeJson } from '../src/lib/server/json-file.ts';
import { backupSettings } from '../src/lib/server/settings-backup.ts';
import {
	addMonitoredCamera,
	detectorOn,
	fakeRuntime,
	settingsStore
} from './support/configuration.ts';

const barn = { name: 'Barn', source: 'rtsp://camera.test/live' };

test('all settings can be edited at once, unless they changed since they were opened', async (t) => {
	const { calls, runtime } = fakeRuntime();
	const { files, store } = await settingsStore(t, runtime);
	const { camera } = await addMonitoredCamera(store, barn, 'calving-catcher');
	const opened = await store.read();
	const { 'detector-1': detector } = opened.detectors;
	const edited = {
		...opened,
		cameras: { [camera]: { ...barn, name: 'Main barn' } },
		detectors: {
			tuned: { ...detector, name: 'Tuned', detection: { interval: 17 } },
			followed: { ...detector, exporters: { disk: { strategy: 'ALL' } } }
		}
	};
	calls.length = 0;
	await store.replace(edited, opened);
	assert.deepEqual(calls, ['validate', 'apply']);
	const saved = await store.read();
	assert.equal(saved.cameras[camera].name, 'Main barn');
	// Other detection settings than the preset's end following it; other delivery does not.
	assert.equal(saved.detectors.tuned.preset, undefined);
	assert.deepEqual(saved.detectors.followed.preset, detector.preset);
	assert.deepEqual(saved.detectors.followed.exporters.disk, [{ strategy: 'ALL' }]);

	const before = await readFile(files.config, 'utf8');
	await assert.rejects(store.replace(edited, opened), /Settings changed/);
	await assert.rejects(store.replace({ ...saved, unknown: 1 }, saved), /unsupported property/);
	await assert.rejects(store.replace({ ...saved, cameras: {} }, saved), /not set up/);
	assert.equal(await readFile(files.config, 'utf8'), before);
});

test('what this computer notes is no part of the settings, their backup or their recovery', async (t) => {
	const { files, store } = await settingsStore(t);
	// The desktop runtime notes a port it moved to before the settings are read.
	await writeJson(files.app, { port: 8080 });
	const outages = { barn: '2026-10-12T00:10:00.000Z' };
	const devices = [{ id: 'phone', name: 'Phone', hash: 'hash', created: 1, expires: 2 }];
	await Promise.all([
		setMonitoringEnabled(files.app, true),
		noteOutages(files.app, outages),
		updateDevices(files.app, () => devices),
		store.saveCamera(barn)
	]);
	const notes = { monitoring: true, outages, port: 8080, devices };
	assert.deepEqual(await installationNotes(files.app), notes);

	const config = await store.read();
	const response = await backupSettings(store, new Request('http://localhost/settings/backup'));
	const backup = unzipSync(new Uint8Array(await response.arrayBuffer()));
	assert.deepEqual(Object.keys(backup), ['config.json', 'README.txt']);
	assert.deepEqual(JSON.parse(Buffer.from(backup['config.json']).toString()), config);
	assert.deepEqual(JSON.parse(await readFile(`${files.config}.last-valid`, 'utf8')), config);

	// Nothing left to remember leaves no trace in the file.
	await setMonitoringEnabled(files.app, false);
	await noteOutages(files.app, {});
	assert.deepEqual(JSON.parse(await readFile(files.app, 'utf8')), { port: 8080, devices });
});

test('the heartbeat form changes its two fields, keeps options set in Advanced, and can be turned off', async (t) => {
	const { store } = await settingsStore(t);
	const camera = await store.saveCamera(barn);
	await store.saveDetector({ detector: detectorOn([camera]) });
	await store.saveHeartbeat({ url: 'https://hc.example.test/ping/abc', interval: 120 });
	const saved = await store.read();
	assert.deepEqual(saved.health, { url: 'https://hc.example.test/ping/abc', interval: 120 });
	await store.replace({ ...saved, health: { ...saved.health, method: 'POST', timeout: 3 } }, saved);
	await store.saveHeartbeat({ url: 'https://hc.example.test/ping/next', interval: 60 });
	assert.deepEqual((await store.read()).health, {
		url: 'https://hc.example.test/ping/next',
		interval: 60,
		method: 'POST',
		timeout: 3
	});
	await store.saveHeartbeat(null);
	assert.equal('health' in (await store.read()), false);
	for (const input of [
		{ url: 'ftp://hc.example.test/ping', interval: 60 },
		{ url: 'not an address', interval: 60 },
		{ url: 'https://hc.example.test/ping', interval: 0 }
	])
		assert.equal(v.safeParse(heartbeatInput, input).success, false);
	assert.equal(
		v.parse(heartbeatInput, { url: ' https://hc.example.test/ping ', interval: 60 })!.url,
		'https://hc.example.test/ping'
	);
});
