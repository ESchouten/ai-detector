import assert from 'node:assert/strict';
import { test, type TestContext } from 'node:test';
import { readFile, writeFile } from 'node:fs/promises';
import { DeviceAccess, localDashboard } from '../src/lib/server/device-access.ts';
import {
	installationNotes,
	noteOutages,
	setMonitoringEnabled
} from '../src/lib/server/installation-notes.ts';
import { writeJson } from '../src/lib/server/json-file.ts';
import { settingsStore } from './support/configuration.ts';
import { UserError } from '../src/lib/user-error.ts';

const camera = { name: 'Barn', source: 'rtsp://camera.local/live' };

async function fixture(t: TestContext) {
	const { files, store } = await settingsStore(t);
	return { files, store, access: new DeviceAccess(files.app) };
}

test('pairing is single-use; remembered browsers survive restart and can be revoked', async (t) => {
	const { files, access } = await fixture(t);
	const { code } = access.createPairing();
	const attempts = await Promise.allSettled([
		access.pair(code, 'Phone'),
		access.pair(code, 'Another phone')
	]);
	assert.equal(attempts.filter((result) => result.status === 'fulfilled').length, 1);
	const token = attempts.find((result) => result.status === 'fulfilled')!.value;
	assert.ok(!(await readFile(files.app, 'utf8')).includes(token));
	await assert.rejects(readFile(files.config), { code: 'ENOENT' });
	const reopened = new DeviceAccess(files.app);
	const device = await reopened.identify(token);
	assert.ok(device);
	assert.equal(device.name, 'Phone');
	assert.equal(await reopened.identify('invented'), undefined);
	await reopened.revoke(device.id);
	assert.equal(await reopened.identify(token), undefined);
	assert.equal(await access.identify(token), undefined);
});

test('pairing expires and wrong codes exhaust a bounded number of attempts', async (t) => {
	const { files } = await fixture(t);
	let now = 0;
	const access = new DeviceAccess(files.app, () => now);
	const expired = access.createPairing();
	now = expired.expires;
	await assert.rejects(access.pair(expired.code, 'Phone'), UserError);
	const limited = access.createPairing();
	for (let attempt = 0; attempt < 10; attempt++)
		await assert.rejects(access.pair('incorrect', 'Phone'), UserError);
	await assert.rejects(access.pair(limited.code, 'Phone'), /expired/);
	const fresh = access.createPairing();
	assert.ok(await access.identify(await access.pair(fresh.code, 'Phone')));
});

test('several notes at a time do not overwrite each other', async (t) => {
	const { files, access } = await fixture(t);
	const pairing = access.createPairing();
	const [token] = await Promise.all([
		access.pair(pairing.code, 'Phone'),
		setMonitoringEnabled(files.app, true),
		noteOutages(files.app, { barn: '2026-10-12T00:10:00.000Z' })
	]);
	assert.ok(await access.identify(token));
	const notes = await installationNotes(files.app);
	assert.deepEqual(Object.keys(notes).sort(), ['devices', 'monitoring', 'outages']);
});

test('device access works while the settings cannot be read, and leaves those as they are', async (t) => {
	const { files, store, access } = await fixture(t);
	// Settings of version 1.0 are converted together, so app.json still holds its part.
	const streams = 'invalid camera settings';
	await writeJson(files.config, { detectors: [] });
	await writeJson(files.app, { streams });
	await assert.rejects(store.read(), /Check app\.json: streams/);
	const token = await access.pair(access.createPairing().code, 'Phone');
	assert.equal((await access.identify(token))?.name, 'Phone');
	assert.equal(JSON.parse(await readFile(files.app, 'utf8')).streams, streams);
});

test('recovering settings leaves access as it is now, without reviving a revoked browser', async (t) => {
	const { files, store, access } = await fixture(t);
	const oldToken = await access.pair(access.createPairing().code, 'Old phone');
	await store.saveCamera(camera);
	await access.revoke((await access.identify(oldToken))!.id);
	const currentToken = await access.pair(access.createPairing().code, 'New phone');
	await writeFile(files.config, '{broken');
	await store.recover();
	assert.equal(await access.identify(oldToken), undefined);
	assert.ok(await access.identify(currentToken));
	// A damaged file knows nobody, and the settings do not depend on it.
	await writeFile(files.app, '{broken');
	assert.equal(await access.identify(currentToken), undefined);
	assert.deepEqual(Object.values((await store.read()).cameras), [camera]);
	assert.ok(await access.identify(await access.pair(access.createPairing().code, 'Phone')));
});

test('local access requires both the actual loopback peer and a loopback host; forwarded headers grant nothing', () => {
	const url = new URL('http://127.0.0.1');
	assert.equal(localDashboard('127.0.0.1', url, new Request(url)), true);
	assert.equal(
		localDashboard(
			'192.168.1.9',
			url,
			new Request(url, { headers: { 'X-Forwarded-For': '127.0.0.1' } })
		),
		false
	);
	assert.equal(localDashboard('', url, new Request(url)), false);
	for (const header of ['Forwarded', 'X-Forwarded-For', 'X-Forwarded-Host', 'X-Real-IP', 'Via'])
		assert.equal(
			localDashboard('127.0.0.1', url, new Request(url, { headers: { [header]: '203.0.113.7' } })),
			false,
			`a proxy on this computer that sends ${header} is not the local dashboard`
		);
	assert.equal(
		localDashboard('127.0.0.1', new URL('http://camera.example.test'), new Request(url)),
		false
	);
	assert.equal(
		localDashboard(
			'127.0.0.1',
			url,
			new Request(url, { headers: { Origin: 'https://other.example.test' } })
		),
		false
	);
	assert.equal(
		localDashboard(
			'127.0.0.1',
			url,
			new Request(url, { headers: { 'Sec-Fetch-Site': 'cross-site' } })
		),
		false
	);
});
