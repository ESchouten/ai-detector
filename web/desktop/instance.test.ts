import assert from 'node:assert/strict';
import { test } from 'node:test';
import { mkdtemp, readFile, rm, stat, writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { createHmac } from 'node:crypto';
import { fork, spawnSync } from 'node:child_process';
import { once } from 'node:events';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { DesktopInstance, CONTROL_PATH } from './instance.ts';
import { instanceServer } from './fixtures/instance-server.ts';

async function fixture(t: { after(fn: () => Promise<unknown> | void): void }) {
	const directory = await mkdtemp(path.join(tmpdir(), 'ai-instance-'));
	t.after(() => rm(directory, { recursive: true, force: true }));
	const instance = new DesktopInstance(directory);
	let quits = 0;
	let resolveQuit!: () => void;
	const quitRequested = new Promise<void>((resolve) => {
		resolveQuit = resolve;
	});
	const server = instanceServer(instance, () => {
		quits++;
		resolveQuit();
	});
	await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
	t.after(
		() =>
			new Promise<void>((resolve, reject) =>
				server.close((error) => (error ? reject(error) : resolve()))
			)
	);
	const port = (server.address() as { port: number }).port;
	instance.publish(port);
	return { instance, port, directory, server, quitRequested, quits: () => quits };
}

test('a second launcher authenticates the existing dashboard without publishing another identity', async (t) => {
	const { instance, directory, port } = await fixture(t);
	const before = await readFile(path.join(directory, 'desktop-instance.json'), 'utf8');
	const second = new DesktopInstance(directory);
	assert.equal(await second.existing(port), true);
	assert.equal(await readFile(path.join(directory, 'desktop-instance.json'), 'utf8'), before);
	if (process.platform !== 'win32')
		assert.equal((await stat(path.join(directory, 'desktop-instance.json'))).mode & 0o777, 0o600);
	second.remove();
	assert.equal(await instance.existing(port), true);
});

test('unrelated services, redirects, stale and another user identity are never treated as the app', async (t) => {
	const { instance, directory, port } = await fixture(t);
	const token = path.join(directory, 'desktop-instance.json');
	await writeFile(token, JSON.stringify({ port, token: 'wrong-secret' }));
	assert.equal(await instance.existing(port, false, 100), false);
	assert.equal(await instance.existing(port + 1, false, 100), false);
	const server = createServer((_, response) => {
		response.writeHead(302, { location: 'https://example.com' });
		response.end();
	});
	await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
	t.after(() => new Promise<void>((resolve) => server.close(() => resolve())));
	const otherPort = (server.address() as { port: number }).port;
	await writeFile(token, JSON.stringify({ port: otherPort, token: 'wrong-secret' }));
	assert.equal(await instance.existing(otherPort, false, 100), false);
});

test('quit requires an authenticated request; probing alone never stops monitoring', async (t) => {
	const { instance, port, quits, quitRequested, directory } = await fixture(t);
	const forged = await fetch(`http://127.0.0.1:${port}${CONTROL_PATH}`, {
		method: 'POST',
		headers: {
			'X-AI-Detector-Challenge': 'a'.repeat(64),
			Authorization: 'forged'
		}
	});
	assert.equal(forged.status, 403);
	assert.equal(quits(), 0);
	assert.equal(await instance.existing(port), true);
	assert.equal(quits(), 0);
	const saved = JSON.parse(await readFile(path.join(directory, 'desktop-instance.json'), 'utf8'));
	const challenge = 'b'.repeat(64);
	const authorization = createHmac('sha256', saved.token)
		.update(`ai-detector-desktop/1:quit:${challenge}`)
		.digest('hex');
	const accepted = await fetch(`http://127.0.0.1:${port}${CONTROL_PATH}`, {
		method: 'POST',
		headers: { 'X-AI-Detector-Challenge': challenge, Authorization: authorization }
	});
	assert.equal(accepted.status, 200);
	await quitRequested;
	assert.equal(quits(), 1);
});

test('instance removal never deletes a replacement launcher identity', async (t) => {
	const { instance, port, directory } = await fixture(t);
	const replacement = new DesktopInstance(directory);
	replacement.publish(port);
	instance.remove();
	assert.ok(await readFile(path.join(directory, 'desktop-instance.json')));
	replacement.remove();
	await assert.rejects(readFile(path.join(directory, 'desktop-instance.json')), { code: 'ENOENT' });
});

test('a launch retries a stale identity while the new server publishes its record', async (t) => {
	const { instance, port, directory, server } = await fixture(t);
	await writeFile(
		path.join(directory, 'desktop-instance.json'),
		JSON.stringify({ port, token: 'previous-instance' })
	);
	server.prependOnceListener('request', () => instance.publish(port));
	assert.equal(await instance.existing(port, false, 1000), true);
});

for (const success of [true, false]) {
	test(`quit waits for the owner and preserves its shutdown result (${success})`, async (t) => {
		const directory = await mkdtemp(path.join(tmpdir(), 'ai-drain-'));
		t.after(() => rm(directory, { recursive: true, force: true }));
		const child = fork(new URL('./fixtures/instance-server.ts', import.meta.url), {
			env: { ...process.env, TEST_DATA: directory, FAIL_SHUTDOWN: String(!success) },
			silent: true
		});
		t.after(() => {
			child.kill();
		});
		const [message] = await once(child, 'message');
		const instance = new DesktopInstance(directory);
		// The menu's Quit does not know the port when app.json cannot be read.
		assert.equal(await instance.existing(undefined, true), success);
		// Asked of the system: Node may hear of the exit a moment later.
		assert.throws(
			() => process.kill(child.pid!, 0),
			{ code: 'ESRCH' },
			'Acknowledging quit is not the same as finishing shutdown'
		);
		assert.equal(await instance.existing(message.port, true), true);
	});
}

test('shutdown receipts apply only to the connected owner', async (t) => {
	const { instance, directory, port } = await fixture(t);
	const menu = new DesktopInstance(directory);
	assert.equal(await menu.existing(port), true);
	instance.completeShutdown(false);
	assert.equal(menu.shutdownResult(), false);
	const replacement = new DesktopInstance(directory);
	replacement.completeShutdown(true);
	assert.equal(menu.shutdownResult(), undefined);
});

test('a published copy that still runs keeps its port, even before it can answer', async (t) => {
	const directory = await mkdtemp(path.join(tmpdir(), 'ai-instance-'));
	t.after(() => rm(directory, { recursive: true, force: true }));
	const instance = new DesktopInstance(directory);
	const record = path.join(directory, 'desktop-instance.json');
	assert.equal(instance.running(8080), false);
	await writeFile(record, JSON.stringify({ port: 8080, token: 'starting', pid: process.pid }));
	assert.equal(instance.running(8080), true);
	assert.equal(instance.running(8081), false);
	const ended = spawnSync(process.execPath, ['-e', '']).pid;
	await writeFile(record, JSON.stringify({ port: 8080, token: 'crashed', pid: ended }));
	assert.equal(instance.running(8080), false);
});

test('a port the dashboard moved to joins the settings in app.json, which stay readable', async (t) => {
	const directory = await mkdtemp(path.join(tmpdir(), 'ai-instance-'));
	t.after(() => rm(directory, { recursive: true, force: true }));
	const app = path.join(directory, 'app.json');
	const instance = new DesktopInstance(directory);
	assert.equal(instance.savedPort(), undefined);
	await writeFile(app, JSON.stringify({ language: 'nl', monitoring: true }));
	instance.savePort(8080);
	assert.equal(new DesktopInstance(directory).savedPort(), 8080);
	assert.deepEqual(JSON.parse(await readFile(app, 'utf8')), {
		language: 'nl',
		monitoring: true,
		port: 8080
	});
	// Broken settings are the dashboard's to repair, not the desktop's to replace.
	await writeFile(app, '{"language": ');
	assert.equal(instance.savedPort(), undefined);
	instance.savePort(8081);
	assert.equal(await readFile(app, 'utf8'), '{"language": ');
});
