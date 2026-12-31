import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { chmod, copyFile, mkdir, readFile, readdir, rm, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { test, type TestContext } from 'node:test';
import { promisify } from 'node:util';
import {
	needsNvidiaRuntime,
	prepareNvidiaRuntime,
	selectNvidiaDevice
} from '../src/lib/server/nvidia-runtime.ts';
import { readJson, writeJson } from '../src/lib/server/json-file.ts';
import { ManagedDetector } from '../src/lib/server/managed-detector.ts';
import { installationNotes } from '../src/lib/server/installation-notes.ts';
import { settings } from './support/configuration.ts';
import { temporaryDirectory } from './support/files.ts';
import { waitFor } from './support/timers.ts';

const execute = promisify(execFile);
const cameras = { barn: { source: 'video.mp4' } };
const detecting = (changes: object) =>
	settings({ cameras, detectors: { activity: { cameras: { barn: {} }, ...changes } } });
const config = detecting({ yolo: { model: 'model.pt' } });
const device = {
	uuid: 'GPU-00000000-0000-0000-0000-000000000001',
	name: 'NVIDIA RTX 5060',
	capability: 12,
	driver: 580,
	driverVersion: '580.88'
};
const posixOnly = { skip: process.platform === 'win32' };

test('Windows automatic model inference prepares a CUDA runtime', () => {
	assert.ok(needsNvidiaRuntime(config, 'win32'));
	assert.ok(!needsNvidiaRuntime(config, 'darwin'));
	assert.ok(!needsNvidiaRuntime(config, 'linux'));
	assert.ok(
		!needsNvidiaRuntime({ ...config, onnx: { provider: 'CPUExecutionProvider' } }, 'win32')
	);
	assert.ok(!needsNvidiaRuntime(detecting({ yolo: null }), 'win32'));
});

test('device discovery skips unsupported GPUs and malformed driver output', () => {
	const gpu = selectNvidiaDevice(
		`GPU-old, NVIDIA GTX 1060, 6.1, 572.83\r\n${device.uuid}, NVIDIA RTX 5060, 12.0, 580.88\r\n`
	);
	assert.deepEqual(gpu, device);
	assert.equal(selectNvidiaDevice(''), undefined);
	assert.equal(selectNvidiaDevice('NVIDIA-SMI has failed'), undefined);
	assert.equal(selectNvidiaDevice('GPU-one, NVIDIA, N/A, 580.88'), undefined);
});

/** What a start uses once the installation that went on during the one before it is done. */
async function prepareCompletely(options: Parameters<typeof prepareNvidiaRuntime>[0]) {
	const command = await prepareNvidiaRuntime(options);
	return (await command.later?.()) ? prepareNvidiaRuntime(options) : command;
}

async function fixture(t: TestContext) {
	const abort = new AbortController();
	const cleanup: (() => void | Promise<void>)[] = [];
	t.after(async () => {
		abort.abort();
		for (const dispose of cleanup.reverse()) await dispose();
	});
	const root = await temporaryDirectory(t, 'nvidia bundle ');
	const data = await temporaryDirectory(t, 'nvidia data ');
	const bundle = path.join(root, 'nvidia-runtime');
	await mkdir(bundle);
	await copyFile(new URL('./fixtures/nvidia-uv.cjs', import.meta.url), path.join(bundle, 'uv.exe'));
	await copyFile(
		new URL('./fixtures/nvidia-python.cjs', import.meta.url),
		path.join(bundle, 'python-fixture.cjs')
	);
	await chmod(path.join(bundle, 'uv.exe'), 0o755);
	await chmod(path.join(bundle, 'python-fixture.cjs'), 0o755);
	await copyFile(
		new URL('./fixtures/detector.mjs', import.meta.url),
		path.join(bundle, 'detector-fixture.mjs')
	);
	await writeJson(path.join(bundle, 'runtime.json'), { python: '3.12.14' });
	await writeJson(path.join(bundle, 'fixture.json'), {});
	await writeFile(path.join(bundle, 'pylock.cuda.toml'), 'CUDA dependencies');
	await writeFile(path.join(bundle, 'pylock.tensorrt.toml'), 'TensorRT dependencies');
	const messages: string[] = [];
	const options = {
		bundleDirectory: bundle,
		dataDirectory: data,
		device,
		signal: abort.signal,
		report: (message: string) => messages.push(message),
		run: async (file: string, args: string[], timeout: number, env: NodeJS.ProcessEnv) => {
			const command = execute(file, args, { timeout, env, signal: abort.signal });
			const closed = new Promise((resolve) => command.child.once('close', resolve));
			try {
				return (await command).stdout;
			} finally {
				await closed;
			}
		}
	};
	return { root, bundle, data, messages, options, cleanup };
}

async function windowsFixture(t: TestContext) {
	const fixtureData = await fixture(t);
	const { root, bundle, data } = fixtureData;
	const descriptor = Object.getOwnPropertyDescriptor(process, 'platform')!;
	const previousPath = process.env.PATH;
	fixtureData.cleanup.push(() => {
		Object.defineProperty(process, 'platform', descriptor);
		process.env.PATH = previousPath;
	});
	Object.defineProperty(process, 'platform', { value: 'win32' });
	await writeFile(
		path.join(root, 'nvidia-smi'),
		'#!/bin/sh\necho "' + device.uuid + ', NVIDIA RTX 5060, 12.0, 580.88"\n',
		{ mode: 0o755 }
	);
	process.env.PATH = root + path.delimiter + previousPath;
	const executable = path.join(root, 'detector.mjs');
	await copyFile(path.join(bundle, 'detector-fixture.mjs'), executable);
	await chmod(executable, 0o755);
	await writeJson(path.join(data, 'config.json'), config);
	const detector = new ManagedDetector({ executable, dataDirectory: data });
	fixtureData.cleanup.push(() => detector.stop());
	return { ...fixtureData, detector };
}

/** The installer announces itself before it has written its process id. */
async function installerPid(bundle: string) {
	let pid = 0;
	await waitFor(async () => {
		pid = Number(await readFile(path.join(bundle, 'install-pid.txt'), 'utf8').catch(() => ''));
		return pid > 0;
	});
	return pid;
}

/** Each time that uv was started: its arguments and its cache. */
async function commandsOf(bundle: string): Promise<{ args: string[]; cache: string }[]> {
	const lines = (await readFile(path.join(bundle, 'commands.jsonl'), 'utf8')).trim().split('\n');
	return lines.map((line) => JSON.parse(line));
}

test(
	'Windows starts the cached CUDA environment and stops it through stdin',
	posixOnly,
	async (t) => {
		const { detector, data } = await windowsFixture(t);
		await detector.start();
		await waitFor(async () => (await detector.log.read()).includes('Using NVIDIA runtime'));
		assert.equal(detector.status().phase, 'running');
		assert.match(await detector.log.read(), /GPU-00000000/);
		assert.match(await detector.log.read(), /NVIDIA acceleration on NVIDIA RTX 5060/);
		await detector.stop();
		assert.equal(await readFile(path.join(data, 'flushed.txt'), 'utf8'), 'flushed');
		assert.equal(detector.status().phase, 'stopped');
	}
);

for (const provider of [undefined, 'NvTensorRTRTXExecutionProvider']) {
	test(
		provider
			? `an explicit ${provider} choice keeps the bundled detector on NVIDIA`
			: 'a Windows computer without a supported NVIDIA GPU keeps the bundled detector',
		posixOnly,
		async (t) => {
			const { detector, data, root, bundle } = await windowsFixture(t);
			if (provider) {
				await writeJson(path.join(data, 'config.json'), { ...config, onnx: { provider } });
			} else {
				await writeFile(path.join(root, 'nvidia-smi'), '#!/bin/sh\nexit 1\n');
			}
			await detector.start();
			await waitFor(async () => (await detector.log.read()).includes('Camera rtsp://'));
			assert.equal(detector.status().phase, 'running');
			assert.doesNotMatch(await detector.log.read(), /Using NVIDIA runtime/);
			await assert.rejects(readFile(path.join(bundle, 'commands.jsonl')), { code: 'ENOENT' });
			await detector.stop();
		}
	);
}

test(
	'an older driver keeps the bundled detector and asks for a newer one',
	posixOnly,
	async (t) => {
		const { detector, root, bundle } = await windowsFixture(t);
		const card = `${device.uuid}, NVIDIA RTX 5060, 12.0, `;
		await writeFile(path.join(root, 'nvidia-smi'), `#!/bin/sh\necho "${card}579.10"\n`);
		await detector.start();
		await waitFor(async () => (await detector.log.read()).includes('Camera rtsp://'));
		assert.equal(detector.status().phase, 'running');
		assert.match(detector.status().notice ?? '', /Update the NVIDIA graphics driver/);
		assert.match(detector.status().helpUrl ?? '', /nvidia\.com/);
		await assert.rejects(readFile(path.join(bundle, 'commands.jsonl')), { code: 'ENOENT' });
		await detector.stop();
		await writeFile(path.join(root, 'nvidia-smi'), `#!/bin/sh\necho "${card}580.88"\n`);
		await detector.start();
		await waitFor(async () => (await detector.log.read()).includes('Using NVIDIA runtime'));
		assert.equal(detector.status().notice, undefined);
		await detector.stop();
	}
);

test(
	'an installation failure keeps diagnostic details and offers a clean retry',
	posixOnly,
	async (t) => {
		const { detector, bundle, data } = await windowsFixture(t);
		await writeJson(path.join(bundle, 'fixture.json'), { installFailure: true });
		await detector.start();
		assert.equal(detector.status().phase, 'failed');
		assert.match(detector.status().message, /NVIDIA acceleration could not be prepared/);
		assert.match(await detector.log.read(), /hash mismatch/);
		assert.equal((await installationNotes(path.join(data, 'app.json'))).monitoring, undefined);
		await writeJson(path.join(bundle, 'fixture.json'), {});
		await detector.start();
		await waitFor(async () => (await detector.log.read()).includes('Using NVIDIA runtime'));
		assert.equal(detector.status().phase, 'running');
		await detector.stop();
	}
);

test(
	'pausing during the NVIDIA download ends the installer and enables no monitoring',
	posixOnly,
	async (t) => {
		const { detector, bundle, data } = await windowsFixture(t);
		await writeJson(path.join(bundle, 'fixture.json'), { holdInstall: true });
		const starting = detector.start();
		await waitFor(async () => (await detector.log.read()).includes('Downloading GPU packages'));
		const pid = await installerPid(bundle);
		await detector.stop();
		await starting;
		assert.throws(() => process.kill(pid, 0), { code: 'ESRCH' });
		assert.equal(detector.status().phase, 'stopped');
		assert.equal((await installationNotes(path.join(data, 'app.json'))).monitoring, undefined);
		await assert.rejects(readFile(path.join(data, 'starts.txt')), { code: 'ENOENT' });
		const [runtime] = await readdir(path.join(data, 'runtimes/nvidia'));
		assert.equal(await readJson(path.join(data, 'runtimes/nvidia', runtime, 'ready.json')), null);
	}
);

test(
	'dependencies are cached separately from app code and checked before every launch',
	posixOnly,
	async (t) => {
		const { bundle, data, messages, options } = await fixture(t);
		await writeFile(path.join(bundle, 'pylock.cuda.toml'), 'torch==2.15.0 idna==3.10');
		const first = await prepareCompletely(options);
		assert.ok(first.file.startsWith(data));
		assert.deepEqual(first.args, ['-I', '-u', path.join(bundle, 'run.py'), '--prefer-tensorrt']);
		assert.equal(first.env?.CUDA_VISIBLE_DEVICES, device.uuid);
		const commands = await commandsOf(bundle);
		assert.equal(commands.length, 3);
		assert.equal(commands[0].args[0], 'venv');
		assert.ok(commands[1].args.includes('--require-hashes'));
		assert.ok(commands[1].args.includes('--only-binary'));
		assert.ok(commands[0].cache.startsWith(data));
		assert.match(messages.join('\n'), /Downloading and installing/);
		await writeFile(path.join(bundle, 'run.py'), '# Updated application code');
		const second = await prepareCompletely(options);
		assert.equal(second.file, first.file);
		assert.equal((await commandsOf(bundle)).length, 3);
		assert.equal(
			(await readFile(path.join(bundle, 'gpu-checks.txt'), 'utf8')).trim().split('\n').length,
			3
		);
		assert.deepEqual(
			await readJson(path.join(path.dirname(path.dirname(first.file)), 'ready.json')),
			{ python: '3.12.14' }
		);
		// A version with other packages takes away what only the one before it used.
		await writeFile(path.join(bundle, 'pylock.cuda.toml'), 'torch==2.16.0 idna==3.10');
		const changed = await prepareCompletely(options);
		assert.notEqual(changed.file, first.file);
		const [environment, ...others] = await readdir(path.join(data, 'runtimes/nvidia'));
		assert.ok(changed.file.includes(environment));
		assert.deepEqual(others, []);
		const last = (await commandsOf(bundle)).at(-1);
		assert.deepEqual(last?.args, ['cache', 'clean', '--no-config', 'torch']);
	}
);

for (const failure of ['installFailure', 'gpuFailure']) {
	test(
		`${failure} remains visible and does not publish a completed environment`,
		posixOnly,
		async (t) => {
			const { bundle, data, options } = await fixture(t);
			await writeJson(path.join(bundle, 'fixture.json'), { [failure]: true });
			await assert.rejects(prepareNvidiaRuntime(options), /hash mismatch|driver is unavailable/);
			const [folder] = await readdir(path.join(data, 'runtimes/nvidia'));
			assert.equal(await readJson(path.join(data, 'runtimes/nvidia', folder, 'ready.json')), null);
			await writeJson(path.join(bundle, 'fixture.json'), {});
			await prepareCompletely(options);
			const commands = await commandsOf(bundle);
			assert.equal(commands.filter((command) => command.args[0] === 'venv').length, 1);
			assert.equal(commands.filter((command) => command.args[0] === 'pip').length, 3);
		}
	);
}

test(
	'a driver before 580 gets upgrade guidance before downloading anything',
	posixOnly,
	async (t) => {
		const { data, options } = await fixture(t);
		await assert.rejects(
			prepareNvidiaRuntime({ ...options, device: { ...device, driver: 579 } }),
			/Update the NVIDIA graphics driver/
		);
		assert.deepEqual(await readdir(data), []);
	}
);

test('the oldest driver that runs CUDA 13 gets it with its TensorRT', posixOnly, async (t) => {
	const { bundle, options } = await fixture(t);
	const command = await prepareCompletely({
		...options,
		device: { ...device, name: 'RTX 3060', capability: 8.6, driver: 580 }
	});
	assert.ok(command.args.includes('--prefer-tensorrt'));
	const [, sync, install] = await commandsOf(bundle);
	assert.equal(sync.args.at(-1), path.join(bundle, 'pylock.cuda.toml'));
	assert.equal(install.args.at(-1), path.join(bundle, 'pylock.tensorrt.toml'));
	assert.ok(install.args.includes('tensorrt-cu13'));
});

for (const failure of ['tensorRtInstallFailure', 'tensorRtCheckFailure']) {
	test(`${failure} preserves CUDA and defers the optional optimization`, posixOnly, async (t) => {
		const { bundle, options, messages } = await fixture(t);
		await writeJson(path.join(bundle, 'fixture.json'), { [failure]: true });
		const first = await prepareCompletely(options);
		assert.ok(!first.args.includes('--prefer-tensorrt'));
		const commands = await readFile(path.join(bundle, 'commands.jsonl'), 'utf8');
		await writeJson(path.join(bundle, 'fixture.json'), {});
		const second = await prepareCompletely(options);
		assert.equal(second.file, first.file);
		assert.ok(!second.args.includes('--prefer-tensorrt'));
		assert.equal(await readFile(path.join(bundle, 'commands.jsonl'), 'utf8'), commands);
		assert.match(messages.join('\n'), /Using PyTorch\/CUDA/);
		assert.match(messages.join('\n'), /deferred/);
		const runtime = path.dirname(path.dirname(first.file));
		assert.ok(await readJson(path.join(runtime, 'ready.json')));
		assert.equal(
			(await readJson<{ ready: boolean }>(path.join(runtime, 'tensorrt.json')))?.ready,
			false
		);
	});
}

for (const change of ['retry time', 'dependencies', 'driver']) {
	test(`a TensorRT failure is retried after a change in ${change}`, posixOnly, async (t) => {
		const { bundle, options } = await fixture(t);
		await writeJson(path.join(bundle, 'fixture.json'), { tensorRtInstallFailure: true });
		const first = await prepareCompletely(options);
		const marker = path.join(path.dirname(path.dirname(first.file)), 'tensorrt.json');
		await writeJson(path.join(bundle, 'fixture.json'), {});
		if (change === 'retry time') {
			await writeJson(marker, {
				...(await readJson<Record<string, unknown>>(marker)),
				retryAfter: 0
			});
		} else if (change === 'dependencies') {
			await writeFile(path.join(bundle, 'pylock.tensorrt.toml'), 'updated optional dependencies');
		} else {
			options.device = { ...device, driverVersion: '581.04' };
		}
		const second = await prepareCompletely(options);
		assert.equal(second.file, first.file, 'CUDA must not be installed again');
		assert.ok(second.args.includes('--prefer-tensorrt'));
		assert.equal((await readJson<{ ready: boolean }>(marker))?.ready, true);
		assert.equal((await commandsOf(bundle)).length, 4);
	});
}

test('older CUDA GPUs do not download TensorRT', posixOnly, async (t) => {
	const { bundle, options } = await fixture(t);
	const command = await prepareCompletely({
		...options,
		device: { ...device, name: 'RTX 2060', capability: 7.5 }
	});
	assert.ok(!command.args.includes('--prefer-tensorrt'));
	const commands = await readFile(path.join(bundle, 'commands.jsonl'), 'utf8');
	assert.doesNotMatch(commands, /pylock\.tensorrt/);
});

test('missing optional payload does not disable working CUDA', posixOnly, async (t) => {
	const { bundle, options, messages } = await fixture(t);
	await rm(path.join(bundle, 'pylock.tensorrt.toml'));
	const command = await prepareCompletely(options);
	assert.ok(!command.args.includes('--prefer-tensorrt'));
	assert.match(messages.join('\n'), /TensorRT could not be prepared/);
});

test(
	'monitoring runs on CUDA while TensorRT is installed and restarts once with it',
	posixOnly,
	async (t) => {
		const { detector, bundle, data } = await windowsFixture(t);
		await writeJson(path.join(bundle, 'fixture.json'), { holdTensorRtInstall: true });
		await detector.start();
		const pid = await installerPid(bundle);
		await waitFor(async () => detector.status().phase === 'running');
		// Other settings restart the detector and leave the download alone.
		await detector.apply();
		await waitFor(async () => detector.status().phase === 'running');
		process.kill(pid, 0);
		await detector.stop();
		assert.throws(() => process.kill(pid, 0), { code: 'ESRCH' });
		assert.equal(detector.status().phase, 'stopped');
		const [runtime] = await readdir(path.join(data, 'runtimes/nvidia'));
		const marker = path.join(data, 'runtimes/nvidia', runtime, 'tensorrt.json');
		assert.equal(await readJson(marker), null);
		await writeJson(path.join(bundle, 'fixture.json'), {});
		await detector.start();
		await waitFor(async () =>
			(await detector.log.read()).includes('Faster detection is installed')
		);
		await waitFor(async () => detector.status().phase === 'running');
		assert.equal((await readJson<{ ready: boolean }>(marker))?.ready, true);
		await detector.stop();
		const commands = await readFile(path.join(bundle, 'commands.jsonl'), 'utf8');
		assert.equal(commands.split('pylock.tensorrt').length - 1, 2);
	}
);
