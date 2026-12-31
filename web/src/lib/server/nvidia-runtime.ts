import { execFile } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync } from 'node:fs';
import { mkdir, readdir, readFile, rm } from 'node:fs/promises';
import path from 'node:path';
import { promisify } from 'node:util';
import type { Config } from '../schema.ts';
import { UserError } from '../user-error.ts';
import { readJson, writeJson } from './json-file.ts';
import { webLog } from './web-log.ts';

const execute = promisify(execFile);
/** The first driver branch that runs CUDA 13. */
const OLDEST_DRIVER = 580;
const NVIDIA_DRIVER_HELP = 'https://www.nvidia.com/drivers/';

interface NvidiaDevice {
	uuid: string;
	name: string;
	driver: number;
	driverVersion: string;
	capability: number;
}

export interface DetectorCommand {
	file: string;
	args: string[];
	env?: NodeJS.ProcessEnv;
	/** What a person can do for faster detection, such as a newer driver. */
	advice?: UserError;
	/** Installs what only makes detection faster, while it runs. True when that is there from the next start. */
	later?: () => Promise<boolean>;
}

interface Preparation {
	bundleDirectory: string;
	dataDirectory: string;
	device: NvidiaDevice;
	signal: AbortSignal;
	run: (file: string, args: string[], timeout: number, env: NodeJS.ProcessEnv) => Promise<string>;
	report: (message: string) => void;
}

/** Automatic Windows inference prefers native CUDA; explicit provider choices win. */
export function needsNvidiaRuntime(config: Config, platform: string): boolean {
	return (
		platform === 'win32' &&
		!config.onnx?.provider &&
		Object.values(config.detectors).some(({ yolo }) => yolo != null)
	);
}

export function selectNvidiaDevice(output: string): NvidiaDevice | undefined {
	return output
		.trim()
		.split('\n')
		.map((line) => {
			const [uuid, name, capability, driver] = line.split(',').map((part) => part.trim());
			return {
				uuid,
				name,
				capability: Number(capability),
				driver: Number(driver?.split('.')[0]),
				driverVersion: driver
			};
		})
		.find(
			(device) =>
				device.uuid && device.name && device.capability >= 7.5 && Number.isFinite(device.driver)
		);
}

export async function discoverNvidia(signal: AbortSignal): Promise<NvidiaDevice | undefined> {
	const command = execute(
		'nvidia-smi',
		['--query-gpu=uuid,name,compute_cap,driver_version', '--format=csv,noheader,nounits'],
		{ signal, timeout: 5000, windowsHide: true }
	);
	const closed = new Promise((resolve) => command.child.once('close', resolve));
	try {
		const { stdout } = await command;
		return selectNvidiaDevice(stdout);
	} catch {
		signal.throwIfAborted();
		// No working NVIDIA driver/tool means no usable CUDA device to prepare.
		return undefined;
	} finally {
		await closed;
	}
}

/** uv owns downloads/installations; a completion marker is published only after a GPU check. */
export async function prepareNvidiaRuntime(options: Preparation): Promise<DetectorCommand> {
	const { bundleDirectory, dataDirectory, device, signal, run, report } = options;
	if (device.driver < OLDEST_DRIVER) {
		throw new UserError(
			'Update the NVIDIA graphics driver, then try again to enable GPU acceleration.',
			{ helpUrl: NVIDIA_DRIVER_HELP }
		);
	}
	const manifest = await readJson<{ python: string }>(path.join(bundleDirectory, 'runtime.json'));
	if (!manifest)
		throw new UserError('The NVIDIA runtime files are missing. Reinstall AI Detector.');
	const lock = path.join(bundleDirectory, 'pylock.cuda.toml');
	const identity = createHash('sha256')
		.update(manifest.python)
		.update(await readFile(lock))
		.digest('hex')
		.slice(0, 20);
	const directory = path.join(dataDirectory, 'runtimes', 'nvidia', identity);
	const python = path.join(directory, /* @wc-ignore */ 'Scripts', 'python.exe');
	const ready = path.join(directory, 'ready.json');
	const prepared = existsSync(ready);
	const uv = path.join(bundleDirectory, 'uv.exe');
	const env = {
		...process.env,
		CUDA_VISIBLE_DEVICES: device.uuid,
		AI_DETECTOR_NVIDIA_DRIVER: device.driverVersion,
		UV_PYTHON_INSTALL_DIR: path.join(dataDirectory, 'runtimes', 'python'),
		UV_CACHE_DIR: path.join(dataDirectory, 'cache', 'uv'),
		UV_PYTHON_PREFERENCE: 'only-managed',
		UV_LINK_MODE: 'hardlink',
		MPLCONFIGDIR: path.join(dataDirectory, 'cache', 'matplotlib')
	};
	await mkdir(path.dirname(directory), { recursive: true });
	if (!prepared) {
		report('Preparing NVIDIA acceleration. The first download may take several minutes…');
		if (!existsSync(python)) {
			await run(uv, ['venv', '--no-config', '--python', manifest.python, directory], 300000, env);
		}
		report('Downloading and installing NVIDIA acceleration…');
		await run(
			uv,
			[
				'pip',
				'sync',
				'--no-config',
				'--python',
				python,
				'--only-binary',
				':all:',
				'--require-hashes',
				lock
			],
			1800000,
			env
		);
	}
	signal.throwIfAborted();
	report('Checking NVIDIA acceleration…');
	const command: DetectorCommand = {
		file: python,
		args: ['-I', '-u', path.join(bundleDirectory, 'run.py')],
		env
	};
	await run(command.file, [...command.args, '--check-cuda'], 60000, env);
	signal.throwIfAborted();
	if (!prepared) await writeJson(ready, { python: manifest.python });
	const finish = async () => {
		const faster =
			device.capability >= 8 && (await prepareTensorRt(options, command, uv, directory, env));
		try {
			await removeEarlier(options, uv, directory, env);
		} catch (error) {
			signal.throwIfAborted();
			webLog.warn('Could not remove earlier NVIDIA packages', error);
		}
		return faster;
	};
	// Monitoring does not wait for a download of two gigabytes that it can do without.
	if (device.capability >= 8 && !(await tensorRtInstalled(options, directory)))
		return { ...command, later: finish };
	if (await finish()) command.args.push('--prefer-tensorrt');
	return command;
}

/** The name and version of each package in an environment, as its folder says: `torch-2.16.0.dist-info`. */
async function packagesIn(environment: string): Promise<string[]> {
	const folder = path.join(environment, /* @wc-ignore */ 'Lib', 'site-packages');
	const names = existsSync(folder) ? await readdir(folder) : [];
	return names.filter((name) => name.endsWith('.dist-info'));
}

/**
 * Removes the environments of other versions of the application. uv's cache holds the same files
 * by hard link, so what this version does not use goes there first; the rest stays for the next.
 */
async function removeEarlier(
	{ run, report }: Preparation,
	uv: string,
	directory: string,
	env: NodeJS.ProcessEnv
): Promise<void> {
	const parent = path.dirname(directory);
	const used = await packagesIn(directory);
	for (const name of await readdir(parent)) {
		if (name === path.basename(directory)) continue;
		report('Removing NVIDIA packages of an earlier version…');
		const earlier = path.join(parent, name);
		const replaced = (await packagesIn(earlier)).filter((item) => !used.includes(item));
		if (replaced.length) {
			const packages = replaced.map((item) => item.split('-')[0]);
			await run(uv, ['cache', 'clean', '--no-config', ...packages], 300000, env);
		}
		await rm(earlier, { recursive: true, force: true });
	}
}

/** What an installation of TensorRT is for: these packages on this card and driver. */
async function tensorRtIdentity({ bundleDirectory, device }: Preparation): Promise<string> {
	return createHash('sha256')
		.update(device.driverVersion)
		.update(device.uuid)
		.update(await readFile(path.join(bundleDirectory, 'pylock.tensorrt.toml')))
		.digest('hex');
}

async function tensorRtInstalled(options: Preparation, directory: string): Promise<boolean> {
	const marker = await readJson<{ identity: string; ready: boolean }>(
		path.join(directory, 'tensorrt.json')
	);
	return marker?.ready === true && marker.identity === (await tensorRtIdentity(options));
}

/** Optional optimization: an unavailable TensorRT installation never disables working CUDA. */
async function prepareTensorRt(
	options: Preparation,
	command: DetectorCommand,
	uv: string,
	directory: string,
	env: NodeJS.ProcessEnv
): Promise<boolean> {
	const { bundleDirectory, signal, run, report } = options;
	const lock = path.join(bundleDirectory, 'pylock.tensorrt.toml');
	const marker = path.join(directory, 'tensorrt.json');
	let identity: string | undefined;
	try {
		identity = await tensorRtIdentity(options);
		const previous = await readJson<{ identity: string; ready: boolean; retryAfter?: number }>(
			marker
		);
		if (
			previous?.identity === identity &&
			!previous.ready &&
			Date.now() < (previous.retryAfter ?? 0)
		) {
			report('TensorRT preparation is deferred after an earlier failure. Using PyTorch/CUDA.');
			return false;
		}
		if (previous?.identity !== identity || !previous.ready) {
			report('Preparing faster NVIDIA detection. Downloading TensorRT once for this computer…');
			await run(
				uv,
				[
					'pip',
					'install',
					'--no-config',
					'--python',
					command.file,
					'--require-hashes',
					'--only-binary',
					':all:',
					'--no-binary',
					'tensorrt-cu13',
					'-r',
					lock
				],
				14400000,
				{ ...env, NVIDIA_TENSORRT_DISABLE_INTERNAL_PIP: '1' }
			);
		}
		signal.throwIfAborted();
		await run(command.file, [...command.args, '--check-tensorrt'], 60000, env);
		signal.throwIfAborted();
		await writeJson(marker, { identity, ready: true });
		return true;
	} catch (error) {
		signal.throwIfAborted();
		report(`TensorRT could not be prepared. Using PyTorch/CUDA. ${String(error)}`);
		if (identity) {
			await writeJson(marker, { identity, ready: false, retryAfter: Date.now() + 86400000 }).catch(
				(error) => report(`Could not save the TensorRT retry time: ${String(error)}`)
			);
		}
		return false;
	}
}
