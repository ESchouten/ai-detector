import { spawn } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { existsSync } from 'node:fs';
import { rm } from 'node:fs/promises';
import path from 'node:path';
import { createInterface } from 'node:readline';
import type { KnownIndividual } from '../generated/contract.ts';
import type { AiConnection, Config } from '../schema.ts';
import { UserError } from '../user-error.ts';
import { writeJson } from './json-file.ts';
import { type DetectorLog, sanitizeTextForLogs as redact } from './logs.ts';
import {
	discoverNvidia,
	needsNvidiaRuntime,
	prepareNvidiaRuntime,
	type DetectorCommand
} from './nvidia-runtime.ts';

export interface DetectorOptions {
	executable: string;
	dataDirectory: string;
	/** Takes in whom an outside system knows now. */
	meet?: (kind: string, individuals: KnownIndividual[]) => Promise<void>;
}

/** Temporary configuration checks and runtime dependencies, before process supervision begins. */
export class DetectorPreparation {
	private options: DetectorOptions;
	private log: DetectorLog;
	private report: (message: string) => void;
	constructor(options: DetectorOptions, log: DetectorLog, report: (message: string) => void) {
		this.options = options;
		this.log = log;
		this.report = report;
	}
	validate(config: Config, signal?: AbortSignal): Promise<void> {
		return this.checkFile('check', config, ['--check-config', '--config'], 30000, signal);
	}

	/** The settings as saved. That writes no file: a full disk must not keep monitoring off. */
	async validateSaved(signal: AbortSignal): Promise<void> {
		const file = path.join(this.options.dataDirectory, 'config.json');
		const args = ['--check-config', '--config', file];
		await this.runCheck(this.options.executable, args, 30000, signal);
	}

	testConnection(connection: AiConnection, signal?: AbortSignal): Promise<void> {
		return this.checkFile('vlm-check', connection, ['--test-vlm'], 45000, signal);
	}

	/** Runs the detector with these arguments and a temporary file that holds `value`. */
	private async checkFile(
		name: string,
		value: unknown,
		args: string[],
		timeout: number,
		signal?: AbortSignal
	): Promise<void> {
		const file = path.join(this.options.dataDirectory, `${name}-${randomUUID()}.json`);
		try {
			await writeJson(file, value);
			await this.runCheck(this.options.executable, [...args, file], timeout, signal);
		} finally {
			await rm(file, { force: true });
		}
	}

	async command(config: Config, signal: AbortSignal): Promise<DetectorCommand> {
		let command: DetectorCommand = { file: this.options.executable, args: [] };
		const bundleDirectory = path.join(path.dirname(this.options.executable), 'nvidia-runtime');
		if (needsNvidiaRuntime(config, process.platform) && existsSync(bundleDirectory)) {
			const device = await discoverNvidia(signal);
			if (device) {
				this.log.append(
					`Selected NVIDIA acceleration on ${device.name}; CUDA with optional direct TensorRT\n`
				);
				try {
					command = await prepareNvidiaRuntime({
						bundleDirectory,
						dataDirectory: this.options.dataDirectory,
						device,
						signal,
						run: (file, args, timeout, env) => this.runCheck(file, args, timeout, signal, env),
						report: (message) => {
							this.report(message);
							this.log.append(`${new Date().toISOString()} ${message}\n`);
						}
					});
				} catch (error) {
					signal.throwIfAborted();
					this.log.append(`\nNVIDIA preparation failed: ${String(error)}\n`);
					if (!(error instanceof UserError && error.helpUrl))
						throw new UserError(
							'NVIDIA acceleration could not be prepared. Check your internet connection and graphics driver, then try again. Details are available below.'
						);
					// Windows ML also runs on an older driver, so the alerts go on until it is updated.
					command.advice = error;
				}
			}
		}
		return {
			...command,
			args: [
				...command.args,
				'--config',
				path.join(this.options.dataDirectory, 'config.json'),
				'--data-dir',
				this.options.dataDirectory,
				'--managed'
			]
		};
	}

	private runCheck(
		file: string,
		args: string[],
		timeout: number,
		signal?: AbortSignal,
		env?: NodeJS.ProcessEnv
	): Promise<string> {
		return new Promise((resolve, reject) => {
			const child = spawn(file, args, {
				cwd: this.options.dataDirectory,
				windowsHide: true,
				timeout,
				signal,
				env,
				killSignal: 'SIGKILL',
				stdio: ['ignore', 'pipe', 'pipe']
			});
			let output = '';
			for (const input of [child.stdout, child.stderr]) {
				createInterface({ input, crlfDelay: Infinity }).on('line', (line) => {
					this.log.append(line + '\n');
					output = (output + line + '\n').slice(-4000);
				});
			}
			let startError: Error | undefined;
			child.once('error', (error) => {
				startError = error;
			});
			// Abort emits an error before the process has exited. Keep the temporary
			// configuration and this operation alive until its streams are closed.
			child.once('close', (code) => {
				if (signal?.aborted) reject(signal.reason);
				else if (startError)
					reject(
						new UserError(
							'Could not open the detector. Extract the complete download and keep its files together.'
						)
					);
				else if (code === 0) resolve(output);
				else
					reject(
						new UserError(
							redact(output.trim()) || 'The detector check did not finish. Please try again.'
						)
					);
			});
		});
	}
}
