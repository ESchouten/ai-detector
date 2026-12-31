import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process';
import path from 'node:path';
import { createInterface } from 'node:readline';
import { setTimeout as delay } from 'node:timers/promises';
import { plural } from '../format.ts';
import type { Contract } from '../generated/contract.ts';
import type { RuntimeStatus } from '../runtime.ts';
import { normalizeConfig } from '../configuration.ts';
import type { AiConnection, Config } from '../schema.ts';
import { UserError } from '../user-error.ts';
import { readJson } from './json-file.ts';
import { installationNotes, setMonitoringEnabled } from './installation-notes.ts';
import { DetectorLog, sanitizeTextForLogs as redact } from './logs.ts';
import type { DetectorCommand } from './nvidia-runtime.ts';
import { checked } from './contract.ts';
import { DetectorPreparation, type DetectorOptions } from './detector-preparation.ts';
import { LiveView } from './live-view.ts';
import { messageWords } from './message-words.ts';
import { followProviders } from './providers/following.ts';
import { RuntimeProgress } from './runtime-status.ts';
import { serialQueue } from './serial.ts';

const INITIAL_RESTART_DELAY_MS = 2000;
const MAX_RESTART_DELAY_MS = 30000;
const STABLE_RUN_MS = 10 * 60 * 1000;

type Message = Contract['status' | 'cameras' | 'picture' | 'frame'];
type Command = Contract['stop' | 'watch' | 'happened' | 'known' | 'words'];

/** What the detector says in a line of its output; nothing when that is not a message. */
function message(line: string): Message | undefined {
	try {
		const value = JSON.parse(line) as Message;
		return checked(value.type, value);
	} catch {
		return undefined;
	}
}

/** Nothing more once it was asked to stop. */
function tell(child: ChildProcessWithoutNullStreams, command: Command): void {
	if (child.stdin.writable) child.stdin.write(JSON.stringify(command) + '\n');
}

/** One owner for the detector process. Commands are serialized; polling has no side effects. */
export class ManagedDetector {
	readonly log: DetectorLog;
	/** What it sees now. */
	readonly live = new LiveView();
	private child: ChildProcessWithoutNullStreams | null = null;
	private stoppingChild = false;
	private finished: Promise<number | null> = Promise.resolve(0);
	/** What is installed while the detector runs. */
	private installing: Promise<void> | undefined;
	private readonly enqueue = serialQueue();
	private startup = new AbortController();
	private restartDelay = INITIAL_RESTART_DELAY_MS;
	/** Whether monitoring resumes with the application: `monitoring` in app.json. */
	private enabled = false;
	private state: RuntimeStatus;
	private readonly notes: string;
	private readonly preparation: DetectorPreparation;
	private readonly options: DetectorOptions;
	private progress = new RuntimeProgress();
	/** Why the detector last failed, from the fifth failure in a row until one is ready again. */
	private failing: string | undefined;

	constructor(options: DetectorOptions) {
		this.options = options;
		this.log = new DetectorLog(options.dataDirectory);
		this.notes = path.join(options.dataDirectory, 'app.json');
		this.preparation = new DetectorPreparation(options, this.log, (message) => {
			// What is installed while the detector runs is only told in the log.
			if (this.state.phase === 'checking') this.state.message = message;
		});
		this.state = {
			phase: 'stopped',
			message: 'Ready to set up your camera.',
			dataDirectory: options.dataDirectory,
			readiness: 'idle',
			cameras: []
		};
	}

	status(): RuntimeStatus {
		const progress = this.progress.snapshot();
		const readiness =
			this.state.phase === 'failed'
				? 'failed'
				: this.state.phase === 'stopped' || this.state.phase === 'stopping'
					? 'idle'
					: progress.readiness;
		const cameras = progress.cameras.map((camera) => ({
			...camera,
			...(readiness === 'failed' ? { state: 'failed' as const } : {}),
			...(readiness === 'idle' ? { state: 'paused' as const } : {})
		}));
		const message =
			readiness === 'monitoring'
				? plural(cameras.length, ['Watching # camera.', 'Watching # cameras.'])
				: readiness === 'degraded'
					? 'Monitoring needs attention.'
					: readiness === 'failed'
						? (this.progress.preparationFailure ?? this.state.message)
						: this.state.message;
		return {
			...this.state,
			message,
			readiness,
			cameras,
			preparation: readiness === 'preparing' ? this.progress.preparation : undefined,
			failing: this.enabled ? this.failing : undefined,
			notice: this.progress.notice ?? this.state.notice,
			issues: this.progress.issues,
			backends: this.progress.backends
		};
	}

	/**
	 * Whether monitoring is switched on: from the moment someone starts it, through a first
	 * preparation that can take half an hour, and while the detector restarts or cannot start.
	 */
	get monitoring(): boolean {
		return this.enabled || this.state.phase === 'checking';
	}

	/** Names and the language can change while the detector runs on. */
	rename(config: Config): void {
		this.progress.rename(config);
		if (this.child) tell(this.child, messageWords(config));
	}

	initialize(): Promise<void> {
		const signal = this.startup.signal;
		return this.enqueue(async () => {
			this.enabled = (await installationNotes(this.notes)).monitoring === true;
			if (this.enabled) {
				await this.log.resume();
				await this.startChild(signal, true);
			}
		});
	}

	validate(config: Config, signal?: AbortSignal): Promise<void> {
		return this.preparation.validate(config, signal);
	}
	testConnection(connection: AiConnection, signal?: AbortSignal): Promise<void> {
		return this.preparation.testConnection(connection, signal);
	}

	start(): Promise<void> {
		const signal = this.startup.signal;
		return this.enqueue(() => {
			if (!this.child) {
				this.restartDelay = INITIAL_RESTART_DELAY_MS;
				this.failing = undefined;
			}
			return this.startChild(signal);
		});
	}

	whileStopped<T>(operation: () => Promise<T>): Promise<T> {
		return this.enqueue(() => {
			if (this.enabled || this.child)
				throw new UserError('Pause monitoring before clearing the model cache.');
			return operation();
		});
	}

	private async startChild(signal: AbortSignal, preserveLog = false): Promise<void> {
		if (this.child || signal.aborted) return;
		if (!preserveLog) this.log.begin();
		this.progress = new RuntimeProgress();
		this.state = {
			...this.state,
			phase: 'checking',
			helpUrl: undefined,
			notice: undefined,
			message: 'Checking this computer…'
		};
		try {
			const config = await this.settings();
			await this.preparation.validateSaved(signal);
			this.progress.configure(config);
			signal.throwIfAborted();
			const command = await this.preparation.command(config, signal);
			signal.throwIfAborted();
			this.enabled = true;
			await setMonitoringEnabled(this.notes, true);
			signal.throwIfAborted();
			this.launch(config, command, signal);
			this.install(command, signal);
		} catch (error) {
			if (signal.aborted) {
				this.state.phase = 'stopped';
				this.state.message = 'Start cancelled.';
			} else {
				this.fail(error);
				if (this.enabled) this.scheduleRestart(signal);
			}
		}
	}

	/** One at a time: a restart for other settings leaves it running, a pause ends it. */
	private install({ later }: DetectorCommand, signal: AbortSignal): void {
		if (!later || this.installing) return;
		this.installing = later()
			.then((faster) => {
				if (!faster) return;
				void this.enqueue(() =>
					this.restartChild(signal, /* @wc-ignore */ 'Faster detection is installed')
				).catch((error) => this.fail(error));
			})
			// It rejects only when a pause ends it.
			.catch(() => {})
			.finally(() => (this.installing = undefined));
	}

	private async settings(): Promise<Config> {
		const saved = await readJson(path.join(this.options.dataDirectory, 'config.json'));
		const config = saved ? normalizeConfig(saved) : undefined;
		if (!config || !Object.keys(config.detectors).length)
			throw new UserError('Add a camera and choose what to detect first.');
		return config;
	}

	private launch(config: Config, command: DetectorCommand, signal: AbortSignal): void {
		const startedAt = Date.now();
		this.state.phase = 'starting';
		this.state.message = 'Starting the detector…';
		this.state.notice = command.advice?.message;
		this.state.helpUrl = command.advice?.helpUrl;
		const child = spawn(command.file, command.args, {
			cwd: this.options.dataDirectory,
			windowsHide: true,
			stdio: 'pipe',
			env: { ...process.env, ...command.env, PYTHONUNBUFFERED: '1' }
		});
		this.child = child;
		this.stoppingChild = false;
		let lastCheck = Date.now();
		let resumeGraceUntil = 0;
		let recovering = false;
		const watchdog = setInterval(() => {
			const now = Date.now();
			// Give cameras and GPU drivers time to recover after suspend or an event-loop pause.
			if (now - lastCheck > 30000) resumeGraceUntil = now + 120000;
			lastCheck = now;
			if (recovering || this.stoppingChild || signal.aborted || now < resumeGraceUntil) return;
			const silent = this.progress.silentDetector(now);
			const stalled = this.progress.stalledDetector(now);
			if (!silent && !stalled) return;
			recovering = true;
			void this.enqueue(async () => {
				if (this.child !== child || this.stoppingChild) return;
				// The reason is written to the log, which stays in English.
				if (silent)
					await this.restartChild(
						signal,
						'the detector reported nothing for a minute',
						'The detector stopped responding. Restarting monitoring…'
					);
				else
					await this.restartChild(
						signal,
						/* @wc-ignore */ `${stalled} stopped processing fresh camera frames`
					);
			}).catch((error) => this.fail(error));
		}, 5000);
		watchdog.unref();
		child.stdin.on('error', (error: NodeJS.ErrnoException) => {
			if (error.code !== 'EPIPE') this.fail(error);
		});
		const output = createInterface({ input: child.stdout, crlfDelay: Infinity });
		output.on('line', (line) => {
			const said = message(line);
			if (!said) return this.log.append(line + '\n');
			if (said.type !== 'status') return this.live.take(said);
			this.progress.take(said);
			if (said.event === 'ready') this.failing = undefined;
			if (said.event === 'models_ready')
				void this.enqueue(async () => {
					// Ignore duplicate/stale requests from a process already being replaced.
					if (this.child !== child || this.stoppingChild) return;
					await this.restartChild(signal, /* @wc-ignore */ 'Optimized models are ready');
				}).catch((error) => this.fail(error));
		});
		createInterface({ input: child.stderr, crlfDelay: Infinity }).on('line', (line) =>
			this.log.append(line + '\n')
		);
		tell(child, messageWords(config));
		this.live.begin((command) => tell(child, command));
		const closed = new AbortController();
		followProviders(
			config,
			(command) => tell(child, command),
			(message) => this.log.append(`${new Date().toISOString()} ${message}\n`),
			closed.signal,
			this.options.meet
		);
		child.on('spawn', () => {
			if (this.state.phase !== 'starting') return;
			this.state.phase = 'running';
			this.state.message =
				'Preparing detection and connecting cameras. Monitoring will be confirmed after frames are processed.';
		});
		child.on('error', (error) => this.fail(error));
		this.finished = new Promise((resolve) =>
			child.on('close', (code, exitSignal) => {
				clearInterval(watchdog);
				closed.abort();
				output.close();
				this.live.end();
				this.log.append(`${new Date().toISOString()} Detector exited: ${exitSignal ?? code}\n`);
				this.child = null;
				// A good run however it ended: a restart for new settings is not a stop in a row.
				if (Date.now() - startedAt >= STABLE_RUN_MS) this.restartDelay = INITIAL_RESTART_DELAY_MS;
				if (this.enabled && !this.stoppingChild && !signal.aborted) {
					if (this.state.phase !== 'failed')
						this.fail(
							new UserError(
								this.progress.preparationFailure ??
									(this.repeated
										? `The detector keeps stopping unexpectedly (${exitSignal ?? code}). Restart this computer. If it keeps happening, download the diagnostics in Settings → Logs and ask for help.`
										: `The detector stopped unexpectedly (${exitSignal ?? code}).`)
							)
						);
					this.scheduleRestart(signal);
				} else if (code === 0 && this.state.phase !== 'failed') {
					this.state.phase = 'stopped';
					this.state.message = 'Detector stopped.';
				} else if (this.state.phase !== 'failed')
					this.fail(
						new UserError(
							this.progress.preparationFailure ??
								'The detector stopped unexpectedly. Check the details below, then try again.'
						)
					);
				void this.log.flush().then(() => resolve(code));
			})
		);
	}

	/** The fifth failure in a row is the first to wait the longest; none has been ready since. */
	private get repeated(): boolean {
		return this.failing !== undefined || this.restartDelay === MAX_RESTART_DELAY_MS;
	}

	private scheduleRestart(signal: AbortSignal): void {
		if (this.repeated) this.failing = this.state.message;
		const wait = this.restartDelay;
		this.restartDelay = Math.min(wait * 2, MAX_RESTART_DELAY_MS);
		this.progress = new RuntimeProgress();
		this.state.phase = 'starting';
		const restarting = `Restarting monitoring in ${wait / 1000} seconds…`;
		this.state.message = `${this.state.message} ${restarting}`;
		this.log.append(
			`${new Date().toISOString()} Restarting the detector in ${wait / 1000} seconds.\n`
		);
		void this.enqueue(async () => {
			try {
				await delay(wait, undefined, { signal });
				await this.startChild(signal, true);
			} catch (error) {
				if (signal.aborted) {
					this.state.phase = 'stopped';
					this.state.message = 'Restart cancelled.';
				} else this.fail(error);
			}
		});
	}

	stop(
		disable = true,
		reason = disable ? 'Monitoring disabled' : 'Application shutdown'
	): Promise<void> {
		// A stop cancels both the active check and starts already waiting in the queue. After a pause
		// monitoring can be started again; once the application shuts down nothing starts it any more,
		// also not a change of settings that was still waiting.
		this.startup.abort();
		if (disable) this.startup = new AbortController();
		return this.enqueue(async () => {
			this.log.append(`${new Date().toISOString()} Stop requested: ${reason}\n`);
			if (disable) this.enabled = false;
			try {
				if (disable) await setMonitoringEnabled(this.notes, false);
			} finally {
				try {
					await this.stopChild();
					await this.installing;
				} finally {
					await this.log.flush();
				}
			}
		});
	}

	private async stopChild(message?: string): Promise<void> {
		const child = this.child;
		if (!child) return;
		this.stoppingChild = true;
		this.state.phase = 'stopping';
		this.state.message = message ?? 'Finishing detections and stopping…';
		tell(child, { type: 'stop' });
		child.stdin.end();
		let timedOut = false;
		const timer = setTimeout(() => {
			timedOut = true;
			this.fail(
				new UserError(
					'The detector did not finish shutting down within 30 seconds. It was forced to stop; the last detection may be incomplete.'
				)
			);
			child.kill('SIGKILL');
		}, 30000);
		try {
			const code = await this.finished;
			if (code !== 0 || timedOut) throw new UserError(this.state.message);
		} finally {
			clearTimeout(timer);
		}
	}

	apply(): Promise<void> {
		const signal = this.startup.signal;
		return this.enqueue(async () => {
			await this.restartChild(signal, 'detector settings changed');
		});
	}

	private async restartChild(signal: AbortSignal, reason: string, message?: string): Promise<void> {
		if (!this.enabled || signal.aborted) return;
		this.log.append(`${new Date().toISOString()} Restart requested: ${reason}\n`);
		try {
			await this.stopChild(message);
		} catch (error) {
			this.fail(error);
		}
		await this.startChild(signal, true);
	}

	fail(error: unknown): void {
		this.state.phase = 'failed';
		this.state.message =
			error instanceof Error ? redact(error.message) : 'The detector could not start.';
		this.state.helpUrl = error instanceof UserError ? error.helpUrl : undefined;
		this.log.append(`${new Date().toISOString()} ERROR ${this.state.message}\n`);
		void this.log.flush();
	}
}
