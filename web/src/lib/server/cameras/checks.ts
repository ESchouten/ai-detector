import { execFile } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { mkdir, readdir, rm, stat } from 'node:fs/promises';
import path from 'node:path';
import { promisify } from 'node:util';
import type { CameraConnectionResult } from '../../cameras.ts';
import { getCameraInputArgs } from '../ffmpeg.ts';
import {
	CameraConnectionError,
	cameraSoftwareMissing,
	cameraStorageFailure,
	connectionFailure
} from './connection.ts';
import { serialQueue } from '../serial.ts';
import { webLog } from '../web-log.ts';

const execute = promisify(execFile);
const LIFETIME_MS = 15 * 60 * 1000;
const MAX_CHECKS = 16;
const PICTURE = 'picture.jpg';
type Check = { source: string; checkedAt: number; directory: string };

/** Saves a picture two seconds into the stream, by when it shows what the camera sees. */
async function takePicture(
	source: string,
	executable: string,
	picture: string,
	signal?: AbortSignal
): Promise<void> {
	try {
		await execute(
			executable,
			[
				'-hide_banner',
				'-loglevel',
				'error',
				'-nostdin',
				'-y',
				...getCameraInputArgs(source),
				'-map',
				'0:v:0',
				'-an',
				'-vf',
				'fps=12,scale=640:-2',
				// A live stream may start between keyframes. Count decoded frames, not input time.
				'-frames:v',
				'24',
				'-update',
				'1',
				picture
			],
			{ timeout: 25000, killSignal: 'SIGKILL', maxBuffer: 64 * 1024, windowsHide: true, signal }
		);
	} catch (cause) {
		signal?.throwIfAborted();
		const failure = cause as NodeJS.ErrnoException & { stderr?: string; killed?: boolean };
		// What FFmpeg itself said: the person is told what to do, the log keeps why.
		webLog.warn(
			`Camera check of ${source} failed: ${failure.killed ? 'no picture within the time limit' : failure.stderr?.trim() || failure.code}`
		);
		if (failure.code === 'ENOENT') throw cameraSoftwareMissing();
		if (failure.killed)
			throw new CameraConnectionError(
				'The camera check took too long. Try again or choose another camera channel.'
			);
		// execFile's message includes the command and credentials. Only actual diagnostics classify the failure.
		throw connectionFailure(failure.stderr || failure.code || 'Camera check failed');
	}
}

/** Short-lived pictures of cameras that are being added, addressed without credentials. */
export class CameraChecks {
	private readonly checks = new Map<string, Check>();
	private readonly enqueue = serialQueue();
	private readonly directory: string;
	private readonly now: () => number;
	constructor(directory: string, now: () => number = Date.now) {
		this.directory = directory;
		this.now = now;
	}

	/** Checks run one at a time; setup connects several cameras at once, so the others wait. */
	check(source: string, executable: string, signal?: AbortSignal): Promise<CameraConnectionResult> {
		return this.enqueue(() => this.run(source, executable, signal));
	}

	private async run(
		source: string,
		executable: string,
		signal?: AbortSignal
	): Promise<CameraConnectionResult> {
		const id = randomUUID();
		const directory = path.join(this.directory, id);
		try {
			await this.prune();
			await mkdir(directory, { recursive: true, mode: 0o700 });
			await takePicture(source, executable, path.join(directory, PICTURE), signal);
			this.checks.set(id, { source, checkedAt: this.now(), directory });
			return { source, checkId: id, previewUrl: `/camera-checks/${id}/${PICTURE}` };
		} catch (cause) {
			try {
				await rm(directory, { recursive: true, force: true });
			} catch (cleanupError) {
				webLog.warn('Could not remove an incomplete camera check', cleanupError);
			}
			throw cameraStorageFailure(cause) ?? cause;
		}
	}

	/** Refuses to save an address that has not just shown a picture. */
	assert(id: string | undefined, source: string): void {
		const check = id ? this.checks.get(id) : undefined;
		if (!check || check.source !== source || this.now() - check.checkedAt >= LIFETIME_MS)
			throw new CameraConnectionError(
				'Check the camera picture again before saving. The previous check has expired or the camera address changed.'
			);
	}

	picture(id: string): string | null {
		const check = this.checks.get(id);
		if (!check || this.now() - check.checkedAt >= LIFETIME_MS) return null;
		return path.join(check.directory, PICTURE);
	}

	private async prune(): Promise<void> {
		await mkdir(this.directory, { recursive: true, mode: 0o700 });
		const cutoff = this.now() - LIFETIME_MS;
		for (const [id, check] of this.checks) {
			if (check.checkedAt <= cutoff || this.checks.size >= MAX_CHECKS) {
				await rm(check.directory, { recursive: true, force: true });
				this.checks.delete(id);
			}
		}
		// Also clean expired pictures left by an earlier application session.
		for (const entry of await readdir(this.directory, { withFileTypes: true })) {
			if (
				!entry.isDirectory() ||
				!/^[0-9a-f-]{36}$/.test(entry.name) ||
				this.checks.has(entry.name)
			)
				continue;
			const directory = path.join(this.directory, entry.name);
			if ((await stat(directory)).mtimeMs <= cutoff)
				await rm(directory, { recursive: true, force: true });
		}
	}
}
