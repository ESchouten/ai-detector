import { spawn } from 'node:child_process';
import { MultipartParser } from '@remix-run/multipart-parser';
import { getCameraInputArgs } from './ffmpeg.ts';
import { webLog } from './web-log.ts';

const MJPEG_BOUNDARY = 'frame';
const FIRST_FRAME_TIMEOUT_MS = 20_000;
const NO_FRAME_TIMEOUT_MS = 8_000;
const FORCE_KILL_DELAY_MS = 2_000;

/**
 * The camera's pictures as JPEG files, about eight a second, each handed on as it arrives:
 * PreviewPool reads them all and decides what a slow browser misses. Owns one preview process
 * until it exits, including when the reader cancels.
 */
export function createPreviewStream(source: string, executable: string) {
	const child = spawn(
		executable,
		[
			'-hide_banner',
			'-loglevel',
			'error',
			'-nostdin',
			'-filter_threads',
			'1',
			...getCameraInputArgs(source),
			'-map',
			'0:v:0',
			'-an',
			'-sn',
			'-dn',
			'-c:v',
			'mjpeg',
			'-threads',
			'1',
			'-vf',
			// Sample real pictures; fps would encode duplicates across a sleep/network gap.
			"select='isnan(prev_selected_t)+gte(abs(t-prev_selected_t),1/8)',scale=960:-1:flags=lanczos",
			'-fps_mode',
			'passthrough',
			'-q:v',
			'7',
			'-f',
			'mpjpeg',
			'-boundary_tag',
			MJPEG_BOUNDARY,
			'pipe:1'
		],
		{ stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true }
	);
	// Always drain FFmpeg. Browser backpressure must drop pictures, not delay camera capture.
	const parser = new MultipartParser(MJPEG_BOUNDARY, {
		maxFileSize: 8 * 1024 * 1024,
		maxParts: Infinity,
		maxTotalSize: Infinity
	});
	let controller: ReadableStreamDefaultController<Uint8Array>;
	let responseClosed = false;
	let cancelled = false;
	let stderr = '';
	let readTimer: ReturnType<typeof setTimeout> | undefined;
	let killTimer: ReturnType<typeof setTimeout> | undefined;

	child.stdout.on('data', (chunk: Buffer) => {
		if (responseClosed) return;
		try {
			for (const part of parser.write(chunk)) {
				armReadTimeout(NO_FRAME_TIMEOUT_MS);
				controller.enqueue(part.bytes);
			}
		} catch {
			finish();
		}
	});
	child.stdout.once('end', finish);
	child.stdout.once('error', finish);
	child.stderr.on('data', (chunk: Buffer) => {
		stderr = (stderr + chunk.toString()).slice(-4000);
	});
	child.once('error', (error) => webLog.warn('Could not start FFmpeg preview', error));
	const finished = new Promise<void>((resolve) =>
		child.once('close', (code) => {
			clearTimeout(readTimer);
			clearTimeout(killTimer);
			if (!cancelled && (code !== 0 || stderr.trim()))
				webLog.warn(`FFmpeg preview of ${source} ended with code ${code}:\n${stderr.trim()}`);
			resolve();
		})
	);

	function stop(): Promise<void> {
		clearTimeout(readTimer);
		child.stdout.destroy();
		if (child.exitCode === null && child.signalCode === null) {
			child.kill('SIGTERM');
			// Response completion must not clear this timer; only process closure does.
			killTimer = setTimeout(() => child.kill('SIGKILL'), FORCE_KILL_DELAY_MS);
		}
		return finished;
	}

	function finish(): void {
		if (responseClosed) return;
		responseClosed = true;
		controller.error(new Error(/* @wc-ignore */ 'The live pictures ended.'));
		void stop();
	}

	function armReadTimeout(delay: number): void {
		clearTimeout(readTimer);
		readTimer = setTimeout(() => {
			webLog.warn(`FFmpeg preview of ${source} gave no picture for ${delay / 1000} seconds`);
			finish();
		}, delay);
	}

	return new ReadableStream<Uint8Array>({
		start(value) {
			controller = value;
			armReadTimeout(FIRST_FRAME_TIMEOUT_MS);
		},
		cancel() {
			responseClosed = true;
			cancelled = true;
			return stop();
		}
	});
}
