import { mkdir, readFile, rm, stat } from 'node:fs/promises';
import path from 'node:path';
import writeFileAtomic from 'write-file-atomic';
import type { LiveLease, LiveSession } from '../generated/contract.js';
import type { LivePreviewFrame, LivePreviewStatus } from '../live-preview.ts';
import type { Config } from '../schema.ts';
import { readShared } from './contract.ts';
import { webLog } from './web-log.ts';

/** What one detector finds on one camera. */
export interface PreviewTarget {
	camera: string;
	detector: string;
	/** The detector's name. */
	name: string;
	interval: number;
}

/** What the detectors find on these cameras. */
export function previewTargets({ detectors }: Config, cameras: string[]): PreviewTarget[] {
	return Object.entries(detectors).flatMap(([detector, { name, detection, cameras: watched }]) =>
		cameras
			.filter((camera) => camera in watched)
			.map((camera) => ({ camera, detector, name, interval: detection.interval ?? 1 }))
	);
}

interface Lease {
	viewers: number;
	pending: Promise<void>;
	/** When the lease was last written; it is valid for twelve seconds from then. */
	renewedAt: number;
	timer?: ReturnType<typeof setInterval>;
	error?: unknown;
	renew: () => void;
}
const leases = new Map<string, Lease>();

function newLease(file: string): Lease {
	const lease: Lease = {
		viewers: 0,
		pending: Promise.resolve(),
		renewedAt: 0,
		renew() {
			lease.pending = lease.pending.then(async () => {
				if (!lease.viewers) return;
				try {
					await mkdir(path.dirname(file), { recursive: true });
					const until: LiveLease = { version: 1, expires_at: Date.now() / 1000 + 12 };
					// Viewer leases are transient and do not need disk synchronization.
					await writeFileAtomic(file, JSON.stringify(until), { fsync: false });
					lease.error = undefined;
					lease.renewedAt = Date.now();
				} catch (error) {
					// Windows refuses to replace the file at the moment the detector reads it. The
					// lease on disk is still good then; only one that could not be kept is a failure.
					if (Date.now() - lease.renewedAt > 9000) lease.error = error;
				}
			});
		}
	};
	return lease;
}

/** Serialize renewal and final removal so closing one viewer cannot remove another's lease. */
function acquireLease(file: string): { check: () => void; release: () => Promise<void> } {
	const lease = leases.get(file) ?? newLease(file);
	leases.set(file, lease);
	lease.viewers++;
	if (!lease.timer) lease.timer = setInterval(lease.renew, 3000);
	lease.renew();
	return {
		check() {
			if (lease.error) throw lease.error;
		},
		async release() {
			lease.viewers--;
			if (lease.viewers) return;
			clearInterval(lease.timer);
			lease.timer = undefined;
			lease.pending = lease.pending.then(async () => {
				if (lease.viewers) return;
				try {
					await rm(file, { force: true });
				} catch (error) {
					webLog.error('Could not remove live preview lease', error);
				} finally {
					if (!lease.viewers) leases.delete(file);
				}
			});
			await lease.pending;
		}
	};
}

type PreviewEvent =
	{ event: 'frame'; data: LivePreviewFrame } | { event: 'status'; data: LivePreviewStatus };

function status({ camera, detector }: PreviewTarget): PreviewEvent {
	return { event: 'status', data: { camera, detector } };
}

const readSession = (directory: string) =>
	readShared('session', path.join(directory, 'session.json'));

function changedEvents(
	events: { target: PreviewTarget; event: PreviewEvent }[],
	sent: Map<PreviewTarget, string>
): string {
	let chunk = '';
	for (const { target, event } of events) {
		const value = JSON.stringify(event.data);
		if (sent.get(target) === value) continue;
		sent.set(target, value);
		chunk += `event: ${event.event}\ndata: ${value}\n\n`;
	}
	return chunk || 'event: heartbeat\ndata: {}\n\n';
}

/** A frame counts only from the running detector, for this target, while it is fresh. */
async function readPreview(
	directory: string,
	target: PreviewTarget,
	session: LiveSession | null
): Promise<PreviewEvent> {
	if (!session || Date.now() - Date.parse(session.updated_at) > SESSION_FRESH_MS)
		return status(target);
	const { camera, detector, name, interval } = target;
	try {
		const file = path.join(directory, 'frames', `${camera}.${detector}.json`);
		const frame = await readShared('frame', file);
		if (!frame) return status(target);
		const age = Date.now() - Date.parse(frame.published_at);
		if (
			frame.run_id !== session.run_id ||
			frame.camera !== camera ||
			frame.detector !== detector ||
			age < -5000 ||
			age > Math.max(15000, interval * 3000 + 5000)
		)
			return status(target);
		return { event: 'frame', data: { ...frame, name } };
	} catch {
		return status(target);
	}
}

/**
 * All visible camera cards share one connection, leaving room for video and navigation.
 * Slow clients skip intermediate results instead of accumulating them.
 */
export function createCameraOverlayStream(
	directory: string,
	targets: PreviewTarget[],
	signal: AbortSignal
): ReadableStream<Uint8Array> {
	const encoder = new TextEncoder();
	let close: (cancelled?: boolean) => Promise<void> = async () => {};
	return new ReadableStream({
		start(controller) {
			const leases = [...new Set(targets.map(({ camera }) => camera))].map((camera) =>
				acquireLease(path.join(directory, 'leases', `${camera}.json`))
			);
			const sent = new Map<PreviewTarget, string>();
			let stopped = false;
			let polling = false;
			let run: string | undefined;
			const timer = setInterval(() => void poll(), 100);
			const abort = () => void close();
			close = async (cancelled = false) => {
				if (stopped) return;
				stopped = true;
				clearInterval(timer);
				signal.removeEventListener('abort', abort);
				if (!cancelled) controller.close();
				await Promise.all(leases.map((lease) => lease.release()));
			};
			async function poll() {
				if (stopped || polling || (controller.desiredSize ?? 0) <= 0) return;
				polling = true;
				try {
					for (const lease of leases) lease.check();
					const session = await readSession(directory);
					if (session && run && session.run_id !== run) {
						// Reconnecting resolves the detectors and their names after a restart.
						await close();
						return;
					}
					if (session) run = session.run_id;
					const events = await Promise.all(
						targets.map(async (target) => ({
							target,
							event: await readPreview(directory, target, session)
						}))
					);
					if (stopped) return;
					controller.enqueue(encoder.encode(changedEvents(events, sent)));
				} catch (error) {
					if (stopped) return;
					webLog.error('Live detection preview unavailable', error);
					controller.enqueue(encoder.encode('event: status\ndata: {}\n\n'));
					await close();
				} finally {
					polling = false;
				}
			}
			signal.addEventListener('abort', abort, { once: true });
			if (signal.aborted) void close();
			else void poll();
		},
		cancel() {
			return close(true);
		}
	});
}

/** A running detector's session is this recent, in milliseconds. */
const SESSION_FRESH_MS = 6000;
/** How long a camera's next picture is waited for, like the camera's own preview does. */
const FIRST_PICTURE_MS = 20_000;
const NEXT_PICTURE_MS = 8000;
const PICTURE_POLL_MS = 100;

/**
 * A camera's live pictures. While the running detector reads the camera, they are the pictures
 * it shows, so the camera has only one connection: some cameras allow no second stream, and
 * each connection decodes the whole stream again. Otherwise `openCamera` connects to it.
 */
export function createLivePictureStream(
	directory: string,
	camera: string,
	openCamera: (signal: AbortSignal) => ReadableStream<Uint8Array>,
	signal: AbortSignal
): ReadableStream<Uint8Array> {
	const file = path.join(directory, 'pictures', `${camera}.jpg`);
	let lease: ReturnType<typeof acquireLease> | undefined;
	let own: { reader: ReadableStreamDefaultReader<Uint8Array>; stop: AbortController } | undefined;
	let checkedAt = 0;
	let shared = false;
	let shownAt = 0;
	let waitingSince = Date.now();
	let ended = false;

	async function detectorShows() {
		if (Date.now() - checkedAt < 1000) return shared;
		const session = await readSession(directory).catch(() => null);
		shared =
			!!session &&
			Date.now() - Date.parse(session.updated_at) <= SESSION_FRESH_MS &&
			session.pictures.includes(camera);
		checkedAt = Date.now();
		return shared;
	}

	/** The detector's newest picture, when it is newer than the one shown. */
	async function newPicture() {
		try {
			const { mtimeMs } = await stat(file);
			if (mtimeMs <= shownAt || Date.now() - mtimeMs > NEXT_PICTURE_MS) return null;
			const picture = await readFile(file);
			shownAt = mtimeMs;
			return picture.length ? new Uint8Array(picture) : null;
		} catch {
			// Not written yet, or replaced at this moment.
			return null;
		}
	}

	function stopCamera() {
		own?.stop.abort();
		void own?.reader.cancel().catch(() => undefined);
		own = undefined;
	}

	async function end() {
		if (ended) return;
		ended = true;
		stopCamera();
		await lease?.release();
	}

	return new ReadableStream<Uint8Array>(
		{
			start() {
				lease = acquireLease(path.join(directory, 'leases', `${camera}.json`));
			},
			async pull(controller) {
				try {
					while (!signal.aborted && !ended) {
						if (await detectorShows()) {
							stopCamera();
							const picture = await newPicture();
							if (picture) {
								waitingSince = Date.now();
								controller.enqueue(picture);
								return;
							}
							if (Date.now() - waitingSince > (shownAt ? NEXT_PICTURE_MS : FIRST_PICTURE_MS)) break;
							await new Promise((resolve) => setTimeout(resolve, PICTURE_POLL_MS));
							continue;
						}
						if (!own) {
							const stop = new AbortController();
							own = {
								stop,
								reader: openCamera(AbortSignal.any([signal, stop.signal])).getReader()
							};
						}
						const { value, done } = await own.reader.read();
						if (done) break;
						waitingSince = Date.now();
						controller.enqueue(value);
						return;
					}
				} catch (error) {
					await end();
					controller.error(error);
					return;
				}
				await end();
				controller.close();
			},
			cancel: end
		},
		{ highWaterMark: 0 }
	);
}
