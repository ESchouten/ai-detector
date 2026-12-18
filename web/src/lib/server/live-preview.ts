import { mkdir, readFile, rm, stat } from 'node:fs/promises';
import path from 'node:path';
import * as v from 'valibot';
import writeFileAtomic from 'write-file-atomic';
import {
	frameSchema,
	type CameraOverlayFrame,
	type LivePreviewFrame,
	type LivePreviewStatus
} from '../live-preview.ts';
import type { Config, AppConfig } from '../schema.ts';
import { readJson } from './json-file.ts';
import { webLog } from './web-log.ts';

interface LivePreviewRule {
	id: string;
	label: string;
	preset?: string;
	interval: number;
}

export function livePreviewRules(
	source: string,
	config: Config,
	app: AppConfig
): LivePreviewRule[] {
	return config.detectors.flatMap((rule, index) =>
		rule.detection.source.includes(source)
			? [
					{
						id: `detector-${index + 1}`,
						label: app.detectors[index].label,
						preset: app.detectors[index].preset,
						interval: rule.detection.interval ?? 1
					}
				]
			: []
	);
}

export interface LivePreviewCamera {
	id: string;
	sourceKey: string;
	rules: LivePreviewRule[];
}

interface PreviewTarget {
	cameraId: string;
	sourceKey: string;
	rule: LivePreviewRule;
}

function targetKey(target: PreviewTarget): string {
	return `${target.cameraId}.${target.rule.id}`;
}

const sessionSchema = v.object({
	version: v.literal(1),
	runId: v.string(),
	updatedAt: v.pipe(v.string(), v.isoTimestamp())
});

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
					await writeFileAtomic(
						file,
						JSON.stringify({ version: 1, expiresAt: Date.now() / 1000 + 12 }),
						// Viewer leases are transient and do not need disk synchronization.
						{ fsync: false }
					);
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

function status(rule: LivePreviewRule): PreviewEvent {
	return { event: 'status', data: { ruleId: rule.id } };
}

async function readSession(directory: string) {
	const saved = await readJson(path.join(directory, 'session.json'));
	return saved === null ? null : v.parse(sessionSchema, saved);
}

function changedEvents(
	events: { target: PreviewTarget; event: PreviewEvent }[],
	sent: Map<string, string>
): string {
	let chunk = '';
	for (const { target, event } of events) {
		const key = targetKey(target);
		const data: CameraOverlayFrame | LivePreviewStatus = {
			...event.data,
			cameraId: target.cameraId
		};
		const value = JSON.stringify(data);
		if (sent.get(key) === value) continue;
		sent.set(key, value);
		chunk += `event: ${event.event}\ndata: ${value}\n\n`;
	}
	return chunk || 'event: heartbeat\ndata: {}\n\n';
}

/** A frame counts only from the running detector, for this camera and rule, while it is fresh. */
async function readPreview(
	directory: string,
	sourceKey: string,
	rule: LivePreviewRule,
	session: v.InferOutput<typeof sessionSchema> | null
): Promise<PreviewEvent> {
	if (!session || Date.now() - Date.parse(session.updatedAt) > 6000) return status(rule);
	try {
		const frame = v.parse(
			frameSchema,
			await readJson(path.join(directory, 'frames', `${sourceKey}.${rule.id}.json`))
		);
		const age = Date.now() - Date.parse(frame.publishedAt);
		if (
			frame.runId !== session.runId ||
			frame.sourceKey !== sourceKey ||
			frame.ruleId !== rule.id ||
			age < -5000 ||
			age > Math.max(15000, rule.interval * 3000 + 5000)
		)
			return status(rule);
		return { event: 'frame', data: { ...frame, ruleLabel: rule.label, rulePreset: rule.preset } };
	} catch {
		return status(rule);
	}
}

/**
 * All visible camera cards share one connection, leaving room for video and navigation.
 * Slow clients skip intermediate results instead of accumulating them.
 */
export function createCameraOverlayStream(
	directory: string,
	cameras: LivePreviewCamera[],
	signal: AbortSignal
): ReadableStream<Uint8Array> {
	const targets: PreviewTarget[] = cameras.flatMap((camera) =>
		camera.rules.map((rule) => ({ cameraId: camera.id, sourceKey: camera.sourceKey, rule }))
	);
	const encoder = new TextEncoder();
	let close: (cancelled?: boolean) => Promise<void> = async () => {};
	return new ReadableStream({
		start(controller) {
			const leases = [...new Set(targets.map((target) => target.sourceKey))].map((key) =>
				acquireLease(path.join(directory, 'leases', `${key}.json`))
			);
			const sent = new Map<string, string>();
			let stopped = false;
			let polling = false;
			let runId: string | undefined;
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
					if (session && runId && session.runId !== runId) {
						// Reconnecting resolves current camera sources and rule labels after a restart.
						await close();
						return;
					}
					if (session) runId = session.runId;
					const events = await Promise.all(
						targets.map(async (target) => ({
							target,
							event: await readPreview(directory, target.sourceKey, target.rule, session)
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

const SHARED_PICTURE_POLL_MS = 200;
const SHARED_PICTURE_MAX_AGE_MS = 6000;
const SHARED_PICTURE_FALLBACK_WAIT_MS = 2500;

async function readFreshPicture(
	picturePath: string,
	lastMtime: number
): Promise<{ fresh: boolean; mtime?: number; bytes?: Uint8Array }> {
	try {
		const info = await stat(picturePath);
		if (Date.now() - info.mtimeMs > SHARED_PICTURE_MAX_AGE_MS) return { fresh: false };
		if (info.mtimeMs === lastMtime) return { fresh: true };
		const bytes = await readFile(picturePath);
		if (bytes.length === 0) return { fresh: true };
		return {
			fresh: true,
			mtime: info.mtimeMs,
			bytes: new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength)
		};
	} catch {
		return { fresh: false };
	}
}

function waitAbortable(ms: number, signal: AbortSignal): Promise<void> {
	return new Promise<void>((resolve) => {
		const timer = setTimeout(resolve, ms);
		signal.addEventListener(
			'abort',
			() => {
				clearTimeout(timer);
				resolve();
			},
			{ once: true }
		);
	});
}

/**
 * Stream live preview JPEGs already written by the running detector under `live/pictures/`,
 * avoiding spawning a second FFmpeg RTSP decoder per camera. Falls back transparently to the
 * provided FFmpeg preview stream when the detector is stopped or does not monitor this camera.
 */
export function createSharedPictureStream(
	directory: string,
	sourceKey: string,
	fallback: (signal: AbortSignal) => ReadableStream<Uint8Array>,
	signal: AbortSignal
): ReadableStream<Uint8Array> {
	const closed = new AbortController();
	const ended = AbortSignal.any([signal, closed.signal]);
	let releaseLease: (() => Promise<void>) | undefined;
	let fallbackReader: ReadableStreamDefaultReader<Uint8Array> | undefined;
	let stopped = false;

	const cleanup = async () => {
		if (stopped) return;
		stopped = true;
		closed.abort();
		if (fallbackReader) {
			try {
				await fallbackReader.cancel();
			} catch {
				// Ignore cancellation errors on shutdown.
			}
			fallbackReader = undefined;
		}
		if (releaseLease) {
			const release = releaseLease;
			releaseLease = undefined;
			await release();
		}
	};

	return new ReadableStream<Uint8Array>({
		start(controller) {
			const picturePath = path.join(directory, 'pictures', `${sourceKey}.jpg`);
			const lease = acquireLease(path.join(directory, 'leases', `${sourceKey}.json`));
			releaseLease = lease.release;

			const pipeFallback = async () => {
				if (ended.aborted) return;
				const reader = fallback(ended).getReader();
				fallbackReader = reader;
				try {
					while (!ended.aborted) {
						const { value, done } = await reader.read();
						if (done || ended.aborted) break;
						controller.enqueue(value);
					}
					if (!ended.aborted) controller.close();
				} catch (error) {
					if (!ended.aborted) controller.error(error);
				} finally {
					await cleanup();
				}
			};

			const run = async () => {
				try {
					const session = await readSession(directory).catch(() => null);
					if (!session || Date.now() - Date.parse(session.updatedAt) > SHARED_PICTURE_MAX_AGE_MS) {
						await pipeFallback();
						return;
					}
					let lastMtime = 0;
					let staleSince = Date.now();
					while (!ended.aborted) {
						const sample = await readFreshPicture(picturePath, lastMtime);
						if (sample.fresh) staleSince = Date.now();
						if (sample.bytes && sample.mtime && !ended.aborted) {
							lastMtime = sample.mtime;
							controller.enqueue(sample.bytes);
						} else if (Date.now() - staleSince > SHARED_PICTURE_FALLBACK_WAIT_MS) {
							await pipeFallback();
							return;
						}
						await waitAbortable(SHARED_PICTURE_POLL_MS, ended);
					}
				} finally {
					if (!fallbackReader) await cleanup();
				}
			};

			ended.addEventListener(
				'abort',
				() => {
					void cleanup();
				},
				{ once: true }
			);
			void run();
		},
		cancel() {
			return cleanup();
		}
	});
}
