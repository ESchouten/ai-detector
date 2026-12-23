import type { StatusRecord } from '../generated/contract.js';
import type { Config, DetectorConfig } from '../schema.ts';
import type { CameraRuntimeStatus, RuntimeReadiness } from '../runtime.ts';
import { checked } from './contract.ts';

export const STATUS_PREFIX = 'AIDETECTOR_STATUS ';

interface DetectorProgress {
	name: string;
	timeout: number;
	lastProcessedAt: string | null;
	workerActivityAt: string | null;
	waitingDelivery: boolean;
	recordings: Map<string, string | undefined>;
}
interface CameraProgress {
	status: CameraRuntimeStatus;
	connectedAt: string | null;
	/** The detectors that watch it, by ID, each with how far it is with this camera. */
	detectors: Map<string, DetectorProgress>;
}

function statusRecord(line: string): StatusRecord | undefined {
	try {
		return checked('status', JSON.parse(line.slice(STATUS_PREFIX.length)));
	} catch {
		return undefined;
	}
}

function detectorProgress({ name, detection, exporters }: DetectorConfig): DetectorProgress {
	return {
		name,
		timeout: Math.max(15000, (detection.interval ?? 0) * 3000 + 5000),
		lastProcessedAt: null,
		workerActivityAt: null,
		waitingDelivery: false,
		recordings: new Map(exporters.disk.map((_, index) => [`disk-${index + 1}`, undefined]))
	};
}

/** "telegram-2" is the detector's second Telegram destination; say that in words. */
function destinationName(id: string): string {
	const [kind, ordinal] = id.split('-');
	const names: Record<string, string> = {
		telegram: 'Telegram alert',
		webhook: 'Webhook',
		alarm: 'Phone alarm'
	};
	const name = names[kind] ?? id;
	return ordinal && ordinal !== '1' ? `${name} ${ordinal}` : name;
}

/** A delivery to disk is a recording, which belongs to its camera rather than to a connection. */
function isConnection(event: StatusRecord): boolean {
	return (
		['backend', 'validation', 'validation_failed'].includes(event.event) ||
		(event.event.startsWith('delivery') && !event.destination?.startsWith('disk-'))
	);
}

/** Only these structured observations can establish camera readiness. */
export class RuntimeProgress {
	private prepared = false;
	private lastRecordAt = 0;
	private cameras = new Map<string, CameraProgress>();
	private failures = new Map<string, string>();
	private engines = new Map<string, string>();
	preparation: string | undefined;
	preparationFailure: string | undefined;
	notice: string | undefined;

	/** The cameras that are watched, each with the detectors that watch it. */
	configure({ cameras, detectors }: Config): void {
		for (const [id, detector] of Object.entries(detectors))
			for (const camera of Object.keys(detector.cameras)) {
				const progress = this.cameras.get(camera) ?? {
					connectedAt: null,
					detectors: new Map(),
					status: {
						id: camera,
						name: cameras[camera].name,
						state: 'connecting',
						lastFrameAt: null
					}
				};
				this.cameras.set(camera, progress);
				progress.detectors.set(id, detectorProgress(detector));
			}
	}

	/** Names can change while the detector runs on. */
	rename({ cameras, detectors }: Config): void {
		for (const [id, camera] of this.cameras) {
			camera.status.name = cameras[id]?.name ?? camera.status.name;
			for (const [detector, progress] of camera.detectors)
				progress.name = detectors[detector]?.name ?? progress.name;
		}
	}

	accept(line: string): StatusRecord | undefined {
		const event = statusRecord(line);
		if (!event) return;
		this.lastRecordAt = Date.parse(event.at);
		this.take(event);
		return event;
	}

	private take(event: StatusRecord): void {
		const message = event.message ?? undefined;
		switch (event.event) {
			case 'preparing': {
				const detector = this.detector(event.detector);
				this.preparation = detector && message ? `${detector.name}: ${message}` : message;
				return;
			}
			case 'preparation_failed':
				this.preparationFailure =
					message ?? 'Model preparation failed. Check the details and try again.';
				return;
			case 'ready':
				this.prepared = true;
				this.preparation = undefined;
				return;
			case 'notice':
				this.notice = message;
				return;
			case 'waiting_delivery':
			case 'processing_resumed':
				return this.observeWorker(event);
		}
		if (isConnection(event)) return this.observeConnection(event);
		const camera = this.cameras.get(event.camera ?? '');
		if (camera) this.observe(camera, event);
	}

	private detector(id: string | null): DetectorProgress | undefined {
		return Array.from(this.cameras.values(), ({ detectors }) => detectors.get(id ?? '')).find(
			Boolean
		);
	}

	private observeWorker(event: StatusRecord): void {
		for (const camera of this.cameras.values()) {
			const detector = camera.detectors.get(event.detector ?? '');
			if (detector) {
				detector.workerActivityAt = event.at;
				detector.waitingDelivery = event.event === 'waiting_delivery';
			}
		}
	}

	private observeConnection(event: StatusRecord): void {
		if (!event.detector) return;
		if (event.event === 'backend') {
			if (event.message) this.engines.set(event.detector, event.message);
			return;
		}
		const destination = event.event.startsWith('validation') ? 'AI check' : event.destination;
		if (!destination) return;
		const key = `${event.detector}/${destination}`;
		if (event.event.endsWith('_failed'))
			this.failures.set(key, event.message ?? 'Connection failed.');
		else this.failures.delete(key);
	}

	private observe(camera: CameraProgress, event: StatusRecord): void {
		const status = camera.status;
		if (event.event === 'frame') {
			if (!camera.connectedAt || status.state === 'offline') {
				camera.connectedAt = event.at;
				for (const detector of camera.detectors.values()) detector.lastProcessedAt = null;
			}
			status.lastFrameAt = event.at;
			status.error = undefined;
			status.state = 'receiving';
		} else if (event.event === 'offline') {
			status.state = 'offline';
			status.error = event.message ?? undefined;
		} else {
			const detector = camera.detectors.get(event.detector ?? '');
			if (detector) this.observeDetector(status, detector, event);
		}
	}

	private observeDetector(
		camera: CameraRuntimeStatus,
		detector: DetectorProgress,
		event: StatusRecord
	): void {
		if (event.event === 'inference' || event.event === 'processed') {
			// Completing an old batch cannot recover a disconnected camera.
			if (camera.state !== 'offline') detector.lastProcessedAt = event.at;
		} else if (event.destination && detector.recordings.has(event.destination)) {
			if (event.event === 'delivery') {
				detector.recordings.set(event.destination, undefined);
			} else if (event.event === 'delivery_failed') {
				detector.recordings.set(
					event.destination,
					'A recording could not be saved. Check free disk space and the storage folder.'
				);
			}
		}
	}

	private cameraStatus(camera: CameraProgress, now: number): CameraRuntimeStatus {
		const status = { ...camera.status };
		const detectors = Array.from(camera.detectors.values());
		const failures = detectors.flatMap(({ name, recordings }) =>
			Array.from(recordings.values())
				.filter((error) => error !== undefined)
				.map((error) => `${name}: ${error}`)
		);
		status.recordingError = failures.length ? Array.from(new Set(failures)).join(' ') : undefined;
		if (status.lastFrameAt && now - Date.parse(status.lastFrameAt) > 15000) {
			status.state = 'offline';
			status.error = 'No recent camera frames. Waiting for the connection to recover.';
		} else if (status.lastFrameAt && status.state !== 'offline') {
			const stale = detectors.find(
				(detector) =>
					now - Date.parse(detector.lastProcessedAt ?? camera.connectedAt!) > detector.timeout
			);
			if (stale) {
				status.state = 'receiving';
				status.error =
					stale.waitingDelivery && now - Date.parse(stale.workerActivityAt!) < 15000
						? `${stale.name}: waiting for AI validation or delivery to finish.`
						: `${stale.name}: processing has not completed recently.`;
			} else
				status.state = detectors.every((detector) => detector.lastProcessedAt)
					? 'monitoring'
					: 'receiving';
		}
		return status;
	}

	private detectorName(id: string): string {
		return this.detector(id)?.name ?? id;
	}

	get issues(): string[] {
		return Array.from(this.failures, ([key, message]) => {
			const [detector, destination] = key.split('/');
			return `${this.detectorName(detector)} · ${destinationName(destination)}: ${message}`;
		});
	}

	get backends(): { detector: string; engine: string }[] {
		return Array.from(this.engines, ([id, engine]) => ({
			detector: this.detectorName(id),
			engine
		}));
	}

	/** Fresh capture with no completed work is a processing stall, not an offline camera. */
	stalledDetector(now = Date.now()): string | undefined {
		if (!this.prepared) return;
		for (const camera of this.cameras.values()) {
			if (camera.status.state === 'offline' || !camera.status.lastFrameAt || !camera.connectedAt)
				continue;
			if (now - Date.parse(camera.status.lastFrameAt) > 15000) continue;
			for (const {
				name,
				timeout,
				lastProcessedAt,
				workerActivityAt
			} of camera.detectors.values()) {
				const last = Math.max(
					Date.parse(lastProcessedAt ?? camera.connectedAt),
					workerActivityAt ? Date.parse(workerActivityAt) : 0
				);
				if (now - last > Math.max(120000, timeout * 3)) return name;
			}
		}
	}

	/** A detector that reaches no camera still reports every 11 seconds; a silent minute is a freeze. */
	silentDetector(now = Date.now()): boolean {
		return this.prepared && now - this.lastRecordAt > 60000;
	}

	snapshot(now = Date.now()): { cameras: CameraRuntimeStatus[]; readiness: RuntimeReadiness } {
		const cameras = Array.from(this.cameras.values(), (camera) => this.cameraStatus(camera, now));
		if (this.preparationFailure) return { cameras, readiness: 'failed' };
		if (
			this.failures.size ||
			cameras.some((camera) => camera.state === 'offline' || camera.recordingError || camera.error)
		)
			return { cameras, readiness: 'degraded' };
		if (cameras.length && cameras.every((camera) => camera.state === 'monitoring'))
			return { cameras, readiness: 'monitoring' };
		return {
			cameras,
			readiness:
				this.prepared || cameras.some((camera) => camera.lastFrameAt) ? 'connecting' : 'preparing'
		};
	}
}
