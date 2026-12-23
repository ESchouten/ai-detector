import type { StatusRecord } from '../generated/contract.js';
import type { AppConfig, Config, DetectorConfig } from '../schema.ts';
import type { CameraRuntimeStatus, RuntimeReadiness } from '../runtime.ts';
import { checked } from './contract.ts';
import { sourceKey } from './source-key.ts';

export const STATUS_PREFIX = 'AIDETECTOR_STATUS ';

interface RuleProgress {
	index: number;
	label: string;
	timeout: number;
	lastProcessedAt: string | null;
	workerActivityAt: string | null;
	waitingDelivery: boolean;
	recordings: Map<string, string | undefined>;
}
interface CameraProgress {
	status: CameraRuntimeStatus;
	source: string;
	connectedAt: string | null;
	rules: Map<string, RuleProgress>;
}

function statusRecord(line: string): StatusRecord | undefined {
	try {
		return checked('status', JSON.parse(line.slice(STATUS_PREFIX.length)));
	} catch {
		return undefined;
	}
}

function ruleProgress(detector: DetectorConfig, index: number): RuleProgress {
	const recordings = detector.exporters?.disk ?? [];
	return {
		index,
		label: `Detector ${index + 1}`,
		timeout: Math.max(15000, (detector.detection.interval ?? 0) * 3000 + 5000),
		lastProcessedAt: null,
		workerActivityAt: null,
		waitingDelivery: false,
		recordings: new Map(recordings.map((_, index) => [`disk-${index + 1}`, undefined]))
	};
}

/** "telegram-2" is the detector's second Telegram destination; say that in words. */
function destinationName(id: string): string {
	const [kind, ordinal] = id.split('-');
	const name = kind === 'telegram' ? 'Telegram alert' : kind === 'webhook' ? 'Webhook' : id;
	return ordinal && ordinal !== '1' ? `${name} ${ordinal}` : name;
}

/** A delivery to disk is a recording, which belongs to its camera rather than to a connection. */
function isConnection(event: StatusRecord): boolean {
	return (
		['backend', 'validation', 'validation_failed'].includes(event.event) ||
		(event.event.startsWith('delivery') && !event.destinationId?.startsWith('disk-'))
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

	configure(config: Config, app: AppConfig, directory: string): void {
		for (const [index, detector] of config.detectors.entries()) {
			for (const source of detector.detection.source) {
				const key = sourceKey(source, directory);
				let camera = this.cameras.get(key);
				if (!camera) {
					camera = {
						source,
						connectedAt: null,
						rules: new Map(),
						status: {
							id: key,
							label: `Camera ${this.cameras.size + 1}`,
							sourceKey: key,
							state: 'connecting',
							lastFrameAt: null
						}
					};
					this.cameras.set(key, camera);
				}
				camera.rules.set(`detector-${index + 1}`, ruleProgress(detector, index));
			}
		}
		this.updateMetadata(app);
	}

	updateMetadata(app: AppConfig): void {
		for (const camera of this.cameras.values()) {
			const meta = app.streams.find((stream) => stream.source === camera.source);
			if (meta) {
				camera.status.id = meta.id ?? camera.status.id;
				camera.status.label = meta.label || camera.status.label;
			}
			for (const rule of camera.rules.values())
				rule.label = app.detectors[rule.index]?.label || rule.label;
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
				const rule = this.rule(event.ruleId);
				this.preparation = rule && message ? `${rule.label}: ${message}` : message;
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
		const camera = this.cameras.get(event.sourceKey ?? '');
		if (camera) this.observe(camera, event);
	}

	private rule(id: string | null): RuleProgress | undefined {
		return Array.from(this.cameras.values(), ({ rules }) => rules.get(id ?? '')).find(Boolean);
	}

	private observeWorker(event: StatusRecord): void {
		for (const camera of this.cameras.values()) {
			const rule = camera.rules.get(event.ruleId ?? '');
			if (rule) {
				rule.workerActivityAt = event.at;
				rule.waitingDelivery = event.event === 'waiting_delivery';
			}
		}
	}

	private observeConnection(event: StatusRecord): void {
		if (!event.ruleId) return;
		if (event.event === 'backend') {
			if (event.message) this.engines.set(event.ruleId, event.message);
			return;
		}
		const destination = event.event.startsWith('validation') ? 'AI check' : event.destinationId;
		if (!destination) return;
		const key = `${event.ruleId}/${destination}`;
		if (event.event.endsWith('_failed'))
			this.failures.set(key, event.message ?? 'Connection failed.');
		else this.failures.delete(key);
	}

	private observe(camera: CameraProgress, event: StatusRecord): void {
		const status = camera.status;
		if (event.event === 'frame') {
			if (!camera.connectedAt || status.state === 'offline') {
				camera.connectedAt = event.at;
				for (const rule of camera.rules.values()) rule.lastProcessedAt = null;
			}
			status.lastFrameAt = event.at;
			status.error = undefined;
			status.state = 'receiving';
		} else if (event.event === 'offline') {
			status.state = 'offline';
			status.error = event.message ?? undefined;
		} else {
			const rule = event.ruleId ? camera.rules.get(event.ruleId) : undefined;
			if (rule) this.observeRule(status, rule, event);
		}
	}

	private observeRule(camera: CameraRuntimeStatus, rule: RuleProgress, event: StatusRecord): void {
		if (event.event === 'inference' || event.event === 'processed') {
			// Completing an old batch cannot recover a disconnected camera.
			if (camera.state !== 'offline') rule.lastProcessedAt = event.at;
		} else if (event.destinationId && rule.recordings.has(event.destinationId)) {
			if (event.event === 'delivery') {
				rule.recordings.set(event.destinationId, undefined);
			} else if (event.event === 'delivery_failed') {
				rule.recordings.set(
					event.destinationId,
					'A recording could not be saved. Check free disk space and the storage folder.'
				);
			}
		}
	}

	private cameraStatus(camera: CameraProgress, now: number): CameraRuntimeStatus {
		const status = { ...camera.status };
		const rules = Array.from(camera.rules.values());
		const failures = rules.flatMap((rule) =>
			Array.from(rule.recordings.values())
				.filter((error): error is string => !!error)
				.map((error) => `${rule.label}: ${error}`)
		);
		status.recordingError = failures.length ? Array.from(new Set(failures)).join(' ') : undefined;
		if (status.lastFrameAt && now - Date.parse(status.lastFrameAt) > 15000) {
			status.state = 'offline';
			status.error = 'No recent camera frames. Waiting for the connection to recover.';
		} else if (status.lastFrameAt && status.state !== 'offline') {
			const stale = rules.find(
				(rule) => now - Date.parse(rule.lastProcessedAt ?? camera.connectedAt!) > rule.timeout
			);
			if (stale) {
				status.state = 'receiving';
				status.error =
					stale.waitingDelivery && now - Date.parse(stale.workerActivityAt!) < 15000
						? `${stale.label}: waiting for AI validation or delivery to finish.`
						: `${stale.label}: processing has not completed recently.`;
			} else
				status.state = rules.every((rule) => rule.lastProcessedAt) ? 'monitoring' : 'receiving';
		}
		return status;
	}

	private ruleLabel(id: string): string {
		return this.rule(id)?.label ?? id;
	}

	get issues(): string[] {
		return Array.from(this.failures, ([key, message]) => {
			const [rule, destination] = key.split('/');
			return `${this.ruleLabel(rule)} · ${destinationName(destination)}: ${message}`;
		});
	}

	get backends(): { label: string; engine: string }[] {
		return Array.from(this.engines, ([rule, engine]) => ({ label: this.ruleLabel(rule), engine }));
	}

	/** Fresh capture with no completed work is a processing stall, not an offline camera. */
	stalledDetector(now = Date.now()): string | undefined {
		if (!this.prepared) return;
		for (const camera of this.cameras.values()) {
			if (camera.status.state === 'offline' || !camera.status.lastFrameAt || !camera.connectedAt)
				continue;
			if (now - Date.parse(camera.status.lastFrameAt) > 15000) continue;
			for (const rule of camera.rules.values()) {
				const last = Math.max(
					Date.parse(rule.lastProcessedAt ?? camera.connectedAt),
					rule.workerActivityAt ? Date.parse(rule.workerActivityAt) : 0
				);
				if (now - last > Math.max(120000, rule.timeout * 3)) return rule.label;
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
