import { withIds } from '../../configuration.ts';
import type { RuntimeStatus } from '../../runtime.ts';
import type { CameraDevice, Config } from '../../schema.ts';
import { alarmedCameras, outageTopic } from '../outage-alerts.ts';
import { learnDevice, locateCameras, type CameraMove, type SavedCamera } from './identity.ts';

/** How long a camera goes without pictures before it is looked for at other addresses. */
const LOST = 2 * 60000;
/** The least time between two searches; one search looks for every lost camera at once. */
const SEARCH_INTERVAL = 5 * 60000;
/** How long to wait before asking a camera that told nothing of itself again. */
const RELEARN = 60 * 60000;

export interface RelocationWatch {
	/** The detector's supervisor: whether monitoring is switched on, and what is watched now. */
	monitored: { readonly monitoring: boolean; status(): RuntimeStatus };
	settings(): Promise<Config>;
	remember(id: string, source: string, device: CameraDevice): Promise<void>;
	/** Saves the moves and gives back those that were made. */
	relocate(moves: CameraMove[]): Promise<CameraMove[]>;
	/** Sends a text to the phone alarm's topic. */
	send(topic: string, text: string): Promise<void>;
	log(message: string): void;
	warn(message: string, error: unknown): void;
	learn?: (camera: SavedCamera) => Promise<CameraDevice | undefined>;
	locate?: (lost: SavedCamera[]) => Promise<CameraMove[]>;
}

/** What the phone alarm tells of the moves of the cameras it rings for, if there are any. */
export function relocationNotice(cameras: { id: string; name: string }[], moves: CameraMove[]) {
	const lines = moves.flatMap(({ id, host }) => {
		const camera = cameras.find((camera) => camera.id === id);
		if (!camera) return [];
		const moved = `${camera.name} got a new network address (${host}) and is watched there again.`;
		return [/* @wc-ignore */ `📍 ${moved}`];
	});
	if (!lines.length) return undefined;
	const tip =
		'Tip: give your cameras a fixed address in your router (a DHCP reservation), so they keep their address.';
	return [...lines, tip].join('\n');
}

/**
 * Follows cameras whose network address changed, as happens when a router hands out addresses
 * by itself. While a camera is watched, it is asked once what tells it apart. When it has had no
 * pictures for two minutes, the computer's networks are searched for it, and once it is found at
 * exactly one other address, its settings follow it there.
 */
export class CameraRelocation {
	private readonly lostSince = new Map<string, number>();
	private readonly askedAt = new Map<string, number>();
	private searchedAt = -Infinity;
	private busy = false;
	private readonly watch: RelocationWatch;

	constructor(watch: RelocationWatch) {
		this.watch = watch;
	}

	/** Takes a look every ten seconds; a look still busy is not started again. */
	sample(now = Date.now()): Promise<void> {
		if (this.busy) return Promise.resolve();
		this.busy = true;
		return this.look(now)
			.catch((error) =>
				this.watch.warn(/* @wc-ignore */ 'Could not follow cameras to a new address', error)
			)
			.finally(() => {
				this.busy = false;
			});
	}

	private async look(now: number): Promise<void> {
		if (!this.watch.monitored.monitoring) {
			this.lostSince.clear();
			return;
		}
		const settings = await this.watch.settings();
		const { unknown, lost } = this.sort(settings, now);
		for (const camera of unknown) {
			this.askedAt.set(camera.id, now);
			const device = await (this.watch.learn ?? learnDevice)(camera);
			if (device) await this.watch.remember(camera.id, camera.source, device);
		}
		if (!lost.length || now - this.searchedAt < SEARCH_INTERVAL) return;
		this.searchedAt = now;
		const found = await (this.watch.locate ?? locateCameras)(lost);
		if (found.length) this.moved(settings, await this.watch.relocate(found));
	}

	/** The watched cameras not yet asked what tells them apart, and those lost long enough. */
	private sort({ cameras }: Config, now: number) {
		const states = new Map(
			this.watch.monitored.status().cameras.map(({ id, state }) => [id, state])
		);
		const unknown: SavedCamera[] = [];
		const lost: SavedCamera[] = [];
		for (const camera of withIds(cameras)) {
			const state = states.get(camera.id);
			if (state === 'monitoring' || state === 'receiving') {
				this.lostSince.delete(camera.id);
				if (!camera.device && now - (this.askedAt.get(camera.id) ?? -Infinity) >= RELEARN)
					unknown.push(camera);
			} else if (state === 'offline' || state === 'failed' || state === 'connecting') {
				const since = this.lostSince.get(camera.id) ?? now;
				this.lostSince.set(camera.id, since);
				if (camera.device && now - since >= LOST) lost.push(camera);
			}
			// Paused, or not watched by any detector: nothing to follow.
			else this.lostSince.delete(camera.id);
		}
		return { unknown, lost };
	}

	private moved(settings: Config, moves: CameraMove[]): void {
		for (const { id, source, host } of moves) {
			this.lostSince.delete(id);
			const from = new URL(source).hostname;
			this.watch.log(/* @wc-ignore */ `Camera ${id} moved from ${from} to ${host}`);
		}
		const topic = outageTopic(settings);
		const cameras = alarmedCameras(settings, this.watch.monitored.status());
		const text = topic && relocationNotice(cameras, moves);
		if (!text) return;
		this.watch
			.send(topic, text)
			.catch((error) =>
				this.watch.warn(/* @wc-ignore */ 'Could not tell through ntfy that a camera moved', error)
			);
	}
}
